"""Native Isaac Sim backend. Importing this module never loads Kit or CUDA.

The scene writer, USD import and tensor drive/readback are adapted from
terrense/rua-factorybench-isaac@d9903ac6ac29cf801b576f66e721586263739600,
factorybench/{compile,campaign,dynamics,usd,contact,line,microphone,passive}.py.
See legacy/isaac-import/NOTICE.md for provenance and redistribution limits.
"""
from collections import deque
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from ..aubo import DT, RESET_STEPS, collision, profile, replay_controls, smoke_path, stopped


def scene_digest(scene):
    data = json.dumps(scene, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def prepare(task, layout, seed, pack, *, precompiled=False):
    """Check the canonical Stage 3 geometry. Only single episodes launch a CPU subprocess."""
    import numpy as np
    from benchmark.catalog import resolve
    case = resolve(task, layout, seed)
    if not precompiled:
        python = os.environ.get("RFB_CPU_PYTHON")
        if not python or not Path(python).is_file():
            raise RuntimeError("Set RFB_CPU_PYTHON to the CPU environment's python executable")
        root = Path(__file__).resolve().parents[3]
        subprocess.run(
            [python, "-E", "-s", "-B", "-X", "utf8", "-m", __name__ + ".compile",
             task, str(layout), str(seed), str(pack.resolve())],
            cwd=root, check=True, timeout=180,
        )
    manifest = json.loads((pack / "scene.json").read_bytes())
    key = case["case_id"]
    scene = json.loads((pack / (key.replace("/", "-") + ".json")).read_bytes())
    if not (scene["format"] == "rua-factorybench/scene-0.2"
            and manifest["case_id"] == scene["case_id"] == key
            and manifest["sha256"] == scene_digest(scene)
            and (scene["code"], scene["layout"], scene["seed"]) == (task, layout, seed)
            and scene["record_sha256"] == case["record_sha256"]
            and scene["qpos"] == case["start_qpos"]):
        raise ValueError("unpaired Isaac scene or invalid geometry digest")
    motors = {j["motor"]: j for b in scene["bodies"] for j in b["joints"] if j["motor"] is not None}
    if set(motors) != set(range(16)):
        raise ValueError("unexpected AUBO actuator set")
    for i, (name, lo, hi, _) in enumerate(profile()):
        j = motors[i]
        if (j["q_index"] != i or j["name"] != name
                or not np.allclose(j["limits"], [lo, hi], atol=1e-9, rtol=0.)):
            raise ValueError(f"unexpected mapping for {name}")
    return scene


class _World:
    """One synchronous PhysX clock. All stations have the same tick budget."""

    def __init__(self, records, *, precompiled=False):
        if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
            raise RuntimeError("Isaac Kit requires existing user licence confirmation")
        if metadata.version("isaacsim") != "5.1.0.0":
            raise RuntimeError("Isaac Sim 5.1.0.0 required")
        inputs = []
        for task, layout, seed, output in records:
            if task not in ("A01", "B01") or (len(records) > 1 and task != "A01"):
                raise ValueError("multi-station diagnostics require A01")
            pack = Path(output).resolve() / "isaac_scene"
            scene = prepare(task, layout, seed, pack, precompiled=precompiled)
            inputs.append((scene, pack))
        self.ticks = 0
        self._stopped = False
        self.world = self.app = None
        old_args = sys.argv
        try:
            sys.argv = old_args[:1]
            from isaaclab.app import AppLauncher
            self.app = AppLauncher(headless=True, device="cuda:0").app
            self._reset(inputs)
        except BaseException:
            self.close()
            raise
        finally:
            sys.argv = old_args

    def _reset(self, inputs):
        import numpy as np
        import torch
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager as sm
        from .dynamics import ContactBatch, Group, Station

        world = self.world = World(physics_dt=DT, rendering_dt=.02,
                                  stage_units_in_meters=1., backend="torch", device="cuda:0")
        self.cells = []
        arms, rigid = {}, []
        ids = [s["case_id"] for s, _ in inputs]
        for i, (scene, pack) in enumerate(inputs):
            # Same grid as the original campaign. Keep the single scene at the origin.
            x = i % 5 - 2 if len(inputs) > 4 else i
            y = i // 5 - (len(inputs) - 1) // 10
            offset = np.array([x * 8., y * 6., 0.])
            digest = scene_digest(scene)  # Station refines B01 contacts in-place.
            t = Station(world.stage, scene, pack, i, offset, "round")
            t.digest, t.output = digest, pack.parent
            t.key = scene["code"], scene["layout"], scene["seed"]
            t.tail = deque(maxlen=5)
            t.collision = False
            t.arm = {g["id"]: b["name"].split("_")[0] for b in t.bodies
                     if b["name"].startswith(("i10H_", "i5H_")) for g in b["geoms"]}
            self.cells.append(t)
            arms.update({path: (t, typ) for path, typ in t.groups.items()})
            rigid.extend(path for j, path in t.paths.items() if j)
        world.reset()
        flag = world.get_physics_context().use_gpu_pipeline
        meta = dict(dt_s=world.get_physics_dt(), device=sm.get_physics_sim_device(),
                    dynamics=bool(sm.is_gpu_dynamics_enabled()),
                    pipeline=bool(flag() if callable(flag) else flag),
                    broadphase=str(sm.get_broadphase_type()), gpu=torch.cuda.get_device_name(0),
                    shape="round", isaacsim=metadata.version("isaacsim"), reset_steps=RESET_STEPS,
                    contact_sample="step_start", joint_name=profile()[0][0],
                    station_order=ids, batch_size=len(ids))
        for t in self.cells:
            details = dict(meta, case_id=ids[t.i], scene_sha256=t.digest,
                           station_index=t.i, offset_m=t.offset.tolist())
            (t.output / "isaac_backend.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        if not (meta["dynamics"] and meta["pipeline"] and meta["device"].startswith("cuda")
                and meta["broadphase"].lower() == "gpu" and abs(meta["dt_s"] - DT) < 1e-8):
            raise RuntimeError(f"PhysX GPU pipeline unavailable: {meta}")
        sim = sm.get_physics_sim_view()
        self.group = Group(sim, arms)
        self.bodies = sim.create_rigid_body_view(rigid)
        paths = {path: i for i, path in enumerate(self.bodies.prim_paths)}
        if set(paths) != set(rigid):
            raise RuntimeError("incomplete rigid body readback")
        self.batch = ContactBatch(sim, self.cells, paths)
        self.start = self.bodies.get_transforms().cpu().numpy().copy()
        self.command = np.zeros((2, len(inputs), 16))
        self.ctrl = np.stack([t.init[:t.nu] for t in self.cells])
        self.roll = [t for t in self.cells if t.roll]
        if self.roll:
            self.roll_ids = torch.tensor([t.rigid[t.roll[0]] for t in self.roll],
                                         dtype=torch.int32, device="cuda:0")
            self.torques = np.zeros((len(paths), 3))
        for _ in range(RESET_STEPS):
            self.step(self.ctrl)

    def step(self, commands, *, oracle=False):
        import numpy as np
        from .dynamics import host, cuda
        from .passive import resist

        for t, ctrl in zip(self.cells, commands, strict=True):
            t.accelerate(ctrl, self.command)
        self.group.drive(self.command)
        if self.roll:
            self.bodies.apply_forces_and_torques_at_position(
                None, cuda(self.torques), None, self.roll_ids, True)
        self.world.step(render=False)
        self.ticks += 1
        tensors = [self.bodies.get_transforms(), self.bodies.get_velocities(),
                   self.group.view.get_dof_positions(), self.group.view.get_dof_velocities(),
                   *self.batch.view.get_contact_data(DT)]
        if not all(x.is_cuda for x in tensors):
            raise RuntimeError("CPU tensor in native PhysX step")
        data = host(tensors)
        tf, vel = next(data), next(data)
        self.group.receive(next(data), next(data))
        self.batch.unpack(list(data))
        contacts = []
        for t in self.cells:
            points, _, load = t.read(tf, vel, self.batch.select(t), self.start)
            if t.roll:
                i = t.rigid[t.roll[0]]
                self.torques[i] = resist(vel[i:i+1, 3:], [load], .0025, t.roll[1], DT)[0]
            if not (np.isfinite(t.q).all() and np.isfinite(t.v).all() and np.isfinite(points).all()):
                raise RuntimeError(f"nonfinite PhysX readback for {t.key}")
            t.tail.append(abs(float(t.v[0])))
            if not oracle:
                t.collision |= collision(t.arm, points)
            contacts.append(points)
        self.start = tf.copy()
        return contacts

    def observe(self, t):
        return dict(joint_rad=float(t.q[0]), velocity_rad_s=float(t.v[0]),
                    sim_time_s=self.ticks * DT, joint_name=profile()[0][0],
                    collision=bool(t.collision), steps=self.ticks)

    def check_ready(self):
        for t in self.cells:
            if self._stopped or self.ticks != RESET_STEPS or t.collision or not stopped(t.tail):
                raise RuntimeError(f"expected a newly settled, collision-free cell for {t.key}")

    def replay(self, payloads):
        """Open-loop drive after reset. Read each station in its own local frame."""
        import numpy as np
        self.check_ready()
        commands = np.stack([replay_controls(p, *t.key)
                             for t, p in zip(self.cells, payloads, strict=True)], axis=1)
        raw = [dict(qpos=np.empty((len(commands), len(t.q))),
                    qvel=np.empty((len(commands), len(t.v))), contacts=[]) for t in self.cells]
        for tick, targets in enumerate(commands):
            contacts = self.step(targets, oracle=True)
            for t, record, points in zip(self.cells, raw, contacts, strict=True):
                record["qpos"][tick] = t.q
                record["qvel"][tick] = t.v
                record["contacts"].extend((tick, *p) for p in points)
        for record in raw:
            record["contacts"] = np.asarray(record["contacts"], dtype=float).reshape(-1, 7)
        return raw

    def stop(self):
        if not self._stopped:
            self.world.pause()
            self._stopped = True
        return [bool(not self.world.is_playing() and stopped(t.tail)) for t in self.cells]

    def close(self):
        try:
            if self.world is not None:
                self.world.stop()
                self.world = None
        finally:
            if self.app is not None:
                self.app.close()
                self.app = None


class Native:
    """Synchronous episode API plus same-budget A01 oracle replay in one Kit app."""

    def __init__(self, task: str, layout: int, seed: int, output: Path):
        self._sim = _World([(task, layout, seed, output)])
        self.station = self._sim.cells[0]
        self.limits = profile()[0][1:3]

    def observe(self):
        return self._sim.observe(self.station)

    def move(self, target_rad: float, steps: int):
        sim = self._sim
        sim.check_ready()
        rows = []
        for value in smoke_path(float(self.station.q[0]), target_rad, steps, self.limits):
            sim.ctrl[0, 0] = value
            sim.step(sim.ctrl)
            rows.append(dict(target_rad=float(value), **self.observe()))
            if self.station.collision:
                break
        path = self.station.output / "isaac_steps.json"
        path.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")

    def replay(self, payload):
        return self._sim.replay([payload])[0]

    def stop(self):
        return self._sim.stop()[0]

    def close(self):
        self._sim.close()

    @staticmethod
    def replay_many(items, emit=None):
        """Replay precompiled A01 cases in order. No policy or grading runs in Kit."""
        records = [(task, layout, seed, Path(out).resolve()) for task, layout, seed, out, _ in items]
        if (not records or any(task != "A01" for task, *_ in records)
                or len({r[:3] for r in records}) != len(records)
                or len({r[3] for r in records}) != len(records)):
            raise ValueError("expected distinct A01 cases and fresh outputs")
        sim = _World(records, precompiled=True)
        try:
            before = [sim.observe(t) for t in sim.cells]
            try:
                raw = sim.replay([r[4] for r in items])
            finally:
                confirmed = sim.stop()
            results = []
            for i, t in enumerate(sim.cells):
                after = sim.observe(t)
                results.append(dict(raw=raw[i], before=before[i], after=after,
                                    stop_confirmed=confirmed[i]))
                if emit is not None:
                    emit(i, raw[i], before[i], after, confirmed[i])
            return results
        finally:
            sim.close()
