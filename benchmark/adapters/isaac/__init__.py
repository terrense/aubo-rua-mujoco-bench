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


def prepare(task, layout, seed, pack):
    """Compile from the active Stage 3 geometry in an isolated CPU interpreter."""
    import numpy as np
    from benchmark.catalog import resolve
    case = resolve(task, layout, seed)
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


class Native:
    """One synchronous headless Kit session for one physical episode."""

    def __init__(self, task: str, layout: int, seed: int, output: Path):
        if task not in ("A01", "B01"):
            raise ValueError("Native Isaac diagnostics support A01 and B01 only")
        if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
            raise RuntimeError("Isaac Kit requires existing user licence confirmation")
        if metadata.version("isaacsim") != "5.1.0.0":
            raise RuntimeError("Isaac Sim 5.1.0.0 required")
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        pack = self.output / "isaac_scene"
        scene = prepare(task, layout, seed, pack)
        self.key = task, layout, seed
        self.ticks = 0
        self._tail = deque(maxlen=5)
        self.collision = False
        self._stopped = False
        self.world = self.app = None
        old_args = sys.argv
        try:
            # Kit reads the process command line as extension arguments.
            sys.argv = old_args[:1]
            from isaaclab.app import AppLauncher
            self.app = AppLauncher(headless=True, device="cuda:0").app
            self._reset(scene, pack)
        except BaseException:
            self.close()
            raise
        finally:
            sys.argv = old_args

    def _reset(self, scene, pack):
        import numpy as np
        import torch
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager as sm
        from .dynamics import ContactBatch, Group, Station

        world = self.world = World(physics_dt=DT, rendering_dt=.02,
                                  stage_units_in_meters=1., backend="torch", device="cuda:0")
        digest = scene_digest(scene)  # Station refines the B01 contact shell in-place.
        t = self.station = Station(world.stage, scene, pack, 0, np.zeros(3), "round")
        self.joint_name = profile()[0][0]
        self.limits = profile()[0][1:3]
        self._arm = {g["id"]: b["name"].split("_")[0] for b in t.bodies
                     if b["name"].startswith(("i10H_", "i5H_")) for g in b["geoms"]}
        world.reset()
        flag = world.get_physics_context().use_gpu_pipeline
        meta = dict(dt_s=world.get_physics_dt(), device=sm.get_physics_sim_device(),
                    dynamics=bool(sm.is_gpu_dynamics_enabled()),
                    pipeline=bool(flag() if callable(flag) else flag),
                    broadphase=str(sm.get_broadphase_type()), gpu=torch.cuda.get_device_name(0),
                    case_id=scene["case_id"], scene_sha256=digest, shape="round",
                    isaacsim=metadata.version("isaacsim"), reset_steps=RESET_STEPS,
                    contact_sample="step_start", joint_name=self.joint_name)
        (self.output / "isaac_backend.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if not (meta["dynamics"] and meta["pipeline"] and meta["device"].startswith("cuda")
                and meta["broadphase"].lower() == "gpu" and abs(meta["dt_s"] - DT) < 1e-8):
            raise RuntimeError(f"PhysX GPU pipeline unavailable: {meta}")
        sim = sm.get_physics_sim_view()
        self.group = Group(sim, {path: (t, typ) for path, typ in t.groups.items()})
        rigid = [path for j, path in t.paths.items() if j]
        self.bodies = sim.create_rigid_body_view(rigid)
        paths = {path: i for i, path in enumerate(self.bodies.prim_paths)}
        if set(paths) != set(rigid):
            raise RuntimeError("incomplete rigid body readback")
        self.batch = ContactBatch(sim, [t], paths)
        self.start = self.bodies.get_transforms().cpu().numpy().copy()
        self.command = np.zeros((2, 1, t.nu))
        self.ctrl = t.init[:t.nu].copy()
        if t.roll:
            self.roll_index = t.rigid[t.roll[0]]
            self.roll_ids = torch.tensor([self.roll_index], dtype=torch.int32, device="cuda:0")
            self.torques = np.zeros((len(paths), 3))
        for _ in range(RESET_STEPS):
            self._step(self.ctrl)

    def _step(self, ctrl, *, oracle=False):
        import numpy as np
        from .dynamics import host, cuda
        from .passive import resist

        t = self.station
        t.accelerate(ctrl, self.command)
        self.group.drive(self.command)
        if t.roll:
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
        points, _, load = t.read(tf, vel, self.batch.select(t), self.start)
        self.start = tf.copy()
        if t.roll:
            i = self.roll_index
            self.torques[i] = resist(vel[i:i+1, 3:], [load], .0025, t.roll[1], DT)[0]
        if not (np.isfinite(t.q).all() and np.isfinite(t.v).all() and np.isfinite(points).all()):
            raise RuntimeError("nonfinite PhysX readback")
        self._tail.append(abs(float(t.v[0])))
        if not oracle:
            self.collision |= collision(self._arm, points)
        return points

    def observe(self):
        t = self.station
        return dict(joint_rad=float(t.q[0]), velocity_rad_s=float(t.v[0]),
                    sim_time_s=self.ticks * DT, joint_name=self.joint_name,
                    collision=bool(self.collision), steps=self.ticks)

    def _check_ready(self):
        if self._stopped or self.ticks != RESET_STEPS or self.collision or not stopped(self._tail):
            raise RuntimeError("expected a newly settled, collision-free cell")

    def move(self, target_rad: float, steps: int):
        self._check_ready()
        start = float(self.station.q[0])
        rows = []
        for value in smoke_path(start, target_rad, steps, self.limits):
            self.ctrl[0] = value
            self._step(self.ctrl)
            rows.append(dict(target_rad=float(self.ctrl[0]), **self.observe()))
            if self.collision:
                break
        (self.output / "isaac_steps.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")

    def replay(self, payload):
        """Oracle-only open-loop drive after reset. No verdict or task policy."""
        import numpy as np
        self._check_ready()
        ctrl = replay_controls(payload, *self.key)
        q, v, contacts = [], [], []
        for tick, u in enumerate(ctrl):
            points = self._step(u, oracle=True)
            q.append(self.station.q.copy())
            v.append(self.station.v.copy())
            contacts.extend((tick, *p) for p in points)
        return dict(qpos=np.array(q), qvel=np.array(v),
                    contacts=np.asarray(contacts, dtype=float).reshape(-1, 7))

    def stop(self):
        if not self._stopped:
            self.world.pause()
            self._stopped = True
        return bool(not self.world.is_playing() and stopped(self._tail))

    def close(self):
        try:
            if self.world is not None:
                self.world.stop()
                self.world = None
        finally:
            if self.app is not None:
                self.app.close()
                self.app = None
