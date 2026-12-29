"""Stage 3 rule expert, with all physical integration delegated to PhysX.

Write S + nu controls. Read nq positions, nv velocities, uint16 point
count and rows of geom A, geom B, normal N, world x/y/z. Payloads other
than the count are little-endian float64. E means graded, F means error.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import json
from pathlib import Path
import struct
import sys
import traceback
from unittest.mock import patch

import mujoco as mj
import numpy as np

from catalog import resolve
from .compliance import Press
from .reference import CODES, canonical_sha, engine, mark
from benchmark.stage2.run import canonical
from benchmark.mobile import navigation
from benchmark.stage3.logistics import item_for


class ProtocolError(RuntimeError):
    """A transport or archive defect distinct from a task failure."""


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def read_exact(stream, n):
    data = bytearray()
    while len(data) < n:
        block = stream.read(n-len(data))
        require(block, f"truncated physics response ({len(data)}/{n} bytes)")
        data.extend(block)
    return data


class Pipe:
    def __init__(self, reader, writer, width=6):
        self.reader = reader
        self.writer = writer
        self.width = width

    def exchange(self, tick, model, command):
        self.writer.write(b"S"+command.tobytes())
        self.writer.flush()
        length = (model.nq + model.nv)*8
        header = read_exact(self.reader, length+2)
        values = np.frombuffer(header, "<f8", model.nq+model.nv)
        count, = struct.unpack_from("<H", header, length)
        points = read_exact(self.reader, count*self.width*8)
        return (values[:model.nq], values[model.nq:],
                np.frombuffer(points, "<f8").reshape(count, self.width))

    def complete(self, steps):
        pass


class Recording:
    """Read only measurements. Compare the controls chosen by the live expert."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as tape:
            self.q, self.v, self.ctrl, self.contacts = (
                tape[k] for k in ("q", "v", "ctrl", "contacts"))
        n = len(self.q)
        for a in (self.q, self.v, self.ctrl, self.contacts):
            require(a.ndim == 2 and a.dtype.kind == "f" and np.isfinite(a).all(),
                    "invalid recorded matrix")
        require(len(self.v) == len(self.ctrl) == n, "inconsistent sample counts")
        require(self.contacts.shape[1] in (4, 7), "invalid contact row width")
        self.width = self.contacts.shape[1]-1
        ticks = self.contacts[:, 0]
        require((ticks == np.floor(ticks)).all() and (np.diff(ticks) >= 0).all()
                and ((0 <= ticks) & (ticks < n)).all(), "invalid contact ticks")
        self.starts = np.searchsorted(ticks, np.arange(n+1))

    def exchange(self, tick, model, command):
        require(tick < len(self.q), f"missing recorded step {tick}")
        require(np.array_equal(self.ctrl[tick], command), f"control mismatch at step {tick}")
        a, b = self.starts[tick:tick+2]
        return self.q[tick], self.v[tick], self.contacts[a:b, 1:]

    def complete(self, steps):
        require(steps == len(self.q), "surplus recorded steps")


class Contacts:
    def __init__(self, points):
        self.geom = points[:, :2].astype(np.int32)
        self.normal = points[:, 2]
        self._pos = points[:, 3:]

    @property
    def pos(self):
        require(self._pos.shape[1] == 3, "world contact positions required")
        return self._pos


class State:
    def __init__(self, raw):
        self.raw = raw
        self.contact = Contacts(np.empty((0, 6)))
        self.ncon = 0

    def __getattr__(self, key):
        return getattr(self.raw, key)


def brace_motion(task):
    """Spread the left pads over the 150 mm lever, without changing the servo."""
    controller = task.assist.Trial
    original = controller.ramp

    def ramp(self, seconds, i=None, pose=None, gap=None, angle=None):
        if i == 0 and gap == .007 and pose is None:
            gap = .042  # estimated stance, pad centres 84 mm apart
        return original(self, seconds, i, pose=pose, gap=gap, angle=angle)

    return patch.object(controller, "ramp", ramp)


class Expert:
    def __init__(self, key, transport, *, gentle=False, legacy_camera=False, compliant=False, brace=False):
        require(not legacy_camera or isinstance(transport, Recording),
                "legacy camera only available for offline replay")
        self.legacy_camera = legacy_camera
        self.compliant = compliant and key[0] == "H04"
        self.brace = brace and key[0] in ("F01", "F02")
        self.press = None
        self.gentle = (gentle and key[0] in ("C01", "C06", "D01")
                       and item_for(key[0], key[2]) == "018")
        self.key = key
        self.case = resolve(*key)
        self.transport = transport
        self.live = self.model = self.failed = None
        self.steps = self.points = self.candidates = self.rays = 0
        self.samples = hashlib.sha256()
        self.make_data = mj.MjData
        self.set_const = mj.mj_setConst
        self.static_forward = mj.mj_forward
        self.ray = mj.mj_ray

    def _fk(self, m, d):
        # mj_kinematics updates bodies, not the geometry arrays accessed by
        # the Stage 3 scanners. Preserve the exact received qpos as evidence.
        q = d.qpos.copy()
        mj.mj_kinematics(m, d.raw)
        # The legacy quantised detector reads the physical camera frustum.
        # Kinematics alone leaves cam_xpos and cam_xmat at zero.
        if not self.legacy_camera:
            mj.mj_camlight(m, d.raw)
        d.qpos[:] = q
        rot = d.xmat[m.geom_bodyid].reshape(-1,3,3)
        d.geom_xmat[:] = (rot @ self.local_rot).reshape(-1,9)
        d.geom_xpos[:] = d.xpos[m.geom_bodyid] + np.einsum("ijk,ik->ij", rot, m.geom_pos)

    def forward(self, m, d):
        if self.live is None:
            self.live, self.model = d, m
            if self.compliant:
                self.press = Press(m)
            require(m.nq == len(self.case["start_qpos"]) and abs(m.opt.timestep-.002) < 1e-12,
                    "incompatible task model")
            self.local_rot = np.empty((m.ngeom,9))
            for matrix, quat in zip(self.local_rot, m.geom_quat):
                mj.mju_quat2Mat(matrix, quat)
            self.local_rot = self.local_rot.reshape(-1,3,3)
        if d is not self.live:
            # Only B01/B02 planning queries hypothetical exchanges on a
            # separate scratch state. No contacts from it enter the trial.
            require(self.key[0] in ("B01","B02") and m is self.model and self.steps > 0,
                    "unexpected offline candidate query")
            self.candidates += 1
            self.static_forward(m, d.raw)
            d.ncon = d.raw.ncon
            return
        require(m is self.model and self.steps == 0, "attempted live reset")
        # Preloaded D tasks can request FK twice before the first command.
        d.qpos[:] = self.case["start_qpos"]
        d.qvel[:] = 0.
        self._fk(m, d)

    def contact_force(self, m, d, index, out):
        require(m is self.model and d is self.live and 0 <= index < d.ncon, "invalid force query")
        out[:] = 0.
        out[0] = d.contact.normal[index]

    def scan(self, m, d, *args):
        require(m is self.model and d is self.live, "ray must query the live scene")
        self.rays += 1
        return self.ray(m, d.raw, *args)

    def step(self, m, d):
        if self.failed:
            raise self.failed
        try:
            require(m is self.model and d is self.live, "step outside the active instance")
            u = np.asarray(d.ctrl, dtype="<f8")
            require(u.shape == (m.nu,) and np.isfinite(u).all(), "invalid controls")
            if self.press is not None:
                u = self.press.command(u, d.contact)
            q, v, points = self.transport.exchange(self.steps, m, u)
            q, v, points = (np.asarray(a, dtype="<f8") for a in (q,v,points))
            require(q.shape == (m.nq,) and v.shape == (m.nv,) and
                    np.isfinite(q).all() and np.isfinite(v).all(), "invalid state")
            require(points.shape == (len(points), self.transport.width) and
                    len(points) <= 65535 and np.isfinite(points).all(), "invalid contacts")
            if len(points):
                ids = points[:, :2]
                require(((0 <= ids) & (ids < m.ngeom)).all() and
                        (ids == np.floor(ids)).all() and (ids[:,0] != ids[:,1]).all()
                        and (points[:,2] >= 0).all(), "invalid contact pair or normal force")
            self.samples.update(b"S" + u.tobytes() + q.tobytes() + v.tobytes()
                                + struct.pack("<H", len(points)) + points.tobytes())
            d.qpos[:] = q
            d.qvel[:] = v
            d.raw.time += m.opt.timestep
            self._fk(m, d)
            d.ncon = len(points)
            d.contact = Contacts(points)
            self.points += len(points)
            self.steps += 1
        except Exception as exc:
            self.failed = ProtocolError(f"step {self.steps}: {exc}")
            raise self.failed from exc

    def run(self):
        task = engine(self.key[0])
        with ExitStack() as stack:
            if self.brace:
                stack.enter_context(brace_motion(task))
            if self.gentle:
                # Limit the reference trajectory only. Keep vehicle, planner,
                # controller horizon, task budget and grading unchanged.
                stack.enter_context(patch.object(navigation, "MAX_ACCEL", .27))
                stack.enter_context(patch.object(navigation, "MAX_SPEED", .40))
            for name, function in {
                "MjData": lambda m: State(self.make_data(m)),
                "mj_setConst": lambda m, d: self.set_const(m, d.raw),
                "mj_forward": self.forward,
                "mj_step": self.step,
                "mj_contactForce": self.contact_force,
                "mj_ray": self.scan,
            }.items():
                stack.enter_context(patch.object(mj, name, function))
            raw = task.run(*self.key)
        if self.failed:
            raise self.failed
        return raw


def evaluate(key, transport, *, gentle=False, legacy_camera=False, compliant=False, brace=False):
    code, layout, seed = key
    expert = Expert(key, transport, gentle=gentle, legacy_camera=legacy_camera,
                    compliant=compliant, brace=brace)
    summary = dict(format="rua-factorybench/expert-1", code=code, layout=layout, seed=seed,
                   case_id=expert.case["case_id"], record_sha256=expert.case["record_sha256"],
                   t0=expert.case["t0"], controller_t0=0., dt=.002,
                   initial_contact_source="none before first response",
                   status="expert_error", passed=False, error=None, checks={}, evidence={}, events=[])
    if expert.brace:
        summary["brace"] = True
    if expert.gentle:
        summary["gentle"] = True
    try:
        raw = expert.run()
        require(expert.steps > 0, "no physics responses")
        data = canonical({k:v for k,v in raw.items() if k not in
                          ("time","qpos","qvel","ctrl","flags","camera","shots")})
        checks = mark(code, data["evidence"])
        summary.update(data)
        summary.update(status="graded", checks=checks, passed=all(checks.values()))
    except Exception as exc:
        if isinstance(exc, ProtocolError) or expert.failed:
            summary["status"] = "protocol_error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc(file=sys.stderr)
    transport.complete(expert.steps)
    if expert.press is not None:
        summary["compliance"] = expert.press.report()
    summary.update(steps=expert.steps, duration_s=round(expert.steps*.002,6),
                   points=expert.points, contact_width=transport.width,
                   planning_queries=expert.candidates, ray_queries=expert.rays,
                   sha256=expert.samples.hexdigest())
    return summary


def legacy_camera_enabled(folder):
    marker = Path(folder).parent / "legacy_camera.json"
    if not marker.is_file():
        return False
    data = json.loads(marker.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict) and data.get("legacy_camera") is True,
            "invalid legacy_camera.json marker")
    return True


def replay(folder, key=None, *, legacy_camera=False):
    folder = Path(folder)
    expected = json.loads((folder/"expert.json").read_bytes())
    ids = tuple(expected[k] for k in ("code","layout","seed"))
    require(key is None or key == ids, "wrong case for replay")
    require(expected["status"] != "protocol_error", "incomplete live transcript")
    legacy_camera = legacy_camera or legacy_camera_enabled(folder)
    if legacy_camera:
        print(f"legacy_camera=True (historical replay only): {folder}", file=sys.stderr)
    actual = evaluate(ids, Recording(folder/"physics.npz"),
                      gentle=expected.get("gentle") is True, legacy_camera=legacy_camera,
                      compliant="compliance" in expected, brace=expected.get("brace") is True)
    require(canonical_sha(actual) == canonical_sha(expected), "expert replay mismatch")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=CODES)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--contact-xyz", action="store_true", help="include world contact positions")
    parser.add_argument("--replay", nargs="?", const=True, type=Path, metavar="FOLDER")
    parser.add_argument("--gentle", action="store_true",
                        help="slow reference AGV for microphone C01/C06/D01 only")
    parser.add_argument("--brace", action="store_true",
                        help="F01/F02 only: widen the left pad stance on the spring lever")
    parser.add_argument("--compliant", action="store_true",
                        help="H04 only: apply the same vertical admittance to both presses")
    parser.add_argument("--legacy-camera", action="store_true",
                        help="replay historical zero camera matrices only")
    args = parser.parse_args()
    if args.legacy_camera and not args.replay:
        parser.error("--legacy-camera requires --replay")
    key = (args.task,args.layout,args.seed) if args.task else None
    if args.replay:
        folder = args.out if args.replay is True else args.replay
        if folder is None:
            parser.error("supply --replay FOLDER or --out FOLDER --replay")
        legacy = args.legacy_camera or legacy_camera_enabled(folder)
        result = replay(folder, key, legacy_camera=legacy)
        print(json.dumps(dict(verified=True, legacy_camera=legacy, gentle=result.get("gentle", False),
                              compliant="compliance" in result,
                              brace=result.get("brace", False), steps=result["steps"], status=result["status"],
                              passed=result["passed"], sha256=result["sha256"])))
        return 0
    if not key or not args.out:
        parser.error("--task and --out are required for live control")
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    marker = b"F"
    try:
        with redirect_stdout(sys.stderr):
            args.out.mkdir(exist_ok=True, parents=True)
            path = args.out/"expert.json"
            require(not path.exists(), "expert.json already exists")
            report = evaluate(key, Pipe(reader,writer,6 if args.contact_xyz else 3),
                              gentle=args.gentle, compliant=args.compliant, brace=args.brace)
            with path.open("x", encoding="utf-8",newline="\n") as fp:
                json.dump(report,fp,ensure_ascii=False,separators=(",",":"),allow_nan=False)
                fp.write("\n")
            if report["status"] == "graded":
                marker = b"E"
    finally:
        writer.write(marker)
        writer.flush()
    return 0 if marker == b"E" else 1


if __name__ == "__main__":
    sys.exit(main())
