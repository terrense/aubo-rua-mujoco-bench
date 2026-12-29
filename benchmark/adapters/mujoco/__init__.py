"""MuJoCo binding for the two qualified AUBO workcells, with no rendering at import."""
from collections import deque
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from benchmark.catalog import resolve
from ..aubo import (DT, RESET_STEPS, collision, profile, replay_controls,
                    smoke_path, stopped)


class Native:
    def __init__(self, task, layout, seed, output):
        if task not in {"A01", "B01"}:
            raise ValueError("unsupported native diagnostic")
        self.key = task, layout, seed
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        case = resolve(*self.key)
        from benchmark.stage3 import bench, coop
        m = self.m = (bench if task == "A01" else coop).model(*self.key)
        if (m.opt.timestep != DT or m.neq or m.nu != 16
                or not np.array_equal(m.actuator_trnid[:, 0], np.arange(16))):
            raise ValueError("unexpected cell or drive configuration")
        for i, (name, lo, hi, _) in enumerate(profile()):
            if m.joint(i).name != name or not np.allclose(m.jnt_range[i], [lo, hi], atol=1e-9, rtol=0.):
                raise ValueError(f"unexpected mapping for {name}")
        d = self.d = mj.MjData(m)
        self.arms = {}
        for g, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            if name.startswith(("i10H_", "i5H_")):
                self.arms[g] = name.split("_")[0]
        self.limits = tuple(map(float, m.jnt_range[0]))
        self.last = deque(maxlen=5)
        self.hit = False
        self._stopped = False
        self.steps = 0
        d.qpos[:] = case["start_qpos"]
        d.ctrl[:] = d.qpos[:m.nu]
        mj.mj_forward(m, d)
        for _ in range(RESET_STEPS):
            self._step()

    def _step(self, *, oracle=False):
        mj.mj_step(self.m, self.d)
        self.steps += 1
        if (not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all()
                or abs(self.d.time - self.steps * DT) > 1e-8):
            raise RuntimeError("invalid integration step or automatic reset")
        self.last.append(self.d.qvel[:16].copy())
        points = []
        force = np.empty(6)
        for i, (a, b) in enumerate(self.d.contact.geom):
            mj.mj_contactForce(self.m, self.d, i, force)
            points.append((a, b, force[0], *self.d.contact[i].pos))
        if not oracle:
            self.hit |= collision(self.arms, points)
        return points

    def observe(self):
        return dict(joint_rad=float(self.d.qpos[0]), velocity_rad_s=float(self.d.qvel[0]),
                    sim_time_s=float(self.d.time), joint_name=self.m.joint(0).name,
                    collision=bool(self.hit), steps=self.steps)

    def _check_ready(self):
        if self._stopped or self.steps != RESET_STEPS or self.hit or not stopped(self.last):
            raise RuntimeError("expected a newly settled, collision-free cell")

    def move(self, target_rad, steps):
        self._check_ready()
        rows = []
        for u in smoke_path(self.d.qpos[0], target_rad, steps, self.limits):
            self.d.ctrl[0] = u
            self._step()
            rows.append(dict(target_rad=float(u), **self.observe()))
            if self.hit:
                break
        (self.output / "mujoco_steps.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")

    def stop(self):
        # Synchronous engine. No work can be pending between ticks. Never
        # integrate unbudgeted hold steps to make a velocity check succeed.
        self._stopped = True
        return stopped(self.last)

    def replay(self, payload):
        self._check_ready()
        commands = replay_controls(payload, *self.key)
        q = np.empty((len(commands), self.m.nq))
        v = np.empty((len(commands), self.m.nv))
        points = []
        for i, u in enumerate(commands):
            self.d.ctrl[:] = u
            points.extend((i, *p) for p in self._step(oracle=True))
            q[i], v[i] = self.d.qpos, self.d.qvel
        return dict(qpos=q, qvel=v, contacts=np.asarray(points).reshape(-1, 7))

    def close(self):
        self.d = self.m = None
