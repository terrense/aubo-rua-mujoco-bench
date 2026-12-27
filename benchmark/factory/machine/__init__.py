"""Dedicated servo tooling cells. All trajectories drive MJCF actuators via d.ctrl."""
import numpy as np
import mujoco as mj
from .scene import build, DT
from .tasks import TASKS, programs, choose
from .judge import Judge


class Station:
    def __init__(self, task_id, seed):
        self.task_id = task_id
        self.m, self.d, self.parameters, self.camera = build(task_id, seed)
        self._judge = Judge(task_id, self.parameters)
        extra, self._programs = programs(task_id, self.parameters)
        self.skills = {k: s[0] for k, s in self._programs.items()}
        self.skills["inspect"] = "维持设定并重新读取仪表"
        self.instruction = TASKS[task_id]["goal"] + extra
        self._last = None
        self._keys = [self.m.joint(i).name for i in range(self.m.njnt)]
        self._geoms = [self.m.geom(i).name for i in range(self.m.ngeom)]
        self._contact = np.empty(6)
        self._forces = {}
        self._bad = False
        for _ in range(35):
            self.tick()

    def tick(self):
        m, d = self.m, self.d
        mj.mj_step(m, d)
        q = dict(zip(self._keys, d.qpos.tolist()))
        v = dict(zip(self._keys, d.qvel.tolist()))
        forces = {}
        for i, (a, b) in enumerate(d.contact.geom):
            mj.mj_contactForce(m, d, i, self._contact)
            pair = (self._geoms[a], self._geoms[b])
            forces[pair] = forces.get(pair, 0.0) + float(self._contact[0])
        self._forces = forces
        self._bad = self._bad or max(forces.values(), default=0.0) > 90.0
        self._judge.observe(d.time, q, v, forces, d.ten_length)

    def observe(self):
        out = dict(
            station=self.task_id,
            last=self._last,
            encoder={k: round(float(v), 5) for k, v in zip(self._keys, self.d.qpos)},
            load_N=round(max(self._forces.values(), default=0.0), 2),
            alarm=self._bad,
            task=self.instruction,
        )
        if self.task_id == "M03":
            out["clockwise"] = bool(self.parameters["s"] < 0)
        return out

    def expert(self, obs):
        return choose(obs)

    def step(self, name, advance):
        if not isinstance(name, str) or name not in self.skills:
            return {"status": "rejected", "reason": "工位未注册该动作"}
        if name == "inspect":
            for _ in range(50):
                advance()
        else:
            _, targets, motion, hold = self._programs[name]
            count = round(motion / DT)
            u0 = self.d.ctrl.copy()
            u1 = u0.copy()
            for axis, val in targets.items():
                u1[self.m.actuator(axis).id] = val
            for i in range(1, count + 1):
                u = i / count
                self.d.ctrl[:] = u0 + (u1 - u0) * u * u * u * (10 + u * (6 * u - 15))
                advance()
            for _ in range(round(hold / DT)):
                advance()
            self._last = name
        return dict(status="completed", **self.observe())

    def grade(self):
        return self._judge.result()


def make(task_id: str, seed: int):
    if task_id not in TASKS:
        raise ValueError(task_id)
    return Station(task_id, seed)
