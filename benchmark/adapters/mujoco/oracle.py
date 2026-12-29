"""Trusted A01 calibration. Emit drive setpoints, never replay an object pose."""
import math

import mujoco as mj
import numpy as np

from benchmark.catalog import resolve
from benchmark.stage3 import bench
from ..aubo import TCP_OFFSET_M, DT, PHASES, RESET_STEPS, replay_controls


class LoadedPlacement(bench.Bench):
    """Measure the held transform in calibration only, then issue normal drives."""

    def move(self, t=.60, **changes):
        # Upright fingers extend 11.5 - 8.5 mm below the TCP. Reserve an
        # additional 2 mm of clearance against measured servo overshoot.
        if "l" in changes and len(changes["l"]) > 2 and changes["l"][2] is not None:
            goal = list(changes["l"])
            goal[2] = max(goal[2], bench.Z + .003 + .002)
            changes["l"] = goal
        super().move(t, **changes)

    def _offset(self, name, turn):
        tool = self.d.body("i10H_tool")
        tcp = tool.xpos + tool.xmat.reshape(3, 3) @ TCP_OFFSET_M["i10H"]
        delta = tcp[:2] - self.d.body(name).xpos[:2]
        c, s = math.cos(turn), math.sin(turn)
        return np.array([[c, -s], [s, c]]) @ delta, tcp[2]

    def put(self, n, at, angle=0):
        # Aim the carried centre at the destination after wrist rotation.
        offset, _ = self._offset(n, angle - self.p[0, 3])
        self.move(.86, l=[*(at + offset), .877, angle])
        self.wait(.06)

        # Re-measure after transfer. Nominal half-height is not a support
        # radius when the grasped article is already tilted in the fingers.
        turn = angle - self.yaw(n)
        offset, z = self._offset(n, turn)
        ids = np.flatnonzero((self.m.geom_bodyid == self.m.body(n).id)
                             & (self.m.geom_contype != 0))
        if not len(ids) or not (self.m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX).all():
            raise ValueError("expected the A01 collision slices")
        bottom = min(self.d.geom_xpos[g, 2] - abs(self.d.geom_xmat[g, 6:]) @ self.m.geom_size[g]
                     for g in ids)
        self.move(.72, l=[*(at + offset), z + bench.Z + .0014 - bottom, self.p[0, 3] + turn])
        self.wait(.076)
        self.move(.29, l=[None, None, None, None, bench.L.OPEN])
        self.move(.53, l=[None, None, .89])
        self.wait(.12)


def plan(task, layout, seed):
    """Use the existing closed-loop Stage 3 expert once as an oracle.

    Freeze its actuator commands. Each native backend independently integrates
    a fresh cell from the same public case ID. No outcome from this planning
    simulation is supplied to a native backend or to the scorer.
    """
    if task != "A01":
        raise ValueError("A01 only")
    case = resolve(task, layout, seed)
    controls = []

    class Record(LoadedPlacement):
        def tick(self, u):
            controls.append(u.copy())
            super().tick(u)

    sim = Record(task, layout, seed)
    if len(controls) != RESET_STEPS or not np.allclose(
            sim.start, case["start_qpos"], atol=5.1e-9, rtol=0.):
        raise ValueError("reference and catalog reset mismatch")
    sim.program()
    payload = dict(ctrl=np.asarray(controls[RESET_STEPS:]), dt=np.array(DT),
                   case=np.array([task, str(layout), str(seed)]),
                   phase=np.repeat(list(PHASES), list(PHASES.values())))
    replay_controls(payload, task, layout, seed)
    return payload
