"""Trusted A01 calibration. Emit drive setpoints, never replay an object pose."""
from collections import deque
import math

import mujoco as mj
import numpy as np

from benchmark.catalog import resolve
from benchmark.stage3 import bench
from ..aubo import CONTACT_N, TCP_OFFSET_M, DT, PHASES, RESET_STEPS, replay_controls


def _lift_fraction(u, response):
    """Monotone loaded takeoff. u is normalized elapsed time in [0, 1].

    Lead the quintic through the initial contact transition. A ramp based
    on the longest arm feedforward time keeps acceleration continuous at
    takeoff. The correction and its first three derivatives vanish at rest.
    """
    base = u**3*(10 - 15*u + 6*u*u)
    return base + 2.5*u**3*(1-u)**4 / (u + response)


class LoadedPlacement(bench.Bench):
    """Measure the held transform in calibration only, then issue normal drives."""

    def tick(self, u):
        super().tick(u)
        if not hasattr(self, "_rail_load"):
            horizon = math.ceil(max(self.kv[:6]) / DT)
            self._rail_load = deque(maxlen=horizon)
        # Simulated rail spring load in N from encoders and setpoints only.
        # No object state, table support or collision signal enters this gate.
        error = self.d.qpos[6:8] - u[6:8]
        self._rail_load.append(error * self.m.actuator_gainprm[6:8, 0])

    def _steady_rails(self):
        loads = np.asarray(self._rail_load)
        return (len(loads) == self._rail_load.maxlen and loads.min() > CONTACT_N
                and np.ptp(loads, axis=0).max() <= CONTACT_N)

    def move(self, t=.60, **changes):
        # Upright fingers extend 11.5 - 8.5 mm below the TCP. Reserve an
        # additional 2 mm of clearance against measured servo overshoot.
        if "l" in changes and len(changes["l"]) > 2 and changes["l"][2] is not None:
            goal = list(changes["l"])
            goal[2] = max(goal[2], bench.Z + .003 + .002)
            changes["l"] = goal
            # Only a vertical raise with the rails closed. Keep all prior
            # grasp commands, the number of ticks and the following dwell.
            if (len(changes) == 1 and len(goal) == 3 and goal[:2] == [None, None]
                    and goal[2] > self.p[0, 2] and self.p[0, 4] < bench.L.OPEN
                    and self._steady_rails()):
                start = self.p[0, 2]
                count = round(t / DT)
                response = max(self.kv[:6]) / (count * DT)
                for k in range(1, count + 1):
                    z = start + (goal[2] - start) * _lift_fraction(k / count, response)
                    # One existing IK, range check and Kd/Kp update per tick.
                    super().move(DT, l=[None, None, z])
                return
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
