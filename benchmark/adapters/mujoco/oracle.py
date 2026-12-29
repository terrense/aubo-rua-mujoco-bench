"""Trusted A01 calibration. Emit drive setpoints, never replay an object pose."""
import numpy as np

from benchmark.catalog import resolve
from benchmark.stage3.bench import Bench
from ..aubo import DT, PHASES, RESET_STEPS, replay_controls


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

    class Record(Bench):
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
