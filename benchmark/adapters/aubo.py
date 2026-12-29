"""Shared, simulation-only AUBO coordinates and bounded drive schedules.

The rail positions are distances from the tool centreline. Increasing a rail
target opens the fingers. Nominal TCP is at the end of the fingers, 8.5 mm
past the centres of their contact pads (llm/sim/oldcell.py, model_for and ik).
The OEM URDF describes the bare arm only. No hardware calibration is implied.
"""
from functools import lru_cache
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

DT = .002
RESET_STEPS = 140
CONTACT_N = 1e-4
TCP_OFFSET_M = {"i10H": (.083, 0., .176), "i5H": (-.083, 0., .176)}
PAD_HALF_M = .005
JAW_RANGE_M = (.004, .060)
# Durations of the existing Stage 3 A01 reference program, in 500 Hz ticks.
PHASES = {"approach": 703, "grasp": 245, "lift": 400, "carry": 460,
          "place": 398, "release": 145, "settle": 575}


@lru_cache(maxsize=1)
def profile():
    """Check the existing source manifest and follow each URDF chain from base."""
    from benchmark import ROOT
    base = ROOT / "llm/sim/aubo"
    src = json.loads((base / "sources.json").read_bytes())
    if src["revision"] != "47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1":
        raise ValueError("unknown AUBO description")
    for spec in src["files"]:
        if hashlib.sha256((base / spec["file"]).read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"AUBO asset mismatch: {spec['file']}")
    joints = []
    for arm in TCP_OFFSET_M:
        root = ET.parse(base / "urdf" / f"aubo_{arm}.urdf").getroot()
        chain = {j.find("parent").get("link"): j for j in root.findall("joint[@type='revolute']")}
        link = "base_link"
        for _ in range(6):
            j = chain[link]
            link = j.find("child").get("link")
            lim = j.find("limit")
            joints.append((arm + "_" + j.get("name"), float(lim.get("lower")),
                           float(lim.get("upper")), float(lim.get("velocity"))))
        for k in range(2):
            joints.append((f"{arm}_jaw{k}", *JAW_RANGE_M, None))
    return tuple(joints)


def smoke_path(start_rad, target_rad, steps, limits):
    if type(steps) is not int or not 10 <= steps <= 120:
        raise ValueError("invalid smoke step budget")
    if not (limits[0] <= target_rad <= limits[1] and abs(target_rad - start_rad) <= .05):
        raise ValueError("out of smoke bounds")
    n = steps // 2
    if abs(target_rad - start_rad) * 1.5 / (n * DT) > profile()[0][3]:
        raise ValueError("shoulder rate limit")
    x = np.minimum(np.arange(1, steps + 1) / n, 1.)
    return start_rad + (target_rad - start_rad) * x**2 * (3. - 2. * x)


def stopped(last_velocities):
    """Five consecutive measured samples of both six-axis arms and four rails.

    The existing per-axis limit is 0.01 rad/s for arm joints and 0.01 m/s
    for the rails. Missing or nonfinite feedback cannot establish a stop.
    """
    try:
        samples = np.asarray(last_velocities)
    except (TypeError, ValueError):
        return False
    return bool(samples.shape == (5, 16) and samples.dtype.kind in "fiu"
                and np.isfinite(samples).all() and (np.abs(samples.astype(float)) <= .01).all())


def collision(arms, points):
    """Smoke allows no loaded contact with the environment or the opposite arm."""
    return any(force > CONTACT_N and arms.get(a) != arms.get(b)
               for a, b, force, *_ in points)


def replay_controls(payload, task, layout, seed):
    """Only trusted runner-generated A01 oracle files may enter this diagnostic."""
    if task != "A01" or tuple(payload["case"]) != (task, str(layout), str(seed)) or payload["dt"] != DT:
        raise ValueError("wrong diagnostic case or timestep")
    phase = np.repeat(list(PHASES), list(PHASES.values()))
    ctrl = np.asarray(payload["ctrl"], dtype=float)
    if ctrl.shape != (len(phase), 16) or not np.array_equal(phase, payload["phase"]):
        raise ValueError("invalid A01 trajectory or stage budget")
    bounds = np.asarray([j[1:3] for j in profile()])
    if not np.isfinite(ctrl).all() or not ((bounds[:, 0] <= ctrl) & (ctrl <= bounds[:, 1])).all():
        raise ValueError("invalid A01 actuator reference")
    return ctrl
