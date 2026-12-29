"""Portable single-trial protocol. This is a development task, not a leaderboard."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "aubo.handoff.reference.v1"
FAULTS = {
    "nominal": {},
    "miss": {"gap_m": .0280},           # first right closure
    "retry": {"gap_m": .0350},          # first left closure
    "slip": {"cap_N": .11, "solo_samples": 460},
}
MASS = {"mic": .088, "probe": .132}
SCENES = {"bay1": 0., "bay2": 30.}
SOURCES = ("run _kit control scene cell rig objects cameras rolling gpu_contacts "
           "interface baselines transport driver plant skills phase_guard evidence "
           "process_mujoco verify").split()


def need(flag, why):
    if not flag:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def sources():
    files = [HERE/(p + ".py") for p in SOURCES]
    files += sorted((HERE/"rig_data").glob("*"))
    return {p.relative_to(HERE).as_posix(): digest(p) for p in files if p.is_file()}


def plan(kind, scene, fault, policy, y_mm=None, yaw_deg=0.):
    need(kind in MASS and scene in SCENES and fault in FAULTS, "unknown condition")
    need(policy in ("fixed", "feedback", "external"), "unknown policy")
    y_mm = SCENES[scene] if y_mm is None else y_mm
    need(math.isfinite(y_mm) and abs(y_mm - (36. if scene == "bay2" else 0.)) <= 12.,
         "Y offset must lie within 12 mm of the cart centre")
    need(math.isfinite(yaw_deg) and abs(yaw_deg) <= 2., "yaw offset outside [-2,+2] deg")
    return dict(schema=SCHEMA, object=kind, scene=scene, y_mm=y_mm, yaw_deg=yaw_deg,
                fault=fault, settings=FAULTS[fault].copy(),
                trial=dict(id="handoff", policy=policy, object=kind, scene=scene))

