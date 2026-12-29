"""Post-run canonical Core feedback on active i10H. Does not change grades.

Run from the pinned bench checkout with the CPU interpreter:
python -B -m benchmark.verifiers.a01_tracking runs/<oracle-run> [...]
The output is JSON on stdout. Preserve it outside the sealed episode folders.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from benchmark.adapters.aubo import PHASES, TCP_OFFSET_M, profile, replay_controls
from benchmark.pairing.shared import wire
from benchmark.runner.frames import to_core
from benchmark.runner.lock import ROOT, git, load
from benchmark.stage3 import bench
from benchmark.verifiers.a01 import _fk, _measurements


def _geometry(m, d, q):
    """Cross-check the active rail readings against the two actual pad boxes."""
    state = _fk(m, d, q)
    wrist = d.body("i10H_tool")
    rot = wrist.xmat.reshape(3, 3)
    local = []
    width = 0.
    for i in (0, 1):
        pad = m.geom(f"i10H_jaw{i}_pad")
        jaw = d.body(int(pad.bodyid[0]))
        xyz = jaw.xpos + jaw.xmat.reshape(3, 3) @ pad.pos
        local.append(rot.T @ (xyz - wrist.xpos))
        width += pad.size[1]
    gap = local[1][1] - local[0][1] - width
    # Contact pad centres are 8.5 mm proximal to TCP in the Stage 3 tool.
    origin = (local[0]+local[1])/2 + np.array([0., (q[6]-q[7])/2, .0085])
    if (abs(gap - state["opening_m"]) > 1e-8
            or np.linalg.norm(origin - TCP_OFFSET_M["i10H"]) > 1e-8
            or not np.allclose(to_core(wrist.xquat), state["xyzw"], atol=1e-8, rtol=0.)):
        raise ValueError("AUBO tool-frame, opening or quaternion mismatch")
    return state


def diagnose(key, payload, raw):
    """Observe the final eight actual 500 Hz ticks of each fixed stage."""
    from agent_harness.manipulation.tracking import OpeningTracker, PoseTracker
    ctrls = replay_controls(payload, *key)
    m = bench.model(*key)
    d = mj.MjData(m)
    q, _, _ = _measurements(m, raw, len(ctrls))
    if [m.joint(i).name for i in range(16)] != [j[0] for j in profile()]:
        raise ValueError("AUBO actuator order mismatch")
    end = 0
    rows = {}
    for stage, count in PHASES.items():
        end += count
        target_q = q[end-1].copy()
        target_q[:16] = ctrls[end-1]
        target = _geometry(m, d, target_q)
        tracker = PoseTracker(target["xyz_m"], target["xyzw"], tolerance_m=.005, tolerance_rad=.03)
        jaws = OpeningTracker(target["opening_m"])
        pose_hits = jaw_hits = 0
        for state in q[end-8:end]:
            p = _geometry(m, d, state)
            pose = tracker.update(p["xyz_m"], p["xyzw"])
            opening = jaws.update(p["opening_m"])
            pose_hits += int(pose["reached"])
            jaw_hits += int(opening["opening_reached"])
        rows[stage] = dict(last_tick=end-1, pose_hits=pose_hits, opening_hits=jaw_hits,
                           pose=pose, opening=opening)
    return rows


def inspect(path, pin):
    seal = wire.verify(path, ready=False)
    manifest = wire.read(path / "manifest.json")
    spec = manifest["key"]
    wire.key(spec)
    key = spec["task"], spec["layout"], spec["seed"]
    if key[0] != "A01" or spec["variant"] != "oracle" or spec["permissions"] != "oracle":
        raise ValueError("expected a sealed A01 oracle episode")
    source = manifest["pin"]["bench_sha"]
    if len(source) != 40 or any(ch not in "0123456789abcdef" for ch in source):
        raise ValueError("expected full Git revision")
    if git(ROOT, "rev-parse", source + ":benchmark/adapters") != manifest["pin"]["adapter_tree"]:
        raise ValueError("recorded native revision is inconsistent")
    for field in ("core_sha", "core_sha256", "lock_sha256"):
        if manifest["pin"][field] != pin[field]:
            raise ValueError(f"tracking input drift: {field}")
    with (np.load(path / "oracle.npz", allow_pickle=False) as ctrl,
          np.load(path / "raw.npz", allow_pickle=False) as raw):
        if wire.sha(ctrl["ctrl"].tobytes()) != manifest["action"]["actuator_sha256"]:
            raise ValueError("actuator digest mismatch")
        return dict(case_id=spec["case_id"], backend=manifest["backend"],
                    bench_sha=manifest["pin"]["bench_sha"], seal=seal,
                    phases=diagnose(key, ctrl, raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", nargs="+", type=Path)
    args = parser.parse_args()
    pin = load()
    result = dict(core_sha=pin["core_sha"], lock_sha256=pin["lock_sha256"],
                  diagnostic="i10H post-run tracking only", window_ticks=8,
                  pose_tolerance_m=.005, orientation_tolerance_rad=.03,
                  note="Opening error includes intentional preload. Never infer retention from gap.",
                  episodes=[inspect(p, pin) for p in args.episode])
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
