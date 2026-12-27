"""Record paired rollouts, regrade saved channels, and replay 500 Hz actuator targets."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .judge import grade
from .press import SHIFT_MM, MODES, COLUMNS, Cell


def key(mode, shift):
    return f"{mode}_{shift:+03d}"


def collect(root):
    root.mkdir(exist_ok=False, parents=True)
    rows = []
    for shift in SHIFT_MM:
        for mode in MODES:
            c = Cell(shift)
            obs = c.run(mode)
            row = dict(shift_mm=shift, mode=mode, events=c.steps, score=grade(obs))
            name = key(mode, shift)
            np.savez_compressed(
                root / (name + ".npz"), ctrl=c.commands, report=obs, initial=c.initial, columns=COLUMNS
            )
            rows.append(row)
            print(name, row["score"], flush=True)
    data = dict(
        engine=mj.__version__,
        embodiment="dual_cartesian_xyzyaw_v1",
        policy="scripted",
        physics_hz=500,
        trials=rows,
    )
    (root / "summary.json").write_bytes(json.dumps(data, indent=2, allow_nan=False).encode("utf8"))


def audit(root, replay=False):
    data = json.loads((root / "summary.json").read_bytes())
    rows = data["trials"]
    expected = [(s, m) for s in SHIFT_MM for m in MODES]
    if expected != [(r["shift_mm"], r["mode"]) for r in rows]:
        raise ValueError("unexpected trial manifest")
    ok = {m: 0 for m in MODES}
    paired = {}
    for row in rows:
        mode, shift = row["mode"], row["shift_mm"]
        name = key(mode, shift)
        with np.load(root / (name + ".npz"), allow_pickle=False) as z:
            ctrl, obs = z["ctrl"], z["report"]
            if tuple(z["columns"]) != COLUMNS or grade(obs) != row["score"]:
                raise ValueError("score mismatch " + name)
            ok[mode] += row["score"]["success"]
            if not np.isfinite(ctrl).all() or ctrl.shape != (len(obs), 12):
                raise ValueError("bad control array")
            if shift:
                # Require identical resets, commanded controls and public & private signals
                # through the first actual obstruction. Only later can strategies differ.
                n = round(row["score"]["events_s"]["obstruction"] * 500)
            else:
                n = len(obs)
            pair = (z["initial"], ctrl[:n], obs[:n])
            ref = paired.setdefault(shift, pair)
            if not all(np.array_equal(a, b) for a, b in zip(ref, pair)):
                raise ValueError("not paired " + name)
            if replay:
                c = Cell(shift)
                if not np.array_equal(z["initial"], c.initial):
                    raise ValueError("reset mismatch")
                for u in ctrl:
                    c.step(u)
                np.testing.assert_allclose(c.history, obs, rtol=1e-6, atol=1e-7, err_msg=name)
                if grade(c.history) != row["score"]:
                    raise ValueError("replay score mismatch " + name)
    print("Paired trials", len(rows), "replayed", bool(replay), "passed grouped by policy", ok)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--audit", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--render", action="store_true", help="make a JPEG from your new --out run")
    a = p.parse_args()
    if a.render and not a.out:
        p.error("--render needs a new output directory")
    if a.out:
        collect(a.out)
    audit(a.out or a.audit, a.replay)
    if a.render:
        from .visual import poster

        poster(a.out)


if __name__ == "__main__":
    main()
