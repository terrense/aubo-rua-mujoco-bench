"""Produce the offline review page for the pilot. Reads trajectories, never runs a new trial."""
from pathlib import Path
import argparse
import json
import numpy as np
from .station import NAMES
from .judge import grade


def collect(root):
    sets = {}
    for folder in ("data", "pose19", "pose31"):
        items = {}
        for short in NAMES:
            samples = {}
            for route in ("direct", "relay"):
                case = short + "_" + route
                with np.load(root / folder / (case + ".npz"), allow_pickle=False) as f:
                    meta = json.loads(str(f["meta"]))
                    signals = f["signals"]
                    forces = f["forces_n"].reshape(-1, 2, 2)
                    assert np.array_equal(forces.min(axis=2) > 0.1, signals[:, :2])
                    assert grade(route, signals) == meta["grade"]
                    assert meta["short"] == short and meta["route"] == route
                    if route == "direct":
                        initial = f["initial"]
                    else:
                        np.testing.assert_array_equal(initial, f["initial"])
                    stats = []
                    for i in (0, 1):
                        held = forces[signals[:, i].astype(bool), i].min(axis=1)
                        stats.append(round(float(np.median(held)), 2) if len(held) else None)
                    samples[route] = {**meta, "median_min_pad_n": stats}
            items[short] = samples
        sets[folder] = items
    return sets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    root = p.parse_args().folder
    data = collect(root)
    output = json.dumps(data, ensure_ascii=False, allow_nan=False)
    (root / "evidence.json").write_bytes((output + "\n").encode())
    template = Path(__file__).with_name("review.html").read_text("utf8")
    (root / "index.html").write_bytes(
        template.replace("__PILOT__", output.replace("</", "<\\/")).encode()
    )
    for key, group in data.items():
        rows = [r for pair in group.values() for r in pair.values()]
        print(
            key,
            len(rows),
            sum(r["grade"]["passed"] for r in rows),
            "range",
            min(r["initial_yaw_deg"] for r in rows),
            max(r["initial_yaw_deg"] for r in rows),
        )
        print("cohold / stage", [(r["grade"]["cohold_s"], r["grade"]["stage_s"]) for r in rows])


if __name__ == "__main__":
    main()
