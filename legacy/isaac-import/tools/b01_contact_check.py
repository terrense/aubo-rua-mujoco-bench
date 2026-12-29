"""Cross-check the Isaac side of b01-peer-review from archived PhysX contacts and q/v.

CPU only. The signal adapter uses the pinned scene for kinematics, without
integrating either engine. No expert field is used to reconstruct a signal.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_isaac.signals import Result, Tape, jaw_geometry, transfer
from paired_isaac.signals.core import backend_path, first
from tools.b01_peer_review import (COLUMNS, DWELL, SEEDS, condition, manifest, pilots,
                                   read, require, resolve, sealed, signals)


def reconstruct(folder):
    tape = Tape(folder)
    require(tape.code == "B01" and not any(tape.flags[k] for k in (
        "implicit_axis", "initial_state_unrecorded", "legacy_step_end", "legacy_point")),
        "need explicit 500 Hz step-start contacts and reset state")
    root = folder.parents[2]
    seal = read(root / "seals" / (folder.parent.name + ".json"))
    for name, checksum in tape.hashes.items():
        path = backend_path(folder) if name == "backend.json" else folder / name
        require(seal["hashes"][path.relative_to(root).as_posix()] == checksum, "seal " + name)

    result = Result(tape)
    jaw_geometry(tape, result)
    sig = transfer(tape, result)
    derived = result.finish()
    require(derived["status"] in ("pass", "fail"), "insufficient physical evidence")
    surfaces = np.column_stack([sig[k] for k in ("cart", "a", "b", "other")])
    require((surfaces.sum(axis=1) <= 1).all(), "multiple supports cannot encode one support column")
    support = surfaces @ np.arange(1, 5)
    rows = np.column_stack([sig["g"], sig["r"], sig["gt"], sig["rt"], support, sig["high"],
                            sig["stable"], sig["target"], sig["collision"], sig["drop"]])
    # Geometric contact and positive vertical load are different observables.
    cart = tape.other("payload") == tape.ids["cart"]
    force = tape.force(cart, vertical=True)
    tick = first(sig["cart"])
    # Result.events ends at the last contiguous tick boundary. Compare the
    # *qualification* boundary (start + dwell) to the RLE-based review.
    events = {e["kind"]: e["start"] + DWELL[e["kind"]] for e in derived["events"]}
    lengths = {stage: derived["metrics"][stage + "_ticks"] for stage in DWELL}
    data = dict(physics_sha256=tape.hashes["physics.npz"], ticks=tape.n,
                cart_first_tick=tick, first_nonzero_vertical_tick=first(force > 0),
                cart_first_abs_vertical_N=None if tick is None else round(float(force[tick]), 6),
                events=events, longest_ticks=lengths, jaw_relabels=derived["metrics"]["jaw_changes"],
                violations=derived["metrics"]["violations"])
    return rows, data


def check(ref, folder, spec):
    require(ref["episode_id"] == folder.name and spec == manifest(condition(
        "B01", spec["layout"], spec["seed"], offset=spec["offset"])), "wrong pilot")
    measured, result = reconstruct(folder)
    record, checksum = sealed(folder, "expert.json")
    require(record["case_id"] == ref["source_case_id"] and checksum == ref["isaac_expert_sha256"],
            "different archive")
    archived = np.asarray(signals(record, True))
    require(measured.shape == archived.shape, "unequal tick axes")
    differences = {}
    for col, name in enumerate(COLUMNS):
        mask = measured[:, col] != archived[:, col]
        if mask.any():
            differences[name] = dict(first_tick=first(mask), ticks=int(mask.sum()))
    mismatches = [k for k in ("ticks", "cart_first_tick", "events", "longest_ticks")
                  if result[k] != ref["isaac"][k]]
    return dict(source_case_id=ref["source_case_id"], episode_id=folder.name, **result,
                differing_columns=differences, differing_review_fields=mismatches)


def crosscheck(review, roots):
    refs = read(review)["cases"]
    expected = [resolve("B01", layout, seed)["case_id"] for layout, seed in SEEDS]
    require([r["source_case_id"] for r in refs] == expected, "need the complete B01 pilot review")
    folders = pilots(roots)
    cases = [check(r, *folders[r["source_case_id"]]) for r in refs]
    return dict(scope="Isaac archive cross-check only", formal_pair=False,
                inputs="Sealed physics.npz plus scene metadata vs expert.json RLE and b01-peer-review.json",
                limits="No MuJoCo contact tape, matched actions, new rollout, causal attribution or score.",
                clock="500 Hz, zero-based. Events are the exclusive dwell qualification boundaries.",
                force="Sum of absolute vertical components of payload-cart normal forces at first contact.",
                columns=COLUMNS, dwell_ticks=DWELL, ticks=sum(c["ticks"] for c in cases),
                agreement=all(not c["differing_columns"] and not c["differing_review_fields"] for c in cases),
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("reports/paired/b01-peer-review.json"))
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="sealed Isaac pilot roots")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = crosscheck(args.review, args.runs)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not report["agreement"]:
        raise SystemExit("archive disagreement, see per-case differences")
