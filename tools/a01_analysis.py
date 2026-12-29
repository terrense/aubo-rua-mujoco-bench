"""Reproduce the published A01 development comparisons from two pinned public CSVs.

No simulator, Core checkout or privileged case data is used. The pins detect
accidental edits to the published records. They cannot attest to raw physics.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "docs" / "paired-results"
OUTPUT = ROOT / "a01-stats.json"
EARLY = "a01-engines.csv"
LATE = "a01-lift.csv"
PINS = {
    EARLY: "bac20e2cf65178d32f65090b4bceee166573a8958c3d817fef456f02cc5123a9",
    LATE: "105c0bcf39262d3fdbccee9f3490301fedd32bf87d5959ca079aee342ef9600c",
}
HEADER = {
    EARLY: ("run engine seed passed first_failure stop_confirmed control_ticks "
            "final_error_mm source core episode_seal").split(),
    LATE: ("backend seed case spec_hash seal passed first_failure lift_off recontact lost "
           "ctrl_sha256 reported_stop posthoc_16_axis_velocity_check max_end_velocity_component").split(),
}
SOURCES = {"oracle": "c5f98e7227a5e8f7784a3db75bd54be6173d52c7",
           "oracle-retest": "9c799b8a915e08d1bc29adb76d0011e12763db9d"}
CORE = "75d1edd486a4cac5628b8c160c56a80b2a001d30"
RUNS = (*SOURCES, "lift")
ENGINES = ("mujoco", "isaac")
LAYOUTS = {i: tuple(range(1000+10*i, 1010+10*i)) for i in (1, 2, 3)}
SEEDS = tuple(seed for group in LAYOUTS.values() for seed in group)
FAILURES = {"lift", "carry", "place", "collision_free"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    try:
        value = Decimal(x)
    except InvalidOperation as exc:
        raise ValueError("invalid measured value") from exc
    require(value.is_finite() and value >= 0 and x == x.strip(), "invalid measured value")
    return value


def check_row(name, row):
    seed = int(row["seed"])
    run = row.get("run", "lift")
    engine = row["engine" if name == EARLY else "backend"]
    key = (run, engine, seed)
    require(seed in SEEDS and str(seed) == row["seed"] and engine in ENGINES, f"bad key {key}")
    require((run in SOURCES if name == EARLY else run == "lift"), f"wrong round {key}")
    require((row["passed"] == "True" and not row["first_failure"]) or
            (row["passed"] == "False" and row["first_failure"] in FAILURES), f"outcome mismatch {key}")
    if name == EARLY:
        require(row["core"] == CORE and row["source"] == SOURCES[run], f"revision drift {key}")
        require(row["control_ticks"] == "2926" and row["stop_confirmed"] == "True", f"scope {key}")
        number(row["final_error_mm"])
    else:
        require(row["case"] == f"A01/L{(seed-1000)//10}-{seed}", f"case mismatch {key}")
        require(row["reported_stop"] == row["posthoc_16_axis_velocity_check"] == "True"
                and number(row["max_end_velocity_component"]) <= Decimal(".01"), f"stop {key}")
        tick = int(row["lift_off"])
        require(948 <= tick < 1348 and str(tick) == row["lift_off"], f"lift window {key}")
        # These are recorded events in this particular published cohort.
        require(not row["lost"] and not row["recontact"], f"unexpected lift event {key}")
    return key


def read_records(blobs):
    require(set(blobs) == set(PINS), "wrong record set")
    cells, seals = {}, set()
    for name in PINS:
        stream = io.StringIO(blobs[name].decode("utf8"), newline="")
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == HEADER[name], f"column mismatch {name}")
        for line in reader:
            require(len(line) == len(HEADER[name]), f"ragged row {name}:{reader.line_num}")
            row = dict(zip(HEADER[name], line, strict=True))
            key = check_row(name, row)
            require(key not in cells, f"duplicate record {key}")
            seal = row.get("seal") or row.get("episode_seal")
            require(seal and re.fullmatch("[0-9a-f]{64}", seal) and seal not in seals, f"seal {key}")
            seals.add(seal)
            cells[key] = row
    require(set(cells) == {(r, e, s) for r in RUNS for e in ENGINES for s in SEEDS},
            "missing or unexpected paired record")
    for field in ("spec_hash", "ctrl_sha256"):
        seen = set()
        for s in SEEDS:
            a, b = (cells["lift", e, s][field] for e in ENGINES)
            require(a == b and re.fullmatch("[0-9a-f]{64}", a) and a not in seen,
                    f"unpaired or reused {field} at {s}")
            seen.add(a)
    for name, digest in PINS.items():
        require(sha256(blobs[name]).hexdigest() == digest, f"published SHA256 mismatch {name}")
    return cells


def paired(left, right, seeds):
    """Right minus left, keyed by start. Never add engine rows as independent starts."""
    both = 0
    left_only, right_only = [], []
    for s in seeds:
        if left[s] and right[s]:
            both += 1
        elif left[s]:
            left_only.append(s)
        elif right[s]:
            right_only.append(s)
    n, a, b = len(seeds), len(left_only), len(right_only)
    return dict(n=n, both=both, neither=n-both-a-b, left_only=left_only, right_only=right_only,
                left_pass=both+a, right_pass=both+b, discordant=a+b, delta_pp=round(100*(b-a)/n, 4))


def contrast(left, right):
    report = paired(left, right, SEEDS)
    report["by_layout"] = {str(i): paired(left, right, group) for i, group in LAYOUTS.items()}
    # A finite sensitivity check, not a sampling distribution or a confidence interval.
    report["omit_layout_delta_pp"] = {
        str(i): paired(left, right, [s for s in SEEDS if s not in group])["delta_pp"]
        for i, group in LAYOUTS.items()}
    return report


def summarize(rows):
    outcomes, rounds = {}, {}
    for run in RUNS:
        outcomes[run] = {e: {s: rows[run, e, s]["passed"] == "True" for s in SEEDS} for e in ENGINES}
        outcomes[run]["joint"] = {s: all(outcomes[run][e][s] for e in ENGINES) for s in SEEDS}
        report = contrast(outcomes[run]["mujoco"], outcomes[run]["isaac"])
        report["first_failures"] = {
            e: dict(sorted(Counter(rows[run, e, s]["first_failure"] for s in SEEDS
                                   if not outcomes[run][e][s]).items())) for e in ENGINES}
        field = "final_error_mm" if run in SOURCES else "lift_off"
        differences = [number(rows[run, "isaac", s][field]) - number(rows[run, "mujoco", s][field])
                       for s in SEEDS]
        report["paired_measurement"] = dict(field=field, median_isaac_minus_mujoco=float(median(differences)),
                                            n=len(differences))
        rounds[run] = report
    changes = {}
    for left, right in ((RUNS[0], RUNS[1]), (RUNS[1], RUNS[2]), (RUNS[0], RUNS[2])):
        changes[f"{left}_to_{right}"] = {k: contrast(outcomes[left][k], outcomes[right][k])
                                         for k in (*ENGINES, "joint")}
    return dict(task="A01", variant="oracle", official_score=False, blind=False,
                records=len(rows), distinct_starts=len(SEEDS), paired_starts_per_round=len(SEEDS),
                input_sha256=PINS, paired_spec_and_command_hashes_available=["lift"],
                engine_effect="Isaac minus MuJoCo", round_effect="later minus earlier",
                joint="both engines pass the same start", units="percentage points for delta_pp",
                rounds=rounds, changes=changes)


def published():
    rows = read_records({name: (ROOT/name).read_bytes() for name in PINS})
    return (json.dumps(summarize(rows), allow_nan=False, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the published statistics byte for byte")
    args = parser.parse_args()
    report = published()
    if args.check:
        require(OUTPUT.read_bytes() == report, "stale A01 statistics")
    else:
        print(report.decode(), end="")
