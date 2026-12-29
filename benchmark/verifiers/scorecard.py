"""Regrade a local paired series without pooling holdouts and regressions."""
import argparse
import json
from pathlib import Path

from benchmark.pairing.shared import wire
from benchmark.runner.pair import ENGINES, registered, registration, verify_pair


def inspect_attempt(folder, expected, parent=None):
    plan, digest = registered(folder)
    wire.require(digest == expected and plan == registration(plan["pin"], parent),
                 "unexpected registration")
    started = folder / "started.json"
    result = dict(attempt=folder.name, split=plan["split"], registration=digest,
                  original=parent, planned=len(ENGINES), passed=None,
                  bench_sha=plan["pin"]["bench_sha"], core_sha=plan["pin"]["core_sha"])
    if not (folder / "SHA256SUMS").exists():
        if started.exists():
            wire.require(wire.read(started) == {"registration": digest}, "attempt marker drift")
        result.update(status="incomplete" if started.exists() else "registered",
                      unverified_results=[b for b in ENGINES if (folder/b/"result.json").is_file()])
        return result
    report = verify_pair(folder, expected)
    wire.require(report["original"] == parent and report["actual"] == len(ENGINES),
                 "incomplete pair")
    result.update(status="verified", passed=report["passed"], seal=report["sealed_sha256"],
                  outcomes={r["backend"]: {k: r[k] for k in ("passed", "first_failure", "dispatched")}
                            for r in report["episodes"]})
    return result


def scorecard(root, expected):
    initial = inspect_attempt(root/"holdout", expected)
    regressions = []
    for path in sorted(root.glob("regression-*")):
        _, digest = registered(path)
        row = inspect_attempt(path, digest, expected)
        if row["passed"] is not None and initial["passed"] is not None:
            row["change_vs_first"] = row["passed"] - initial["passed"]
        regressions.append(row)
    return dict(official_score=False, holdout=initial, regressions=regressions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("registration", help="initial registration SHA-256 kept outside the run directory")
    args = p.parse_args()
    board = scorecard(args.root, args.registration)
    print(json.dumps(board, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if all(row["status"] == "verified" for row in
                    [board["holdout"], *board["regressions"]]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
