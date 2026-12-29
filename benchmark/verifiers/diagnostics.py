"""Re-grade sealed A01 development episodes without starting either engine.

Use only with locally trusted evidence. A SHA256SUMS file checks integrity,
not the identity of an external submitter. No score here enters a public ranking.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark.catalog import resolve
from benchmark.pairing.shared import wire
from benchmark.runner.lock import load
from .a01 import grade
from .a01_tracking import inspect


def regrade(path, pin):
    tracking = inspect(path, pin)
    data = wire.read(path / "result.json")
    manifest = wire.read(path / "manifest.json")
    spec, engine = manifest["key"], manifest["backend"]
    wire.require(data["key"] == spec and data["pin"] == manifest["pin"]
                 and data["backend"] == engine and engine in ("mujoco", "isaac")
                 and manifest["official_score"] is False and not data["pin"]["bench_dirty"],
                 "untrusted episode identity")
    key = spec["task"], spec["layout"], spec["seed"]
    case = resolve(*key)
    wire.require(spec["contract_sha256"] == pin["lock_sha256"]
                 and spec["policy_hash"] == wire.identity(manifest["action"])
                 and spec["spec_hash"] == case["record_sha256"] and spec["case_id"] == case["case_id"]
                 and spec["budget"] == spec["limit_ticks"] == 2926 and spec["clock"] == "0"
                 and spec["replicate"] == 0 and spec["fault_schedule_id"] == "none"
                 and spec["group_id"] == "native-diagnostics", "drift from registered protocol")
    native = wire.read(path / "native.json")
    wire.require(all(data.get(k) == v for k,v in native.items())
                 and native["before"]["steps"] == 140 and native["after"]["steps"] == 3066,
                 "native receipt scope")
    if engine == "isaac":
        backend = wire.read(path / "isaac_backend.json")
        wire.require(backend["case_id"] == spec["case_id"] and backend["dynamics"] and
                     backend["pipeline"] and backend["device"].startswith("cuda")
                     and backend["broadphase"].lower() == "gpu", "missing native GPU evidence")
    with np.load(path / "oracle.npz", allow_pickle=False) as payload, np.load(
            path / "raw.npz", allow_pickle=False) as raw:
        original = grade(*key, payload, raw, version=data["verdict"]["version"])
        actual = grade(*key, payload, raw)
    wire.require(original == data["verdict"] == wire.read(path / "verdict.json"), "verdict drift")
    wire.require(data["passed"] is (original["passed"] and native["stop_confirmed"] is True),
                 "terminal outcome drift")
    passed = actual["passed"] and native["stop_confirmed"] is True
    failure = actual["first_failure"] or (None if passed else "stop")
    return dict(**spec, engine=engine, passed=passed, valid=True,
                episode_id=tracking["seal"], checks=actual["checks"],
                first_failure=failure, metrics=actual["metrics"], bench_sha=tracking["bench_sha"],
                original_version=original["version"], original_passed=data["passed"],
                verifier=actual["version"], lift=actual["phases"]["lift"])


def compare(rows, seeds):
    engines = ("mujoco", "isaac")
    results = {}
    indexed = {}
    for engine in engines:
        subset = [r for r in rows if r["engine"] == engine]
        indexed[engine] = wire.index(subset)
        wire.require(sorted(r["seed"] for r in subset) == sorted(seeds), "incomplete or duplicate seeds")
        results[engine] = {
            "n": len(subset), "passed": sum(r["passed"] for r in subset),
            "first_failures": dict(Counter(r["first_failure"] for r in subset if not r["passed"])),
            "collision_episodes": sum(not r["checks"]["collision_free"] for r in subset),
        }
    wire.require(indexed["mujoco"].keys() == indexed["isaac"].keys(), "unpaired diagnostic key")
    wire.require(len({r["bench_sha"] for r in rows}) == 1, "mixed source revisions")
    cells = wire.compare_rows(list(indexed["mujoco"].values()), list(indexed["isaac"].values()))["cells"]
    return dict(task="A01", profile="oracle", official_score=False, protocol=wire.PROTOCOL,
                summary=results, cells=cells, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", nargs="+", type=Path)
    parser.add_argument("--split", choices=("dev", "diagnostic"), default="dev")
    args = parser.parse_args()
    pin = load()
    rows = [regrade(p, pin) for p in args.episode]
    seeds = range(1000, 1003) if args.split == "dev" else range(1010, 1040)
    print(json.dumps(compare(rows, seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
