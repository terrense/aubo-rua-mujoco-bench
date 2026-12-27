"""Pack provenance-separated splits and verify them without requesting a model."""
from __future__ import annotations
import argparse, gzip, json, platform
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import mujoco
import numpy as np
from .core import cases, tasks, compact, Case, simulate, DT, RATES, RELEASE, SIM_SECONDS, DECISIONS

PARTS = ("train", "dev", "test")
SIZES = dict(zip(PARTS, (720, 240, 240)))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def files(root):
    for part in PARTS:
        yield root / (part + ".jsonl")
        yield root / "witness" / (part + ".jsonl.gz")
    for name in ("tasks.json", "summary.json"):
        yield root / name


def checksum(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files(root)}


def dump(file, value):
    file.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def records(root=RELEASE, parts=PARTS):
    for part in parts:
        with gzip.open(root / "witness" / (part + ".jsonl.gz"), "rb") as f:
            for line in f:
                yield json.loads(line)


def public(record):
    return dict(
        **record["spec"],
        physics=record["reset"]["physics"],
        milestones=sorted(record["grade"]["events"]),
        budget_s=SIM_SECONDS
    )


def summary(rows):
    registry = tasks()
    expected = {c.key: c.spec() for c in cases()}
    require(len(registry) == 30 and len(expected) == 1200, "registry size")
    observed = set()
    fingerprints = set()
    partitions = {}
    counts = defaultdict(Counter)
    durations = defaultdict(list)
    skills = Counter()
    for row in rows:
        spec = row["spec"]
        key = spec["id"]
        part = spec["split"]
        task = spec["task"]
        require(key not in observed and spec == expected.get(key), key)
        observed.add(key)
        fp = row["reset"]["physics"]
        require(fp not in fingerprints, "duplicate reset " + key)
        fingerprints.add(fp)
        obj = spec["asset"]
        if obj:
            require(partitions.setdefault(obj, part) == part, "asset leakage " + key)
        require(row["solved"] and row["grade"]["passed"] and not row["grade"]["violations"], key)
        require(row["grade"]["events"] and len(row["trace_sha256"]) == 64, key)
        steps = row["steps"]
        require(len(steps) <= DECISIONS and steps[-1]["action"] == "finish", key)
        last = 0
        for step in steps:
            require(step["start"] == last and last <= step["end"] and step["wait_ticks"] == 0, key)
            last = step["end"]
        require(0 < last == row["ticks"] <= SIM_SECONDS / DT, key)
        counts[task][part] += 1
        durations[task].append(last)
        skills[task] += len(steps) - 1
    require(observed == set(expected), "missing cases")
    require(Counter(partitions.values()) == dict(train=60, dev=20, test=20), "asset splits")
    result = {}
    for task, cnt in sorted(counts.items()):
        times = durations[task]
        n = 10 if task[0] == "A" else 1
        require(cnt == dict(train=n * 6, dev=n * 2, test=n * 2), task)
        result[task] = dict(
            title=registry[task]["title"],
            splits=cnt,
            distinct_resets=len(times),
            skill_calls=skills[task],
            ticks=sum(times),
            min_s=round(DT * min(times), 3),
            max_s=round(DT * max(times), 3),
        )
    return dict(
        release="factory_v1",
        qualification="offline_reference_reintegrated_and_finish_only_rejected",
        tasks=result,
        cases=len(observed),
        assets=len(partitions),
        distinct_resets=len(fingerprints),
        rates=RATES,
        conditions=len(observed) * len(RATES),
        splits=SIZES,
        timestep_s=DT,
        budget_s=SIM_SECONDS,
        max_decisions=DECISIONS,
        total_reference_ticks=sum(map(sum, durations.values())),
        skill_calls=sum(skills.values()),
        asset_partition=partitions,
        catalog_hash=sha256(
            (Path(__file__).parent / "assets" / "catalog.json").read_bytes()
        ).hexdigest(),
    )


def pack(root, sources):
    rows = []
    for case in cases():
        for folder in reversed(sources):
            p = folder / (case.key + ".json.gz")
            if (folder / (case.key + ".failed.json")).exists():
                raise ValueError("Unresolved candidate: " + str(p))
            if p.exists():
                rows.append(json.loads(gzip.decompress(p.read_bytes())))
                break
        else:
            raise FileNotFoundError(case.key)
    meta = summary(rows)
    meta["environment"] = dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        mujoco=mujoco.__version__,
    )
    root.mkdir(parents=True, exist_ok=True)
    require(not any(root.iterdir()), "nonempty destination")
    (root / "witness").mkdir()
    dump(root / "summary.json", meta)
    dump(root / "tasks.json", tasks())
    for part in PARTS:
        selected = [r for r in rows if r["spec"]["split"] == part]
        lines = lambda items: b"".join((compact(i) + "\n").encode() for i in items)
        (root / (part + ".jsonl")).write_bytes(lines(map(public, selected)))
        (root / "witness" / (part + ".jsonl.gz")).write_bytes(gzip.compress(lines(selected), mtime=0))
    dump(root / "SHA256SUMS.json", checksum(root))


def check(root=RELEASE):
    require(json.loads((root / "SHA256SUMS.json").read_bytes()) == checksum(root), "hash mismatch")
    require(json.loads((root / "tasks.json").read_bytes()) == tasks(), "task drift")
    all_rows = []
    for part in PARTS:
        rows = list(records(root, [part]))
        index = [json.loads(s) for s in (root / (part + ".jsonl")).read_bytes().splitlines()]
        require(all(r["spec"]["split"] == part for r in rows), part)
        require(list(map(public, rows)) == index and len(index) == SIZES[part], part)
        all_rows.extend(rows)
    meta = json.loads((root / "summary.json").read_bytes())
    meta.pop("environment")
    require(summary(all_rows) == meta, "manifest drift")
    print("verified", meta["cases"], "unique resets", meta["assets"], "objects", meta["splits"])


def replay(record):
    case = Case(**{k: v for k, v in record["spec"].items() if k != "id"})
    again = simulate(case, tape=record["steps"])
    require(compact(record) == compact(again), "trace mismatch " + case.key)
    negative = simulate(case, tape=[{"action": "finish", "wait_ticks": 0}])
    require(not negative["solved"], "vacuous " + case.key)
    return case.key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pack", nargs="+", type=Path, help="Evidence directories, later sources take priority"
    )
    p.add_argument("--root", default=RELEASE, type=Path)
    p.add_argument("--replay", help="all, train, dev, test, exact task or exact case")
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    if args.pack:
        pack(args.root, args.pack)
    check(args.root)
    if args.replay:
        subset = [
            r
            for r in records(args.root)
            if args.replay in ("all", r["spec"]["task"], r["spec"]["id"], r["spec"]["split"])
        ]
        require(subset, "empty selection")
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i, key in enumerate(pool.map(replay, subset), 1):
                if i % 100 == 0:
                    print("replayed", i, key, flush=True)
        print("reintegrated and no-op rejected", len(subset))


if __name__ == "__main__":
    main()
