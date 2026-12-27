"""Build a fixed evaluation matrix. No inference unless --execute is explicitly selected."""
from __future__ import annotations
from collections import Counter, defaultdict
import argparse, gzip, json, statistics
from pathlib import Path
from .core import cases, compact, RATES, RELEASE
from .run import play
from .release import PARTS, dump


def design(split, tasks=None, first=False):
    seen = set()
    rows = []
    for c in cases():
        if c.split != split or (tasks and c.task not in tasks):
            continue
        if first and c.task in seen:
            continue
        seen.add(c.task)
        rows.append(c)
    if not rows or (tasks and set(tasks) != seen):
        raise ValueError("invalid task selection")
    return rows


def aggregate(rows):
    """Task-balanced averages, never pool the 100-load and 10-fixture task counts."""
    methods = set()
    seen = set()
    grouped = defaultdict(list)
    for r in rows:
        key = (r["tier"], r["spec"]["id"])
        if key in seen:
            raise ValueError("duplicate trial " + str(key))
        seen.add(key)
        methods.add((r["policy"], r["delay_ms"]))
        grouped[r["tier"]].append(r)
    if len(methods) != 1:
        raise ValueError("one policy and delay per report")
    policy, delay = methods.pop()
    report = {}
    for tier, trials in grouped.items():
        metrics = ["success", "score"] + ([] if tier == "offline" else ["at_score"])
        by_task = defaultdict(list)
        totals = Counter()
        for r in trials:
            m = r["metrics"]
            totals[r["spec"]["task"]] += 1
            if not m["infra_invalid"]:
                by_task[r["spec"]["task"]].append(m)
        per_task = {}
        for t, n in sorted(totals.items()):
            ok = by_task[t]
            values = {k: statistics.fmean(o[k] for o in ok) if ok else None for k in metrics}
            per_task[t] = dict(n=n, valid=len(ok), **values)
        macro = {
            k: statistics.fmean(t[k] for t in per_task.values())
            if all(t["valid"] for t in per_task.values())
            else None
            for k in metrics
        }
        report[tier] = dict(
            n=len(trials),
            valid=sum(v["valid"] for v in per_task.values()),
            successful=sum(r["metrics"]["success"] is True for r in trials),
            macro=macro,
            per_task=per_task,
        )
    return dict(policy=policy, delay_ms=delay, tiers=report)


def archive_timing(folder, out):
    selected = design("dev", first=True)
    rows = []
    records = {
        json.loads(s)["id"]: json.loads(s) for s in (RELEASE / "dev.jsonl").read_bytes().splitlines()
    }
    for tier in RATES:
        for c in selected:
            path = folder / (c.key + "." + tier + ".json.gz")
            r = json.loads(gzip.decompress(path.read_bytes()))
            if (
                r["spec"] != c.spec()
                or r["tier"] != tier
                or r["rho"] != RATES[tier]
                or r["reset_digest"] != records[c.key]["physics"]
                or r["policy"] != "reference"
            ):
                raise ValueError("clock identity " + c.key)
            if tier == "offline":
                if not r["offline_match"] or r["thinking_ticks"]:
                    raise ValueError("offline drift")
            elif not r["metrics"]["infra_invalid"] and r["thinking_ticks"] <= 0:
                raise ValueError("clock did not advance")
            rows.append(r)
    report = aggregate(rows)
    out.mkdir(exist_ok=False, parents=True)
    data = b"".join((compact(r) + "\n").encode() for r in rows)
    (out / "trials.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    from hashlib import sha256

    report["trials_sha256"] = sha256((out / "trials.jsonl.gz").read_bytes()).hexdigest()
    dump(out / "report.json", report)
    for t, x in report["tiers"].items():
        print(t, x["valid"], x["successful"], x["macro"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=PARTS, default="test")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--tiers", nargs="+", choices=list(RATES), default=list(RATES))
    p.add_argument("--first", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--policy", default="reference", help="fresh policy factory module:callable")
    p.add_argument("--out", type=Path)
    p.add_argument("--archive-timing", type=Path)
    a = p.parse_args()
    if a.archive_timing:
        if not a.out or a.execute:
            p.error("--archive-timing requires --out and no execution")
        archive_timing(a.archive_timing, a.out)
        return
    selected = design(a.split, a.tasks, a.first)
    if len(set(a.tiers)) != len(a.tiers):
        p.error("duplicate tiers")
    grid = [(tier, c) for tier in a.tiers for c in selected]
    print(
        a.split, len(selected), "cases", len(grid), "conditions", "execute" if a.execute else "plan only"
    )
    if not a.execute:
        return
    if not a.out:
        p.error("choose a new --out")
    records = {
        json.loads(s)["id"]: json.loads(s)
        for s in (RELEASE / (a.split + ".jsonl")).read_bytes().splitlines()
    }
    a.out.mkdir(parents=True, exist_ok=False)
    dump(a.out / "plan.json", dict(policy=a.policy, grid=[(t, c.key) for t, c in grid]))
    results = []
    for t, c in grid:
        r = play(c, t, a.out / t / c.key, records[c.key], a.policy)
        results.append({k: r[k] for k in ("spec", "tier", "policy", "delay_ms", "metrics")})
        print(t, c.key, r["metrics"]["success"], flush=True)
    dump(a.out / "report.json", aggregate(results))


if __name__ == "__main__":
    main()
