"""Summarize a single-process Nsight Systems CUDA/NVTX SQLite export offline.

Profiling perturbs execution. These are temporal intersections with world.step,
not benchmark scores, causal attribution, SM utilization, or an OS comparison.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3


ACTIVITY = {"kernel": "shortName", "memcpy": None, "memset": None, "runtime": "nameId"}
LAUNCH = re.compile(r"^cu(?:da)?LaunchKernel(?:ExC?)?(?:_|$)")
MS = 1_000_000


def merged(intervals):
    """Half-open nanosecond ranges. Adjacent intervals leave no idle time."""
    union = []
    for a, b in sorted(intervals):
        if b <= a:
            raise ValueError("empty or reversed time range")
        if union and a <= union[-1][1]:
            union[-1] = (union[-1][0], max(union[-1][1], b))
        else:
            union.append((a, b))
    return union


def duration(intervals):
    return sum(b-a for a, b in merged(intervals))


def stats(values):
    v = sorted(values)
    if not v:
        return {"n": 0}

    def quantile(q):
        x = (len(v)-1)*q
        return round(v[int(x)] + (x-int(x))*(v[math.ceil(x)]-v[int(x)]), 6)

    return dict(n=len(v), min=v[0], p50=quantile(.5), p95=quantile(.95),
                max=v[-1], mean=round(sum(v)/len(v), 6))


def top(by_name, limit=12):
    rows = [dict(name=name, calls=len(intervals), union_ms=duration(intervals)/MS)
            for name, intervals in by_name.items()]
    return sorted(rows, key=lambda r: (-r["union_ms"], r["name"]))[:limit]


def windows(db, expected):
    rows = db.execute("""
        SELECT n.start, n.end, n.globalTid FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON s.id=n.textId
        WHERE coalesce(n.text,s.value)='world.step' ORDER BY n.start
    """).fetchall()
    if not rows or (expected is not None and len(rows) != expected):
        raise ValueError(f"unexpected number of world.step windows: {len(rows)}")
    if len({tid for _, _, tid in rows}) != 1 or rows[0][2] is None:
        raise ValueError("world.step must use one thread")
    capture, = db.execute("SELECT duration FROM ANALYSIS_DETAILS").fetchone()
    last = 0
    for a, b, _ in rows:
        if a is None or b is None or not last <= a < b <= capture:
            raise ValueError("overlapping or incomplete world.step window")
        last = b
    # Nsight packs the thread ID in the low 24 bits of globalTid.
    return [(a,b) for a,b,_ in rows], rows[0][2] & ~0xffffff, capture


def activities(db, pid, first, last):
    devices = set()
    events = []
    for kind, name in ACTIVITY.items():
        table = "CUPTI_ACTIVITY_KIND_" + kind.upper()
        runtime = kind == "runtime"
        scope = "(r.globalTid & ~16777215)" if runtime else "r.globalPid"
        device = "NULL" if runtime else "r.deviceId"
        extra = "s.value" if name else "NULL"
        join = f"LEFT JOIN StringIds s ON s.id=r.{name}" if name else ""
        cursor = db.execute(f"""
            SELECT r.start, r.end, r.correlationId, {device}, {extra}
            FROM {table} r {join}
            WHERE {scope}=? AND r.start < ? AND r.end > ?
        """, (pid, last, first))
        for a, b, cid, dev, label in cursor:
            if b <= a or (name and not label):
                raise ValueError(f"incomplete {kind} event")
            if not runtime:
                devices.add(dev)
            events.append((a, b, kind, cid, label))
    if len(devices) != 1 or None in devices:
        raise ValueError("expected one CUDA device")
    return sorted(events, key=lambda r:r[0]), devices.pop()


def summarize(db, expected=None):
    ranges, pid, capture = windows(db, expected)
    events, device = activities(db, pid, ranges[0][0], ranges[-1][1])
    labels = {k:defaultdict(list) for k in ("kernel", "runtime")}
    steps, dispatch_us = [], []
    i = 0
    active = []
    for left, right in ranges:
        active = [row for row in active if row[1] > left]
        while i < len(events) and events[i][0] < right:
            if events[i][1] > left:
                active.append(events[i])
            i += 1
        spans = {k:[] for k in ACTIVITY}
        launches, kernels = {}, {}
        clipped = 0
        for a, b, kind, cid, name in active:
            clipped += int(a < left or b > right)
            interval = (max(left,a), min(right,b))
            spans[kind].append(interval)
            if kind in labels:
                labels[kind][name].append(interval)
            if kind == "kernel" or (kind == "runtime" and LAUNCH.match(name)):
                mapping = kernels if kind == "kernel" else launches
                if cid is None or cid in mapping:
                    raise ValueError("missing or duplicate CUDA launch correlation ID")
                mapping[cid] = a
        matched = kernels.keys() & launches.keys()
        dispatch_us.extend((kernels[k]-launches[k])/1000 for k in matched)
        gpu = merged(spans["kernel"] + spans["memcpy"] + spans["memset"])
        api = merged(spans["runtime"])
        gpu_ns, api_ns, either = duration(gpu), duration(api), duration(gpu + api)
        step = right-left
        steps.append(dict(start_ns=left, end_ns=right, step_ms=step/MS,
                          **{k+"_ms":duration(v)/MS for k,v in spans.items()},
                          **{k+"_count":len(v) for k,v in spans.items()},
                          gpu_ms=gpu_ns/MS, gpu_gap_ms=(step-gpu_ns)/MS,
                          runtime_gap_ms=(step-api_ns)/MS,
                          gpu_and_runtime_ms=(gpu_ns+api_ns-either)/MS,
                          neither_ms=(step-either)/MS,
                          gpu_coverage_pct=round(100*gpu_ns/step, 5),
                          launch_count=len(launches), paired_count=len(matched),
                          clipped_count=clipped))
    complete = all(s["clipped_count"] == 0 and
                   s["kernel_count"] == s["launch_count"] == s["paired_count"] > 0
                   for s in steps)
    return dict(scope="diagnostic_only", score=None, profiling_perturbs_timing=True,
                basis="Half-open world.step wall intervals. GPU = kernel, memcpy and memset "
                      "union. Runtime includes driver API calls on all threads of the same "
                      "process. Gaps mean no recorded activity of the selected class. "
                      "Per-name unions can overlap. Launch delay includes queueing.",
                device=device, capture_ns=capture, expected_steps=expected,
                windows_complete_and_correlated=complete,
                summary={k:stats(s[k] for s in steps) for k in steps[0] if not k.endswith("_ns")},
                between_steps_ms=stats((n[0]-p[1])/MS for p,n in zip(ranges,ranges[1:])),
                launch_start_to_kernel_start_us=stats(dispatch_us),
                top_kernels=top(labels["kernel"]), top_calls=top(labels["runtime"]),
                steps=steps)


def analyze(path, expected=None):
    path = Path(path).resolve(strict=True)
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        report = summarize(db, expected)
    finally:
        db.close()
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    report.update(source=path.name, sha256=h.hexdigest())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--expected-steps", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = analyze(args.sqlite, args.expected_steps)
    data = json.dumps(report, sort_keys=True, allow_nan=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(data+"\n")
    else:
        print(data)
    return 0 if report["windows_complete_and_correlated"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
