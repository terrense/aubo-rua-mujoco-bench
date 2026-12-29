"""Read-only wall-v2 latency accounting for sealed single-station acquisitions.

The Kit loop may already be waiting when the worker starts a tick and may be
logging asynchronously when the worker returns. Only the inner five stamps
partition the worker's actual blocking interval. No task scores are computed.
"""
import argparse
from pathlib import Path

import numpy as np

from .exchange import canonical, files, hashfile, jsonl, read, require, safe_id, write


NS_MS = 1_000_000
COLUMNS = ["enter", "receive", "drive", "step", "query", "readback", "send"]
PHASES = ("worker_to_receive", "drive", "step", "query", "readback", "readback_to_worker")


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    return dict(n=len(values), **dict(zip(("min", "p50", "p95", "max"),
                                         np.percentile(values, [0, 50, 95, 100]).tolist())))


def _counter(x):
    require(type(x) is int and 0 <= x < 2**63, "invalid timestamp or counter")
    return x


def _request(row, stamps, rho, delay_ms):
    start, returned, submit = (_counter(row[k]) for k in ("request_ns", "returned_ns", "submit_ns"))
    obs = row["obs"]
    k, n = _counter(obs["sampled_tick"]), _counter(row["wait_ticks"])
    period = int(2 * NS_MS / rho) if rho else None
    latency = (returned - start) / NS_MS
    elapsed = submit - start
    lag = abs(elapsed * rho / NS_MS - n * 2)
    trace = row["tick_timing_ns"]
    require(row["clock_version"] == "wall-v2" and start <= returned <= submit
            and latency >= delay_ms and abs(latency - row["latency_ms"]) <= 1e-6
            and abs(lag - row["tracking_error_ms"]) <= 1e-6, "clock mismatch")
    require(k == _counter(obs["delivered_tick"]) == _counter(obs["tick"])
            and k + n == _counter(row["submit_tick"]) <= len(stamps)
            and len(trace) == n == _counter(row["age_ticks"])
            and n == ((returned - start) // period if period else 0), "incomplete wait")
    ticks = []
    previous = start
    parts = dict.fromkeys(PHASES, 0)
    parts.update(first_due=period if n else 0, first_release_slip=0, between_ticks=0,
                 no_tick_decision=0 if n else returned - start)
    for j, pair in enumerate(trace):
        begin, end = map(_counter, pair)
        due = start + period * (j + 1)
        require(previous <= begin < end <= submit and begin >= due, "overlap or early integration")
        if j:
            parts["between_ticks"] += begin - previous
        else:
            parts["first_release_slip"] = begin - due
        times = [begin, *stamps[k + j, 1:6].tolist(), end]
        require(begin <= times[1] < times[-2] <= end, "GPU sample outside worker wait")
        split = dict(zip(PHASES, (b - a for a, b in zip(times, times[1:]))))
        require(min(split.values()) >= 0 and sum(split.values()) == end - begin, "tick accounting")
        for name, duration in split.items():
            parts[name] += duration
        ticks.append(dict(tick=k + j + 1, start_ms=(begin - start) / NS_MS,
                          start_lag_ms=(begin - due) / NS_MS, elapsed_ms=(end - begin) / NS_MS,
                          started_before_return=begin < returned, finished_by_return=end <= returned,
                          phase_ms={name: value / NS_MS for name, value in split.items()}))
        previous = end
    parts["to_submit"] = submit - (previous if n else returned)
    require(sum(parts.values()) == elapsed and min(parts.values()) >= 0, "request accounting")
    # The 4 ms limit is in simulation time. A first tick cannot begin before
    # the first full 2 ms of simulated time have accrued on the wall clock.
    budget = (n * 2 + 4) / rho if rho else None
    return dict(obs_seq=_counter(obs["obs_seq"]), sampled_tick=k, wait_ticks=n,
                latency_ms=latency, after_return_ms=(submit - returned) / NS_MS,
                wall_ms=elapsed / NS_MS, tracking_error_ms=lag, wall_budget_ms=budget,
                wall_over_budget_ms=elapsed / NS_MS - budget if rho else None,
                available_per_tick_ms=(budget - period / NS_MS) / n if n else None,
                phase_ms={name: value / NS_MS for name, value in parts.items()}, ticks=ticks)


def decompose(rows, stamps, rho, delay_ms=0.):
    require(type(rho) in (int, float) and rho in (0., .125, .25, 1.), "unsupported clock")
    require(rows and stamps.ndim == 2 and stamps.shape[1] == len(COLUMNS)
            and stamps.dtype.kind == "i" and np.all(stamps >= 0)
            and np.all(np.diff(stamps.ravel()) >= 0), "invalid monotonic step evidence")
    requests = []
    last_ns = last_tick = 0
    for row in rows:
        r = _request(row, stamps, rho, delay_ms)
        require(last_ns <= row["request_ns"] and last_tick <= r["sampled_tick"],
                "overlapping requests or recycled ticks")
        last_ns, last_tick = row["submit_ns"], row["submit_tick"]
        requests.append(r)
    ticks = [t for r in requests for t in r["ticks"]]
    request_ms = {k: stats(r[k] for r in requests) for k in requests[0] if k.endswith("_ms") and k != "phase_ms"}
    request_ms["phase_ms"] = {k: stats(r["phase_ms"][k] for r in requests) for k in requests[0]["phase_ms"]}
    tick_ms = dict(elapsed_ms=stats(t["elapsed_ms"] for t in ticks),
                   start_lag_ms=stats(t["start_lag_ms"] for t in ticks),
                   phase_ms={k: stats(t["phase_ms"][k] for t in ticks) for k in PHASES})
    return dict(rho=rho, delay_ms=delay_ms, requests=len(requests), wait_ticks=len(ticks),
                started_before_return=sum(t["started_before_return"] for t in ticks),
                finished_by_return=sum(t["finished_by_return"] for t in ticks),
                over_4ms=sum(r["tracking_error_ms"] > 4 for r in requests),
                over_50_ticks=sum(r["wait_ticks"] > 50 for r in requests),
                per_request_stats=request_ms, per_tick_stats=tick_ms, per_request=requests)


def analyze(root):
    """Verify existing seals only. Never use an acquisition helper that can mint a seal."""
    root = Path(root)
    env = read(root / "environment.json")
    require(env["clock_version"] == "wall-v2" and env["step_s"] == .002
            and env["clock_limits"]["max_tracking_error_ms"] == 4
            and env["clock_limits"]["max_observation_age_ticks"] == 50
            and env["plan_sha256"] == hashfile(root / "plan.json"), "unexpected plan or limits")
    specs = read(root / "plan.json")["episodes"]
    planned = {safe_id(s["episode_id"]): s for s in specs}
    seals = sorted((root / "seals").glob("*.json"))
    require(len(planned) == len(specs) == len(seals) > 0, "expected one seal per single station")
    require({s.stem for s in seals} == {p.name for p in (root / "batches").iterdir()},
            "batch coverage mismatch")
    result = []
    for proof in seals:
        label = safe_id(proof.stem)
        seal = read(proof)
        batch = root / "batches" / label
        members = list(files(batch).values()) + [root / (label + suffix) for suffix in (".telemetry.json", ".log")]
        require(seal["hashes"] == {p.relative_to(root).as_posix(): hashfile(p) for p in members},
                "seal mismatch " + label)
        backend = read(batch / "backend.json")
        require((batch / "completed.json").is_file() and backend["timing_probe_ticks"] == 0
                and backend["episode_ids"] == seal["ids"] and len(seal["ids"]) == 1, "unusable batch")
        episode = safe_id(seal["ids"][0])
        folder = batch / episode
        spec = read(folder / "spec.json")
        require(episode in planned and canonical(spec) == canonical(planned.pop(episode)), "spec mismatch")
        steps = _counter(read(folder / "end.json")["steps"])
        with np.load(batch / "step-cost.npz", allow_pickle=False) as z:
            stamps = z["ns"]
            require(z["names"].tolist() == COLUMNS and len(stamps) == steps, "step coverage mismatch")
        metrics = decompose(jsonl(folder / "public.jsonl"), stamps, spec["rho"], spec["delay_ms"])
        result.append(dict(run=root.name, episode_id=episode, seal_sha256=hashfile(proof),
                           plan_sha256=env["plan_sha256"], **metrics))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    roots = [p.resolve(strict=True) for p in args.roots]
    require(len(set(roots)) == len(roots) and not any(args.out.resolve().is_relative_to(p) for p in roots),
            "duplicate input or output inside acquisition")
    runs = [row for root in roots for row in analyze(root)]
    report = dict(scope="wall-v2 single-station diagnostics only", runs=runs,
                  notes=["Only phase_ms is additive. All phase intervals are wall milliseconds.",
                         "step includes blocking in the simulator call, not isolated GPU kernel time.",
                         "First release slip measures late dispatch after the first scheduled boundary.",
                         "Later start lag also includes unfinished preceding steps.",
                         "Budget is (2 ms per due tick + 4 ms) / rho. Positive over-budget values are late.",
                         "Paused clocks have no wall budget. Sampled tick k advances to k+1 using GPU row k."])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, report)
    for r in runs:
        print(r["run"], r["episode_id"], "requests", r["requests"], "ticks", r["wait_ticks"],
              "over_4ms", r["over_4ms"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
