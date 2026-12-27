"""Same fixed dev reset per task, four actual wall-clock conditions. Local policy only."""
import argparse, gzip, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from .core import cases, simulate, compact, RATES, DT
from .release import public
from .run import play


def trial(c, tier, out, delay):
    # Independently derive the reference milestone set before this clock starts.
    reference = simulate(c)
    if not reference["solved"]:
        raise ValueError("no reference " + c.key)
    data = play(c, tier, None, public(reference), "reference", delay)
    data["reset_digest"] = reference["reset"]["physics"]
    data["thinking_ticks"] = data["ticks"] - sum(a["end"] - a["start"] for a in data["actions"])
    data["offline_match"] = (
        data["trace_sha256"] == reference["trace_sha256"] if tier == "offline" else None
    )
    path = out / (c.key + "." + tier + ".json.gz")
    path.write_bytes(gzip.compress(compact(data).encode(), mtime=0))
    return c.task, tier, data["stop"], data["metrics"]["success"], data["thinking_ticks"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--delay-ms", type=int, default=60)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    selected = {}
    for c in cases():
        if c.split == "dev":
            selected.setdefault(c.task, c)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for tier in ["low", "medium", "realtime", "offline"]:
            jobs = [
                pool.submit(trial, selected[t], tier, a.out, a.delay_ms)
                for t in sorted(
                    selected,
                    key=lambda t: (
                        "A08 A07 A05 A02".find(t) if t in ("A08", "A07", "A05", "A02") else 99,
                        t,
                    ),
                )
            ]
            for f in as_completed(jobs):
                print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
