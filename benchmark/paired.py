"""Predeclared secondary arm. Compare frozen recovery memory only on the targeted test subset."""
import argparse
import gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .episodes import generate, manifest, encode
from .runtime import execute
from .policies import VerifiedMemory


def targeted():
    for ep in generate():
        if ep.split != "test":
            continue
        if ep.condition in {"read_gap", "moving_blind", "permanent_blind"}:
            yield ep
        elif ep.item == "001_bottle" and ep.condition in {"clean", "uncertain", "jam"}:
            yield ep


def run(job):
    ep, path = job
    policies = []

    def factory(caps):
        agent = VerifiedMemory(ep.route, ep.item, caps)
        policies.append(agent)
        return agent

    out = path / (ep.id + ".json.gz")
    if out.is_file():
        return
    r = execute(ep, policy="verified_memory", factory=factory)
    r["memory_hits"] = policies[0].hits
    tmp = out.with_suffix(".writing")
    tmp.write_bytes(gzip.compress(encode(r).encode("utf8"), compresslevel=5, mtime=0))
    tmp.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=args.resume, parents=True)
    path = args.out / "traces"
    path.mkdir(exist_ok=True)
    cases = list(targeted())
    man = args.out / "episodes.jsonl"
    raw = manifest(cases)
    if man.exists() and man.read_bytes() != raw:
        raise ValueError("inconsistent manifest")
    man.write_bytes(raw)
    print("memory arm", len(cases), flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, _ in enumerate(pool.map(run, ((ep, path) for ep in cases)), 1):
            if i % 25 == 0 or i == len(cases):
                print(i, flush=True)


if __name__ == "__main__":
    main()
