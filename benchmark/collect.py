"""Run full physical episodes. Each compact trace can be re-graded without re-simulating."""
import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from .episodes import Episode, generate, manifest, encode, sha
from .runtime import execute


def run(job):
    case, folder, policy = job
    final = folder / (case.id + ".json.gz")
    data = encode(execute(case, policy)).encode("utf8")
    temp = final.with_suffix(".writing")
    temp.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    temp.replace(final)
    return case.id


def read_trace(folder, ep):
    row = json.loads(gzip.decompress((folder / (ep.id + ".json.gz")).read_bytes()))
    if row["episode"] != ep.record():
        raise ValueError("mismatched episode")
    return row


def collect(out, cases, jobs, resume=False, policy="reference"):
    out.mkdir(parents=True, exist_ok=resume)
    payload = manifest(cases)
    f = out / "episodes.jsonl"
    if f.exists():
        if payload != f.read_bytes() or (out / "policy.txt").read_text().strip() != policy:
            raise ValueError("refuse mixing policies or manifests")
    else:
        f.write_bytes(payload)
        (out / "policy.txt").write_text(policy, encoding="ascii")
    directory = out / "traces"
    directory.mkdir(exist_ok=True)
    queue = [e for e in cases if not (directory / (e.id + ".json.gz")).exists()]
    print(f"{len(cases)} scheduled, {len(queue)} queued; manifest {sha(payload)}", flush=True)
    start = time.monotonic()
    failed = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = {pool.submit(run, (e, directory, policy)): e.id for e in queue}
        for n, future in enumerate(as_completed(tasks), 1):
            try:
                uid = future.result()
            except Exception as exc:
                print(f"{tasks[future]}: {exc!r}", flush=True)
                failed.append(tasks[future])
                continue
            if n % 50 == 0 or n == 1 or n == len(tasks):
                print(n, uid, round(time.monotonic() - start, 1), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} incomplete, resume after investigating")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--split", choices=("train", "dev", "test", "all"), default="all")
    p.add_argument("--manifest", type=Path, help="run a frozen JSONL subset, e.g. from benchmark.splits")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--policy",
        default="reference",
        help="reference, verified_memory, or python:module:factory (trusted local code)",
    )
    a = p.parse_args()
    if a.policy not in ("reference", "verified_memory") and not a.policy.startswith("python:"):
        p.error("only reference, verified_memory and python:module:factory are available for batch use")
    if a.jobs < 1:
        p.error("--jobs must be positive")
    cases = [
        e
        for e in generate()
        if a.split in ("all", e.split)
        and (not a.smoke or (e.item == "018_microphone" and e.condition == "compound" and e.seed == 47))
    ]
    if a.manifest:
        if a.smoke or a.split != "all":
            p.error("use the manifest alone")
        cases = [Episode.parse(json.loads(l)) for l in a.manifest.read_bytes().splitlines()]
    collect(a.out, cases, a.jobs, a.resume, a.policy)
