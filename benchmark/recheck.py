"""Execute a stratified audit in fresh worlds and compare all receipts and physical witnesses."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import ROOT
from .episodes import Episode, generate
from .runtime import execute
from .score import import_archive, require


def select(ep):
    """One full set of fault recipes per scene/route. Only seed and object are fixed."""
    return ep.seed == 11 and ep.item == "018_microphone"


def verify(original):
    ep = Episode.parse(original["episode"])
    r = execute(ep, original["policy"])
    if r != original:
        for i, (a, b) in enumerate(zip(original["steps"], r["steps"]), 1):
            if a != b:
                return ep.id, f"step {i}", sorted(k for k in a if a[k] != b.get(k))
        return ep.id, "episode", sorted(k for k in r if r[k] != original.get(k))
    return ep.id, "match", []


def rows(directory, raw, all_cases):
    if raw:
        for ep in generate():
            if all_cases or select(ep):
                path = directory / "traces" / (ep.id + ".json.gz")
                yield json.loads(gzip.decompress(path.read_bytes()))
    else:
        for record in import_archive(directory, "traces"):
            if all_cases or select(Episode.parse(record["episode"])):
                yield record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "benchmark_release/v1")
    p.add_argument("--raw", action="store_true", help="read a benchmark.collect output")
    p.add_argument("--all", action="store_true")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        checks = list(pool.map(verify, rows(a.root, a.raw, a.all)))
    bad = [x for x in checks if x[1] != "match"]
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(checks, f, ensure_ascii=False, indent=2)
    print("exact physical reruns", len(checks) - len(bad), "/", len(checks))
    require(len(checks) == (3300 if a.all else 50) and not bad, str(bad[:4]))


if __name__ == "__main__":
    main()
