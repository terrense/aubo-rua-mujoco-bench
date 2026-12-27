"""Pack or audit the two additional reset seeds. Never read a pickled object."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .suite import CASES, ITEMS, evaluate, pair

SEEDS = (61, 83)


def pack(inputs, out, policy):
    out.mkdir(parents=True, exist_ok=False)
    with (out / "evidence.jsonl.gz").open("xb") as raw:
        with gzip.GzipFile(mode="wb", fileobj=raw, mtime=0) as stream:
            for seed, folder in zip(SEEDS, inputs, strict=True):
                evaluate(folder, policy, seed)
                for item in ITEMS:
                    for case in CASES:
                        r = json.loads((pair(folder, item, case) / "case.json").read_bytes())
                        stream.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode())
                        stream.write(b"\n")


def audit(out, policy):
    rows, poses = [], set()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with gzip.open(out / "evidence.jsonl.gz", "rb") as stream:
            for raw in stream:
                r = json.loads(raw)
                seed, item, c = r["seed"], r["item"], r["condition"]
                if seed not in SEEDS or item not in ITEMS or c not in CASES:
                    raise ValueError("unexpected trial")
                folder = pair(root / str(seed), item, c)
                folder.mkdir(parents=True, exist_ok=False)
                (folder / "case.json").write_bytes(raw)
                poses.add((item, *r["initial"]["xyz_m"], r["initial"]["qw"]))
        if len(poses) != len(ITEMS) * len(SEEDS):
            raise ValueError("expected independent resets")
        for seed in SEEDS:
            for row in evaluate(root / str(seed), policy, seed)["rows"]:
                row.pop("trace")
                rows.append(dict(seed=seed, **row))
    totals = Counter()
    for row in rows:
        totals["episodes"] += 1
        totals["cycles"] += row["cycle"]
        totals["safe_stops"] += row["safe_stop"]
        totals["passed"] += row["protocol_ok"]
    return dict(policy=policy, seeds=list(SEEDS), **totals, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--pack", type=Path, nargs=2, metavar=("SEED61", "SEED83"))
    op.add_argument("--check", action="store_true")
    p.add_argument("--policy", default="reference")
    a = p.parse_args()
    if a.pack:
        pack(a.pack, a.out, a.policy)
    result = audit(a.out, a.policy)
    summary = a.out / "summary.json"
    if a.check:
        if json.loads(summary.read_bytes()) != result:
            raise ValueError("changed score")
    else:
        summary.write_bytes(json.dumps(result, ensure_ascii=False, indent=2).encode())
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
