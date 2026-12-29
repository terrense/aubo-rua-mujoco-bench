"""Audit sealed views under a single current interpreter, independently of previous totals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import ROOT
from .exchange import hashfile
from .grading import inspect
from .plans import canonical, digest, read, write
from .rollup import read_views
from .schedule import seal


FIELDS = ("status", "passed", "checks", "reasons", "signal_status", "signal_passed",
          "signal_reasons", "metrics", "physics", "events", "steps", "legacy_passed", "legacy_checks")


def check(job):
    root, episode, batch, spec, original = job
    folder = root/"batches"/batch/episode
    row, _, _ = inspect(folder, spec, read(root/"environment.json"))
    changed = [k for k in FIELDS if canonical(original[k]) != canonical(row[k])]
    return dict(episode_id=episode, changed=changed, result=digest({k: row[k] for k in FIELDS}),
                status=row["status"], passed=row["passed"])


def jobs(run, view):
    rows = read_views([view])
    env = read(run/"environment.json")
    if hashfile(run/"plan.json") != env["plan_sha256"]:
        raise ValueError("unverified source plan")
    specs = {c["episode_id"]:c for c in read(run/"plan.json")["episodes"]}
    if set(specs) != {r["episode_id"] for r in rows}:
        raise ValueError("different run or incomplete view")
    verified = {}
    for row in rows:
        b, episode = row["batch"], row["episode_id"]
        if Path(b).name != b or b in {"", ".", ".."}:
            raise ValueError("invalid batch")
        if b not in verified:
            if not (run/"seals"/(b+".json")).is_file():
                raise ValueError("unsealed")
            verified[b] = seal(run, b)["ids"], hashfile(run/"seals"/(b+".json"))
        ids, source = verified[b]
        if episode not in ids or source != row["acquisition_sha256"]:
            raise ValueError("wrong acquisition")
        yield run, episode, b, specs[episode], row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("RUN","VIEW"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    read_views([v for _, v in a.pair])
    work = [j for r, v in a.pair for j in jobs(r, v)]
    code = {f.relative_to(ROOT).as_posix():hashfile(f) for f in (ROOT/"paired_isaac").rglob("*.py")}
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for row in pool.map(check, work):
            rows.append(row)
            if not len(rows) % 40:
                print(len(rows), flush=True)
    changes = [r for r in rows if r["changed"]]
    if any(hashfile(ROOT/f) != h for f,h in code.items()):
        raise ValueError("source changed during audit")
    write(a.out, dict(fields=FIELDS, local_judge_sha256=digest(code), results=rows, changed=changes,
                      sources=[read(v/"complete.json") for _,v in a.pair]))
    print("audited", len(rows), "changed", len(changes))
    return int(bool(changes))


if __name__ == "__main__":
    raise SystemExit(main())
