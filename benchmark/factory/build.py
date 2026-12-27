"""Generate individual reference evidence in a scratch area, preserving invalid candidates."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse, os, gzip, json, traceback
from .core import validate_one, cases, compact


def worker(case, root):
    f = root / (case.key + ".json.gz")
    try:
        result = validate_one(case)
    except Exception as e:
        result = dict(spec=case.spec(), failure=repr(e), trace=traceback.format_exc())
    if "failure" in result:
        (root / (case.key + ".failed.json")).write_bytes(compact(result).encode())
        return (case.key, result["failure"])
    data = gzip.compress(compact(result).encode(), compresslevel=5, mtime=0)
    temp = f.with_suffix(".partial")
    temp.write_bytes(data)
    os.replace(temp, f)
    return case.key, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", default="ALM")
    p.add_argument("--task")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=a.resume, parents=True)
    jobs = [
        c
        for c in cases(a.group)
        if (not a.task or c.task == a.task)
        and (not a.resume or not (a.out / (c.key + ".json.gz")).exists())
    ]
    failures = []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures = [pool.submit(worker, c, a.out) for c in jobs]
        for i, item in enumerate(as_completed(futures), 1):
            key, err = item.result()
            if err:
                failures.append(key)
                if len(failures) <= 8:
                    print("FAILED", key, err, flush=True)
            if i % 50 == 0:
                print(i, len(jobs), key, "invalid", len(failures), flush=True)
    print("attempted", len(jobs), "invalid", len(failures), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
