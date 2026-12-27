"""AUBO Stage 2. Local, simulation-only rule witnesses. No model API."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
import argparse
import json
import traceback
import hashlib

import mujoco
import numpy as np

from benchmark import ROOT

DEST = ROOT / "benchmark_release" / "stage2"
SEEDS = (11, 19, 31)
FAMILIES = dict(zip("ABCDEFGH", ("工业工作台", "双臂交接", "移动物流", "双向传送", "仓储货架", "包装装箱", "工业装配", "质检返工")))
ENGINES = dict(zip("ABCDEFGH", ("bench", "coop", "logistics", "logistics", "fixtures", "coop", "fixtures", "bench")))
CODES = tuple(f + f"{i:02d}" for f in FAMILIES for i in range(1, 7))


def engine(code):
    if code not in CODES:
        raise ValueError(code)
    return import_module("benchmark.stage2." + ENGINES[code[0]])


def canonical(x):
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.loads(json.dumps(x, allow_nan=False, default=default, ensure_ascii=False))


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(canonical(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    tmp.replace(file)


def load(file):
    return json.loads(file.read_bytes())


def record_path(root, code, seed):
    return root / "records" / code / f"{int(seed)}.json"


def mark(code, evidence):
    checks = canonical(engine(code).judge(code, evidence))
    if not isinstance(checks, dict) or not checks or any(type(v) is not bool for v in checks.values()):
        raise ValueError(f"expected boolean checks for {code}: {checks}")
    return checks


def digest(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def episode(code, seed):
    module = engine(code)
    task = module.TASKS[code]
    raw = module.run(code, seed)
    t = np.asarray(raw.pop("time"), dtype=np.float64)
    q = np.asarray(raw.pop("qpos"), dtype=np.float64)
    if t.ndim != 1 or len(t) < 3 or q.ndim != 2 or len(q) != len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("empty or inconsistent motion frames")
    stride = max(1, round(.020 / np.median(np.diff(t))))
    idx = np.unique(np.r_[0:len(t):stride, len(t)-1]).astype(int)
    arrays = dict(time=t[idx], qpos=q[idx])
    for k in ("qvel", "ctrl", "flags"):
        if k in raw:
            a = np.asarray(raw.pop(k))
            if len(a) != len(t):
                raise ValueError(f"{k} frame count mismatch")
            arrays[k] = a[idx]
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("non-finite trajectory")
    data = canonical(raw)
    if not data["initial"] or not data["events"] or len(data["camera"]) != 6:
        raise ValueError("missing initial state, labels or camera")
    checks = mark(code, data["evidence"])
    rec = canonical(dict(**data, code=code, family=FAMILIES[code[0]], seed=seed, task=task,
                         solver="rule", mujoco=mujoco.__version__, duration_s=round(float(t[-1]-t[0]), 6),
                         checks=checks, passed=all(checks.values()), frames=len(idx), trajectory_sha256=digest(arrays)))
    return rec, arrays


def execute(root, code, seed, verify=False):
    path = record_path(root, code, seed)
    try:
        rec, arrays = episode(code, seed)
        if verify:
            original = load(path)
            if original != rec:
                raise ValueError("record differs: " + ", ".join(k for k in rec if rec[k] != original.get(k)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                past = load(path)
                if past != rec:
                    save(root / "attempts" / code / f"{seed}-{past['trajectory_sha256'][:12]}.json", past)
            temp = path.with_suffix(".new.npz")
            np.savez_compressed(temp, **arrays)
            temp.replace(path.with_suffix(".npz"))
            save(path, rec)
        missing = [k for k, v in rec["checks"].items() if not v]
        return code, seed, rec["passed"], round(rec["duration_s"], 2), missing
    except Exception:
        return code, seed, False, 0., [traceback.format_exc()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--families", default="ABCDEFGH")
    p.add_argument("--codes", nargs="+", choices=CODES)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    codes = a.codes or [code for code in CODES if code[0] in a.families.upper()]
    if not codes or len(set(a.seeds)) != len(a.seeds) or len(set(codes)) != len(codes):
        p.error("need distinct tasks and seeds")
    count = 0
    with ProcessPoolExecutor(a.jobs) as pool:
        tasks = [pool.submit(execute, a.out, code, seed, a.verify) for seed in a.seeds for code in codes]
        for task in as_completed(tasks):
            code, seed, ok, secs, msg = task.result()
            print(code, seed, "PASS" if ok else "FAIL", secs, *msg, flush=True)
            count += int(ok)
    print("verified" if a.verify else "qualified", count, "/", len(tasks))
    if count != len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
