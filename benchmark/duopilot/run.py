from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from .episode import Run, replay, NAMES


def one(a):
    short, route, seed, rank, out = a
    if not short in NAMES:
        raise ValueError(short)
    r = Run(short, route, seed, rank)
    meta = r.execute()
    p = out / (short + "_" + route + ".npz")
    r.save(p)
    score = meta["grade"]
    return (
        short,
        route,
        score["passed"],
        meta.get("stop", ""),
        score["violations"],
        score["missing"],
        meta["final_xyz_mm"],
        meta.get("width_mm"),
        meta["collisions"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--items", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--routes", nargs="+", choices=["direct", "relay"], default=["direct", "relay"])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        if a.audit:
            cases = list(a.out.glob("*.npz"))
            if not cases:
                raise FileNotFoundError(a.out)
            for f, res in zip(cases, pool.map(replay, cases)):
                print(f.name, res, flush=True)
            return
        a.out.mkdir(exist_ok=False, parents=True)
        runs = [pool.submit(one, (s, c, a.seed, a.rank, a.out)) for s in a.items for c in a.routes]
        for f in as_completed(runs):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
