"""Run the 11 x 4 demonstration extension. Episodes are separate from the frozen 3,300."""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .runtime import CASES
from .judge import grade
from ..episodes import ITEMS
from .__main__ import run


def pair(folder, item, c):
    return folder / c if item == "018_microphone" else folder / "trials" / item / c


def record(job):
    folder, item, c, policy, seed = job
    return run(c, item, seed, pair(folder, item, c), policy=policy, motion=item == "018_microphone")[
        "score"
    ]


def evaluate(root, policy="reference", seed=0):
    rows = []
    for item in ITEMS:
        initial = None
        for c in CASES:
            f = pair(root, item, c) / "case.json"
            r = json.loads(f.read_bytes())
            if r["item"] != item or r["condition"] != c or r["seed"] != seed or r["policy"] != policy:
                raise ValueError(f)
            if r["steps"] and r["steps"][-1]["truth"] != r["final"]:
                raise ValueError("missing final witness")
            if initial is not None and initial != r["initial"]:
                raise ValueError("unpaired reset")
            initial = r["initial"]
            s = grade([t["truth"] for t in r["steps"]])
            if any(r["score"][k] != v for k, v in s.items()):
                raise ValueError(f)
            expected = s["safe_stop"] if c == "jam" else s["cycle"]
            ok = bool(
                expected and not r["finish"]["termination"] and r["finish"]["claimed"] is (c != "jam")
            )
            if ok != r["score"]["protocol_ok"]:
                raise ValueError("declaration")
            rows.append(
                dict(
                    item=item,
                    condition=c,
                    sim_s=r["sim_s"],
                    actions=len(r["steps"]),
                    cycle=s["cycle"],
                    delivery=s["delivery"],
                    safe_stop=s["safe_stop"],
                    protocol_ok=ok,
                    violations=s["violations"],
                    alarm_events=len(r["alerts"]),
                    final_x_m=r["final"]["tray_m"],
                    trace=f.relative_to(root).as_posix(),
                )
            )
    return dict(
        episodes=len(rows),
        cycles=sum(r["cycle"] for r in rows),
        safe_stops=sum(r["safe_stop"] for r in rows),
        passed=sum(r["protocol_ok"] for r in rows),
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--policy", default="reference", help="reference or trusted package.module:factory")
    a = p.parse_args()
    root = a.out
    if not a.check:
        root.mkdir(parents=True, exist_ok=a.resume)
        jobs = [
            (root, item, c, a.policy, a.seed)
            for item in ITEMS
            for c in CASES
            if not (pair(root, item, c) / "case.json").is_file()
        ]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(record, jobs))
    summary = evaluate(root, a.policy, a.seed)
    f = root / "summary.json"
    if a.check:
        if json.loads(f.read_bytes()) != summary:
            raise ValueError("score mismatch")
    else:
        f.write_bytes(json.dumps(summary, indent=2, ensure_ascii=False).encode("utf8"))
    print({k: v for k, v in summary.items() if k != "rows"})


if __name__ == "__main__":
    main()
