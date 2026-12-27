"""Extract one compact episode for inspection. No GPU, simulator or model involved."""
import argparse
import json
from pathlib import Path
from . import ROOT
from .score import import_archive, check_trace
from .evaluator import result


def extract(root, uid, memory=False):
    archive = "memory_traces" if memory else "traces"
    for r in import_archive(root, archive):
        if r["episode"]["id"] == uid:
            check_trace(r)
            return dict(raw=r, rescored=result(r))
    raise KeyError(uid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("--release", type=Path, default=ROOT / "benchmark_release/v1")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    case = extract(a.release, a.id, a.memory)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", encoding="utf8") as f:
            json.dump(case, f, ensure_ascii=False, indent=2)
    print(json.dumps(case["rescored"], ensure_ascii=False, indent=2))
