"""Run the same four-fault conveyor problem with archived RUA responses and a rule policy."""
import argparse
import json
from pathlib import Path
from . import ROOT
from .episodes import Episode
from .runtime import execute
from .evaluator import explain


def demo(out):
    import os

    cases = out / "cases"
    motions = out / "motion"
    cases.mkdir(parents=True, exist_ok=True)
    motions.mkdir(exist_ok=True)
    ep = Episode("conveyor", "conveyor", "018_microphone", 0, "compound", "example")
    reset = None
    for policy in ("rua_replay", "reference"):
        target = cases / (policy + ".json")
        motion = motions / (policy + ".npz")
        if target.exists() or motion.exists():
            raise FileExistsError("choose a new demo folder")
        r = execute(ep, policy, capture=motion)
        if reset and reset != r["initial"]:
            raise RuntimeError("demonstration pair has unequal initial states")
        reset = r["initial"]
        vid = (
            Path(os.path.relpath(ROOT / "llm/videos/conveyor__compound.mp4", out)).as_posix()
            if policy == "rua_replay"
            else "reference.mp4"
        )
        case = explain(r, policy, vid)
        for row in case["steps"]:
            del row["public_payload"]
        if policy == "rua_replay":
            f = ROOT / case["replay"]["archive"] / "inference.jsonl"
            archive = [
                json.loads(line)["request"]["view"]["payload"]
                for line in f.read_text(encoding="utf8").splitlines()
            ]
            if archive != [step["observation"] for step in case["steps"]]:
                raise ValueError("the report does not exactly show every model input")
        target.write_bytes(
            json.dumps(case, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
        )
        print(policy, len(r["steps"]), case["score"]["reason"], case["score"]["progress"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    demo(p.parse_args().out)
