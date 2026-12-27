"""Inspect a single case in a fresh directory. Offline unless live DeepSeek is explicitly selected."""
import argparse
from pathlib import Path
import os
import json
from .episodes import Episode, ITEMS, generate
from .runtime import execute
from .evaluator import explain
from . import ROOT


def single(ep, policy, out, cap):
    if policy == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise ValueError("live mode requires DEEPSEEK_API_KEY in the process environment")
    if out.exists():
        raise FileExistsError("choose a fresh directory")
    out.mkdir(parents=True)
    motion = out / "motion.npz"
    if policy == "deepseek":
        from flash import Flash, Limit
        from bridge import HostedModelPolicy, INSTRUCTIONS, compact
        from .scenes import build_scene

        descriptions = build_scene(ep.scene, ep.route, ep.item, ep.seed).caps
        prompt = INSTRUCTIONS + compact(dict(sorted(descriptions.items())))
        (out / "system.txt").write_text(prompt, encoding="utf8")

        def factory(names):
            return HostedModelPolicy(
                list(names), provider="deepseek", system_prompt=prompt, temperature=0.1, timeout_sec=50
            )

        with Flash(out, os.environ["DEEPSEEK_API_KEY"], Limit(cap)).connect():
            record = execute(ep, policy=policy, capture=motion, factory=factory)
    else:
        record = execute(ep, policy=policy, capture=motion)
    case = explain(record, policy)
    for row in case["steps"]:
        row.pop("public_payload", None)
    (out / "case.json").write_bytes(json.dumps(case, indent=2, ensure_ascii=False).encode("utf8"))
    print(json.dumps(case["score"], ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", default="conveyor")
    p.add_argument("--route", default="conveyor")
    p.add_argument("--item", default="018")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--condition", default="compound")
    p.add_argument("--episode-id", help="frozen manifest ID; overrides individual fields")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--policy",
        default="reference",
        help="reference, verified_memory, rua_replay, python:module:factory or deepseek (billable)",
    )
    p.add_argument("--cap", type=int, choices=range(1, 33), default=32, metavar="1..32")
    a = p.parse_args()
    if a.episode_id:
        ep = next((x for x in generate() if x.id == a.episode_id), None)
        if ep is None:
            p.error("unknown episode ID")
    else:
        item = next((s for s in ITEMS if a.item in (s, s.split("_")[0])), None)
        if not item:
            p.error("unknown object")
        ep = Episode(a.scene, a.route, item, a.seed, a.condition, "example")
    single(ep, a.policy, a.out, a.cap)
