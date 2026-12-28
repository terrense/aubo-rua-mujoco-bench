"""Offline verification. Reconstruct both the private envelope and the separate guest stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import gzip
from pathlib import Path
from . import sensor_run as run, pilot_api as api, sensor_broker as broker
from .sensor_reference import choose
from .sensor_wire import interpret, transition
from .sensor_audit import match, private_replay
from .pilot_grade import evaluate
from .shared.wire import read, records, write, verify, require


def audit_calls(folder, kind, seen):
    c = read(folder / "case.json")
    out = read(folder / "outcome.json")
    calls = records(folder / "calls.jsonl")
    log = iter(calls)
    frames = records(folder / "frames.jsonl")
    h = out["history"]
    steps = h + ([out["terminal_attempt"]] if out["terminal_attempt"] else [])
    guest = records(folder / "guest.jsonl")
    offset = c["start"]
    require(len(steps) == len(frames) == len(guest) + offset, "frame count")
    prior = []
    used = False
    for i, (frame, step) in enumerate(zip(frames, steps)):
        broker.validate_obs(frame, c["mode"])
        match(step["obs"], frame, "view")
        frame = api.frame(frame, c["mode"])
        if i < offset:
            match(dict(api.setup(frame), obs_seq=i, request_id="op-" + str(i)), step["request"], "prefix")
            continue
        match(frame, guest[i - offset], "guest frame")
        if kind == "reference":
            action = choose(frame, prior, c["mode"])
        else:
            it = broker.requests_for(frame, prior, used)
            msg = next(it)
            cost = 0
            while True:
                event = next(log)
                require(event["step"] == i and msg["op"] == event["kind"], "phase")
                match(api.payload(c["mode"], msg), event["request"], "nonpublic provider field")
                cost += event["elapsed_ns"]
                if kind == "hosted":
                    rid = event["id"]
                    u = event["usage"]
                    require(
                        event["model"] == broker.MODEL
                        and rid
                        and rid not in seen
                        and u["total_tokens"] == u["completion_tokens"] + u["prompt_tokens"],
                        "model receipt",
                    )
                    seen.add(rid)
                else:
                    require(event["model"] == "fixture", "offline scope")
                if msg["op"] == "decision":
                    break
                used = True
                msg = it.send(event["raw"])
            if step.get("request"):
                require(cost <= step["elapsed_ns"], "provider wait omitted")
            action = interpret(event["raw"], frame["tools"])
        if step.get("request"):
            match(dict(action, obs_seq=i, request_id="op-" + str(i)), step["request"], "substitution")
        if i + 1 < len(frames):
            prior.append(transition(frame, action, frames[i + 1]))
    require(next(log, None) is None, "trailing model call")
    return len(calls)


def audit(root, kind, jobs=2):
    parent = root / kind
    cases = records(parent / "plan.jsonl")
    rows = records(parent / "episodes.jsonl")
    require(len(rows) == len(cases) and len(set(x["episode_id"] for x in cases)) == len(cases), "coverage")
    seen = set()
    folders = []
    count = 0
    for row, c in zip(rows, cases):
        folder = parent / "episodes" / c["episode_id"]
        folders.append(folder)
        match(c, read(folder / "case.json"), "case")
        score = read(folder / "score.json")
        match(score, {k: row[k] for k in score}, "summary")
        require(
            all(
                row[k] == c[k] for k in ("mode", "clock", "variant", "episode_id", "seed", "layout", "task")
            ),
            "summary assignment",
        )
        count += audit_calls(folder, kind, seen)
        require(read(folder / "runtime.json") == read(root / "isolation.json")[0]["runtime"], "runtime")
        raw = json.loads(gzip.decompress((folder / "signals.json.gz").read_bytes()))
        phase = evaluate(c, raw, read(folder / "outcome.json"), read(folder / "authority.json"), score)
        match(phase, read(folder / "stages.json"), "phase disagreement")
        require(all(row[k] == phase[k] for k in ("compliant", "autonomous", "exposed")), "phase summary")
    require(count == sum(row["calls"] for row in rows), "calls")
    match(run.summarize(rows), read(parent / "summary.json"), "totals")
    with ProcessPoolExecutor(jobs) as pool:
        proof = list(pool.map(private_replay, folders))
    return dict(
        kind=kind,
        n=len(proof),
        ticks=sum(x["ticks"] for x in proof),
        frames=sum(x["frames"] for x in proof),
        samples=sum(x["samples"] for x in proof),
        calls=count,
        unique_provider_ids=len(seen),
        replay=proof,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    digest = verify(args.root)
    require(not args.out.exists(), "fresh output required")
    batches = []
    for kind in read(args.root / "run.json")["batches"]:
        report = audit(args.root, kind, 3)
        match(report, read(args.root / (kind + "-audit.json")), "offline replay")
        batches.append(report)
    write(args.out, dict(digest=digest, batches=batches))
    print("verified", digest, [(b["n"], b["frames"], b["calls"]) for b in batches])
