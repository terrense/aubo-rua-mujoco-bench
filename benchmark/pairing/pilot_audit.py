"""Offline verification. Reconstruct both the private envelope and the separate guest stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import gzip
from pathlib import Path
from . import sensor_run as run, pilot_api as api, sensor_broker as broker
from .sensor_reference import choose
from .sensor_wire import interpret, transition
from .sensor_audit import match
from .pilot_plant import Plant
from .pilot_grade import evaluate
from .shared.wire import read, records, write, verify, require, encode


def private_replay(folder):
    case = read(folder / "case.json")
    out = read(folder / "outcome.json")
    env = Plant(case)
    match(read(folder / "initial.json"), run.physical(env), "initial")
    env.deadline = case["limit_ticks"]
    gate = run.Gate(env, case["budget"])
    frames = records(folder / "frames.jsonl")
    h = out["history"]
    last = out["terminal_attempt"]
    steps = h + ([last] if last else [])
    require(len(frames) == len(steps), "missing frame")
    scaled = 0
    elapsed = 0
    rate = {"0": 0, "1/8": 1, "1/4": 2, "1": 8}[case["clock"]]
    for i, step in enumerate(steps):
        o = run.observation(case, env, i)
        match(step["obs"], o, "observed value")
        match(frames[i], o, "private envelope")
        elapsed += step["elapsed_ns"]
        require(step["elapsed_ns"] >= 0, "clock reversal")
        delay = step["tick"] - env.tick
        scaled += delay
        if step is not last or step.get("request"):
            require(scaled == elapsed * rate // 16000000, "clock mismatch")
        env.advance(delay)
        if step["request"] is not None:
            try:
                receipt = gate.submit(step["request"], o)
            except TimeoutError:
                require(step is last and env.tick == env.deadline, "unexpected cutoff")
            else:
                require(step is not last, "unexpected terminal")
                match(step["reply"], receipt, "receipt mismatch")
        require(env.tick == step["end_tick"], "elapsed mismatch")
    raw = run.clean(env.evidence())
    # Independent first-edge check against the complete delayed sensor trace.
    for step in h:
        req = step["request"]
        if req.get("skill") != "wait":
            continue
        begin = step["tick"]
        limit = begin + min(req["args"]["ticks"], 250)  # public 500 ms heartbeat
        view = step["obs"]["sensors"]
        for t in range(begin, step["end_tick"] + 1):
            now = raw["sensors"][t // 5][1]
            changed = any(type(v) is bool and now[k] != v for k, v in view.items())
            require((t == limit or changed) == (t == step["end_tick"]), "unexpected wait interval")
    require(encode(raw) == gzip.decompress((folder / "signals.json.gz").read_bytes()), "physical witness")
    score = run.judge.grade(case, raw, out)
    match(read(folder / "score.json"), score, "grade")
    match(read(folder / "authority.json"), run.judge.authority(case, raw, out), "authority")
    require(score["authority_valid"], "invalid authority")
    return dict(id=folder.name, ticks=env.tick, frames=len(frames), samples=len(raw["sensors"]))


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
