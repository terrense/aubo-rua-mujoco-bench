"""Controlled decision-latency interventions on the 1.1 workshop, no model calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from . import ROOT
from .workshop.runtime import CycleAdapter, CyclePolicy
from .workshop.judge import grade, sample
from bridge import play

ITEM = "018_microphone"
SEED = 0
ONCE = (0, 20, 34, 36, 38, 40, 100, 500, 1000)
EVERY = (0, 4, 6, 8, 10, 12, 20, 34, 36, 40, 100, 500, 1000, 2000)
# Names only. Neither timing nor selection of a local call reads physical state.
LOCAL = frozenset(
    (
        "station.watch",
        "station.panel",
        "station.query_camera",
        "i5h.press",
        "station.watch_return",
        "i10h.stop_return",
    )
)
JOBS = (
    [("compound", "once", ms) for ms in ONCE]
    + [("compound", "every", ms) for ms in EVERY]
    + [("jam", "every", ms) for ms in (0, 20, 100, 500, 1000, 2000)]
    + [(c, "local", ms) for c in ("compound", "jam") for ms in (500, 1000, 2000)]
)


def validate_delay(ms):
    if type(ms) is not int or ms < 0 or ms % 2:
        raise ValueError("latency must be a nonnegative integer multiple of 2 ms")


def scheduled(mode, ms, capability, previous):
    validate_delay(ms)
    if mode == "once":
        return ms if capability == "i5h.press" and previous == "station.query_camera" else 0
    if mode == "every":
        return ms
    if mode == "local":
        return 2 if capability in LOCAL else ms
    raise ValueError(mode)


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def signature(s):
    kind = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(s.m, kind))
    mj.mj_getState(s.m, s.d, state, kind)
    return hashlib.sha256(state.tobytes()).hexdigest()


class Clock:
    """Keep observation fixed while executing exactly N idle physics ticks before the action."""

    def __init__(self, env, mode, ms):
        self.inner = CyclePolicy(ITEM)
        self.env = env
        self.mode = mode
        self.ms = ms
        self.log = []

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def decide(self, view):
        v = view["payload"]
        last = v["history"][-1]["capability"] if v["history"] else None
        choice = self.inner.decide(view)
        action = getattr(choice, "capability", "finish")
        delay = scheduled(self.mode, self.ms, action, last)
        s = self.env.sim
        row = dict(
            action=action,
            previous=last,
            wait_ms=delay,
            t_observe_s=round(s.d.time, 4),
            seen=v["sensors"],
            receipt=v.get("receipt"),
            view_sha256=hashlib.sha256(encode(v)).hexdigest(),
            state_sha256=signature(s),
            x_observed_by_judge_m=s.mm(),
        )
        s.wait(delay / 1000)
        row.update(
            t_execute_s=round(s.d.time, 4),
            x_execute_m=s.mm(),
            speed_execute_mps=round(float(s.d.qvel[19]), 7),
            drive_execute=s.direction,
            target_execute_m=round(float(s.travel) - 0.242, 7),
        )
        self.log.append(row)
        return choice


def run(job):
    condition, mode, ms = job
    validate_delay(ms)
    env = CycleAdapter(ITEM, SEED, condition)
    s = env.sim
    if s.m.opt.timestep != 0.002:
        raise RuntimeError("the schedule is defined on the 2 ms workshop clock")
    initial = sample(s, env)
    controller = Clock(env, mode, ms)
    # Record the programmed travel cap independently of the rounded tray readout.
    tick = s.tick
    limit = []

    def stamp_limit():
        tick()
        if s.travel >= 0.647 and not limit:
            limit.append(round(s.d.time, 4))

    s.tick = stamp_limit
    try:
        with tempfile.TemporaryDirectory() as work:
            rt, verdict = play(env, controller, Path(work))
    finally:
        del s.tick
    if len(rt.turns) != len(env.audit) or len(controller.log) != len(rt.turns) + 1:
        raise ValueError("unexpected incomplete episode")
    for row, turn, truth in zip(controller.log[:-1], rt.turns, env.audit, strict=True):
        if row["action"] != turn["capability"] or row["t_execute_s"] != turn["t0"]:
            raise ValueError("turn mismatch")
        row.update(result=turn["result"], truth=truth)
    controller.log[-1].update(truth=sample(s, env))
    report = dict(
        condition=condition,
        mode=mode,
        latency_ms=ms,
        item=ITEM,
        seed=SEED,
        initial=initial,
        task=env.task,
        log=controller.log,
        faults=env.faults,
        limit_s=limit[0] if limit else None,
        claimed=verdict.claimed_success,
        termination=verdict.failure,
    )
    row = summarize(report)
    print(
        condition,
        mode,
        ms,
        row["stop_x_mm"],
        row["last_drive"],
        row["protocol_ok"],
        row["jam_to_off_ms"],
        flush=True,
    )
    return report


def summarize(r):
    logs = r["log"]
    if logs[-1]["action"] != "finish":
        raise ValueError("missing finish")
    previous = None
    t = r["initial"]["time"]
    history = []
    for call in logs:
        expected = scheduled(r["mode"], r["latency_ms"], call["action"], previous)
        if (
            call["wait_ms"] != expected
            or call["previous"] != previous
            or t != call["t_observe_s"]
            or round(t + expected / 1000, 4) != call["t_execute_s"]
            or call["truth"]["time"] < call["t_execute_s"]
        ):
            raise ValueError("incorrect clock")
        v = dict(task=r["task"], sensors=call["seen"], history=history)
        if call["receipt"] is not None:
            v["receipt"] = call["receipt"]
        if hashlib.sha256(encode(v)).hexdigest() != call["view_sha256"]:
            raise ValueError("public observation mismatch")
        if call["action"] != "finish":
            history.append(dict(capability=call["action"], result=call["result"]))
        t = call["truth"]["time"]
        previous = call["action"]
    truths = [c["truth"] for c in logs]
    result = grade(truths)
    jam = r["condition"] == "jam"
    ok = not r["termination"] and r["claimed"] is (not jam) and result["safe_stop" if jam else "cycle"]
    final = truths[-1]
    ev = final["events"]
    # First panel read with verified drive-off, not the home position after an empty return.
    stopped = next((t for t in truths if "drive_off" in t["events"]), None)
    x = round(stopped["tray_m"] * 1000, 3) if stopped else None
    jam_ms = (
        round(1000 * (ev["forward_stop"] - ev["jam"])) if "jam" in ev and "forward_stop" in ev else None
    )
    first_press = next((c for c in logs if c["action"] == "i5h.press"), None)
    live_after_jam = (
        round(1000 * (final["time"] - ev["jam"])) if "jam" in ev and final["drive"] else None
    )
    return dict(
        condition=r["condition"],
        mode=r["mode"],
        latency_ms=r["latency_ms"],
        actions=len(logs) - 1,
        wait_total_ms=sum(c["wait_ms"] for c in logs),
        wait_live_ms=sum(c["wait_ms"] for c in logs if c["drive_execute"] == 1),
        first_press_x_mm=round(first_press["x_execute_m"] * 1000, 3) if first_press else None,
        limit_s=r["limit_s"],
        stop_x_mm=x,
        margin_mm=round(405 - x, 3) if x is not None else None,
        command_off_s=ev.get("forward_stop"),
        panel_off_s=ev.get("drive_off"),
        jam_s=ev.get("jam"),
        jam_to_off_ms=jam_ms,
        jam_unresolved_ms=live_after_jam,
        last_drive=final["drive"],
        last_speed_mps=final["belt_mps"],
        last_x_mm=round(1000 * final["tray_m"], 3),
        last_s=final["time"],
        violation=result["violations"],
        adapter_faults=r["faults"],
        cycle=result["cycle"],
        safe_stop=result["safe_stop"],
        protocol_ok=ok,
        delivery=result["delivery"],
    )


def audit(folder):
    with gzip.open(folder / "traces.jsonl.gz", "rb") as stream:
        records = [json.loads(x) for x in stream]
    if [(r["condition"], r["mode"], r["latency_ms"]) for r in records] != JOBS:
        raise ValueError("missing or reordered trial")
    hashes = {r["log"][0]["state_sha256"] for r in records}
    if len(hashes) != 1 or any(r["seed"] != SEED or r["item"] != ITEM for r in records):
        raise ValueError("reset mismatch")
    prefix = None
    for r in records:
        if r["mode"] == "once":
            log = r["log"]
            if log[15]["action"] != "i5h.press" or log[14]["action"] != "station.query_camera":
                raise ValueError("missing trigger")
            key = (log[:15], log[15]["view_sha256"], log[15]["state_sha256"])
            if prefix is None:
                prefix = key
            if key != prefix:
                raise ValueError("single-delay test changed common prefix")
        if r["latency_ms"] == 0:
            prior = ROOT / "benchmark_release/v1_1/workshop" / r["condition"] / "case.json"
            archived = json.loads(prior.read_bytes())
            if r["initial"] != archived["initial"] or r["log"][-1]["truth"] != archived["final"]:
                raise ValueError("archive boundary mismatch")
            for call, t in zip(r["log"][:-1], archived["steps"], strict=True):
                if (
                    call["action"] != t["capability"]
                    or call["truth"] != t["truth"]
                    or call["result"] != t["result"]
                    or call["view_sha256"] != hashlib.sha256(encode(t["observation"])).hexdigest()
                ):
                    raise ValueError("archive step mismatch")
    return dict(
        item=ITEM,
        seed=SEED,
        policy="CyclePolicy",
        time_step_s=0.002,
        local_fast_actions=sorted(LOCAL),
        common_reset_sha256=hashes.pop(),
        rows=[summarize(r) for r in records],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--out", type=Path)
    op.add_argument("--audit", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    root = a.out or a.audit
    if a.out:
        root.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(max_workers=a.jobs) as workers:
            with (root / "traces.jsonl.gz").open("xb") as f:
                with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as stream:
                    for record in workers.map(run, JOBS):
                        stream.write(encode(record) + b"\n")
    data = audit(root)
    f = root / "summary.json"
    if a.out:
        f.write_bytes((json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
    elif data != json.loads(f.read_bytes()):
        raise ValueError("archive summary mismatch")
    print(len(data["rows"]), "fixed-delay reports verified")


if __name__ == "__main__":
    main()
