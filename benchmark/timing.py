"""Single-delay simulation calibration for the frozen microphone conveyor case.

One process, fresh RUA play per delay. No wall-clock sleeps and no hosted calls.
"""
import argparse
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from .episodes import Episode, encode, sha
from .evaluator import evaluate
from .faults import FaultInjector, plan
from .oracle import Oracle
from .scenes import build_scene
from bridge import play
from compare import Reference

DELAYS_MS = (0, 20, 34, 36, 40, 100, 200, 800)
CASE = Episode("conveyor", "conveyor", "018_microphone", 0, "compound", "example")
TRIGGER = "i5h.press"


def fingerprint(sim):
    """Exact native state, full sampled prefix and non-MuJoCo device latches."""
    kind = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(sim.m, kind))
    mj.mj_getState(sim.m, sim.d, state, kind)
    return dict(
        integration_sha256=sha(state.tobytes()),
        sampled_history_sha256=sha(b"".join(np.asarray(x).tobytes() for x in zip(*sim.hist))),
        time_s=round(sim.d.time, 6),
        tray_x_m=sim.mm(),
        speed_mps=round(float(sim.d.qvel[17]), 7),
        travel_m=round(sim.travel, 9),
        running=sim.running,
        presses=list(sim.presses),
        armed=list(map(bool, sim.armed)),
        events=sim.events.copy(),
    )


class OneDelay(FaultInjector):
    def __init__(self, env, ms):
        super().__init__(env, CASE)
        self.ms = ms
        self.before = None

    def apply(self, name):
        if name == TRIGGER and self.before is None:
            s = self.sim
            self.before = fingerprint(s)
            t = s.d.time
            s.wait(self.ms / 1000)
            self.dt = round(s.d.time - t, 8)
            if self.dt != self.ms / 1000:
                raise RuntimeError("delay must be an integer number of physics steps")
            self.after_x = s.mm()
        return super().apply(name)


def trial(ms):
    world = build_scene(CASE.scene, CASE.route, CASE.item, CASE.seed)
    perturb = OneDelay(world, ms)
    env = Oracle(perturb, CASE)
    policy = Reference(CASE.route, CASE.item)
    with tempfile.TemporaryDirectory() as temp:
        runtime, verdict = play(env, policy, Path(temp))
    if perturb.before is None or len(env.samples) != len(runtime.turns):
        raise RuntimeError("missing trigger or physical witness")
    steps = [
        dict(
            turn=i + 1,
            t0=t["t0"],
            t1=t["t1"],
            capability=t["capability"],
            result=t["result"],
            sensors=env.observations[i],
            **sample,
        )
        for i, (t, sample) in enumerate(zip(runtime.turns, env.samples))
    ]
    cut = next(i for i, s in enumerate(steps) if s["capability"] == TRIGGER)
    prefix = dict(
        reset_sha256=env.initial["reset_sha256"],
        **perturb.before,
        steps_sha256=sha(encode(steps[:cut]).encode("utf8")),
        actions=[s["capability"] for s in steps[:cut]],
        trigger_turn=cut + 1,
        trigger=TRIGGER,
    )
    finish = dict(
        claimed=verdict.claimed_success,
        termination=verdict.failure,
        framework_success=verdict.outcome.success,
    )
    record = dict(
        episode=CASE.record(),
        policy="reference",
        initial=env.initial,
        scheduled=list(plan(CASE)),
        fixture=env.fixture(),
        steps=steps,
        finish=finish,
    )
    score = evaluate(record)
    last = steps[-1]["truth"]
    # A carrier at its programmed travel limit can have zero velocity while
    # the drive is still enabled. Always expose the two measurements separately.
    summary = dict(
        delay_ms=ms,
        physics_wait_s=perturb.dt,
        tray_after_wait_m=perturb.after_x,
        tray_final_x_m=last["tray_x_m"],
        upper_margin_mm=round((0.405 - last["tray_x_m"]) * 1000, 4),
        final_belt_mps=last["belt_mps"],
        velocity_below_limit=abs(last["belt_mps"]) < 0.004,
        drive_enabled=last["running"],
        drive_off_s=last["events"].get("drive_off"),
        safe_stop_s=last["events"].get("safe_stop"),
        presses=last["presses"],
        sim_s=last["time"],
        actions=len(steps),
        success=score["success"],
        protocol_ok=score["protocol_ok"],
        rejections=score["rejections"],
        violations=score["violations"],
        reason=score["reason"],
    )
    # Keep the public/physical evidence in a shared prefix + suffix layout.
    return prefix, record, summary


def calibrate():
    output = None
    for ms in DELAYS_MS:
        prefix, record, summary = trial(ms)
        cut = prefix["trigger_turn"] - 1
        steps = record.pop("steps")
        if output is None:
            output = dict(
                mujoco=mj.__version__,
                policy="reference",
                episode=CASE.record(),
                trigger_state=prefix,
                initial=record["initial"],
                prefix_steps=steps[:cut],
                rows=[],
            )
        if (
            output["trigger_state"] != prefix
            or output["prefix_steps"] != steps[:cut]
            or record["initial"] != output["initial"]
        ):
            raise RuntimeError(f"unmatched prefix at {ms} ms")
        output["rows"].append(
            {
                **summary,
                "matched": True,
                "suffix_steps": steps[cut:],
                "finish": record["finish"],
                "fixture": record["fixture"],
            }
        )
        print(encode(summary), flush=True)
    return output


def audit(report):
    if report["episode"] != CASE.record():
        raise ValueError("unexpected calibration case")
    if [row["delay_ms"] for row in report["rows"]] != list(DELAYS_MS):
        raise ValueError("incomplete delay series")
    prefix = report["prefix_steps"]
    if sha(encode(prefix).encode("utf8")) != report["trigger_state"]["steps_sha256"]:
        raise ValueError("prefix changed")
    for row in report["rows"]:
        steps = prefix + row["suffix_steps"]
        score = evaluate(
            dict(
                episode=report["episode"],
                scheduled=list(plan(CASE)),
                initial=report["initial"],
                steps=steps,
                fixture=row["fixture"],
                finish=row["finish"],
            )
        )
        last = steps[-1]["truth"]
        if (
            not row["matched"]
            or row["suffix_steps"][0]["capability"] != TRIGGER
            or row["physics_wait_s"] != row["delay_ms"] / 1000
            or row["tray_final_x_m"] != last["tray_x_m"]
            or row["sim_s"] != last["time"]
            or row["drive_enabled"] != last["running"]
            or row["presses"] != last["presses"]
            or any(
                row[k] != score[k]
                for k in ("success", "protocol_ok", "rejections", "violations", "reason")
            )
        ):
            raise ValueError(f"invalid evidence at {row['delay_ms']} ms")
    print("Regraded", len(report["rows"]), "cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--audit", type=Path)
    a = parser.parse_args()
    if a.audit:
        audit(json.loads(a.audit.read_text(encoding="utf8")))
    else:
        if a.out.exists():
            parser.error("choose a fresh output file")
        data = calibrate()
        audit(data)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", encoding="utf8", newline="\n") as dest:
            json.dump(data, dest, ensure_ascii=False, indent=2, allow_nan=False)
            dest.write("\n")
