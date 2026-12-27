"""Produce a paired physical audit and controlled observation gallery. Offline, clean tasks only."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(task, out):
    from .bench import skill_track, rollout

    rua, commands = skill_track(task)
    name = task.scene + "_" + task.route
    file = out / (name + ".npz")
    np.savez_compressed(file, targets=commands, period_s=0.002)
    public_keys = {"time_s", "rgb", "depth_m", "qpos", "qvel", "instruction"}
    pointer = 0

    def replay(obs):
        nonlocal pointer
        require(observation_is_public(obs, public_keys), "unexpected public inputs")
        if pointer >= len(commands):
            return None
        chunk = commands[pointer : pointer + 128]
        pointer += len(chunk)
        return chunk

    low = rollout(replay, task, width=320, height=180)
    return dict(
        task=asdict(task),
        rua=rua,
        continuous=low,
        policy="open_loop_command_replay",
        artifact=file.name,
        readings=low["chunks"] + 1,
    )


def observation_is_public(obs, keys):
    return (
        set(obs) == keys
        and obs["rgb"].shape == (180, 320, 3)
        and obs["depth_m"].shape == (180, 320)
        and np.isfinite(obs["depth_m"]).all()
        and obs["qpos"].shape == obs["qvel"].shape == (16,)
    )


def visual_interventions(out, pair):
    from .bench import APPEARANCE, ChunkEnv, Task
    from PIL import Image

    task = Task(**pair["task"])
    with np.load(out / pair["artifact"]) as f:
        commands = f["targets"]
    rua = pair["rua"]
    t = rua["grade"]["events"]["both"]
    count = round((t - rua["reset_time_s"]) / 0.002)
    out = out / "frames"
    out.mkdir()
    records = []
    for setting in APPEARANCE:
        # Change a render parameter at reset, then replay the same control prefix from tick 1.
        with ChunkEnv(task, variant=setting, width=640, height=360) as env:
            obs = env.reset()
            camera = env.calibration()["camera"]
            for k in range(0, count, 128):
                obs, stopped = env.step(commands[k : min(k + 128, count)])
                require(not stopped, "unexpected stop")
            checkpoint = env.finish()
        require(checkpoint["grade"]["events"].get("both") == t, "different transfer event")
        file = out / (setting + ".png")
        Image.fromarray(obs["rgb"]).save(file)
        if setting == "nominal":
            nominal = obs
        records.append(
            dict(
                variant=setting,
                path="frames/" + file.name,
                png_sha256=checksum(file),
                time_s=t,
                calibration=camera,
                prefix_state_sha256=checkpoint["integration_history_sha256"],
                depth_sha256=hashlib.sha256(obs["depth_m"].tobytes()).hexdigest(),
                mean_absolute_rgb_change=float(np.abs(obs["rgb"].astype(int) - nominal["rgb"]).mean()),
            )
        )
    return records


def validate(report, out):
    require(len(report["pairs"]) == 4, "expected four physical pairs")
    for p in report["pairs"]:
        a, b = p["rua"], p["continuous"]
        for key in (
            "start_state_sha256",
            "controls_sha256",
            "integration_history_sha256",
            "physics_ticks",
            "grade",
            "fixture",
            "native_events",
        ):
            require(a[key] == b[key], "pair drift: " + key)
        require(a["grade"]["events"] == a["native_events"], "physical milestone drift")
        require(a["grade"]["success"] and a["claim"] and a["framework"], "task incomplete")
        with np.load(out / p["artifact"], allow_pickle=False) as f:
            commands = f["targets"]
            require(
                float(f["period_s"]) == 0.002 and commands.shape == (a["physics_ticks"], 16),
                "control shape",
            )
            require(hashlib.sha256(commands.tobytes()).hexdigest() == a["controls_sha256"], "command hash")
    gallery = report["gallery"]
    require(
        len(gallery) == 5 and len({r["prefix_state_sha256"] for r in gallery}) == 1,
        "gallery physics drift",
    )
    require(all(x["mean_absolute_rgb_change"] > 0 for x in gallery[1:]), "unchanged image")
    require(len({r["depth_sha256"] for r in gallery}) == 2, "geometry depth mismatch")
    for row in gallery:
        require(checksum(out / row["path"]) == row["png_sha256"], "gallery file changed")
    require(not report["negative"]["grade"]["success"], "hold-only false positive")
    return sum(p["rua"]["physics_ticks"] for p in report["pairs"])


def produce(out):
    from .bench import Task, ChunkEnv
    import mujoco as mj

    out.mkdir(parents=True, exist_ok=False)
    pairs = []
    for scene, route in [("bench", "direct"), ("bench", "relay"), ("portal", "direct"), ("nest", "relay")]:
        p = pair(Task(scene, route), out)
        pairs.append(p)
        print(scene, route, p["rua"]["grade"]["events"], flush=True)
    gallery = visual_interventions(out, pairs[0])
    with ChunkEnv(horizon=0.20) as env:
        obs = env.reset()
        _, blocked = env.step(np.tile(obs["qpos"], (100, 1)))
        require(blocked, "budget not applied")
        negative = env.finish()
    report = dict(
        engine="MuJoCo",
        version=mj.__version__,
        condition="clean",
        description="Controller parity check, not a trained visual policy result.",
        pairs=pairs,
        gallery=gallery,
        negative=negative,
    )
    validate(report, out)
    (out / "summary.json").write_bytes(
        (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--audit", type=Path)
    a = p.parse_args()
    r = produce(a.out) if a.out else json.loads((a.audit / "summary.json").read_bytes())
    print("verified paired physics ticks:", validate(r, a.audit or a.out))
