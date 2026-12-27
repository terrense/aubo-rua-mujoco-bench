"""Local commissioning only. Drive the physical adapter one skill at a time.

This is not the public benchmark runner and produces no RUA score. Optional
images are rendered directly from the simulated poses. No hosted calls.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj

from benchmark.scenes import ITEMS, SCENES, build_scene, fixture_check
from compare import Reference
from bridge import Finish


def checkout(job):
    scene, route, oid, condition, render_path = job
    env = build_scene(scene, route, oid, 0, condition)
    ref = Reference(route, env.sim.item["object_id"])
    ref.reset()
    history = []
    for _ in range(32):
        action = ref.decide(dict(payload=dict(task=env.task, sensors=env.public(), history=history)))
        if isinstance(action, Finish):
            break
        receipt, _ = env.apply(action.capability)
        history.append(dict(capability=action.capability, result=receipt))
    check = fixture_check(env)
    if render_path:
        render(env, route, render_path)
    return dict(
        scene=scene,
        route=route,
        item=oid,
        condition=condition,
        seed=0,
        successful=env.success(),
        errors=env.sim.errors,
        fixture=check,
    )


def render(env, route, directory):
    from PIL import Image

    sim = env.sim
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, 0.845]
    cam.distance = 0.95
    cam.azimuth = 105.0
    cam.elevation = -19.0
    if route == "relay":
        target = sim.events["on_A"] + 0.68
        cam.lookat[:] = [0.0, 0.0, 0.735]
        cam.azimuth = 75.0
        cam.elevation = -47.0
        cam.distance = 0.80
    elif route == "direct":
        target = sim.events["both"]
        cam.distance = 0.72
        cam.azimuth, cam.elevation = 116.0, -30.0
        if env.scene_id == "bench":
            cam.lookat[2] = 0.78
    elif env.scene_id == "slow_line":
        target = sim.events["through"] - 0.06
        cam.azimuth, cam.elevation = 157.0, -21.0
        cam.lookat[:] = [0.155, 0, 0.709]
        cam.distance = 0.74
    else:
        target = sim.events["through"]
        cam.azimuth, cam.elevation = 78.0, -19.0
        cam.lookat[:] = [-0.14, 0, 0.77]
        cam.distance = 2.65

    closest = min(sim.hist, key=lambda row: abs(row[0] - target))
    data = mj.MjData(sim.m)
    data.qpos[:] = closest[1]
    mj.mj_forward(sim.m, data)
    if route == "conveyor":
        for index in range(2):
            sim.m.geom(f"lamp{index}").rgba[:] = (
                [0.06, 1, 0.18, 1] if closest[-1][3] else [1, 0.78, 0.015, 1]
            )
    with mj.Renderer(sim.m, height=450, width=800) as renderer:
        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(directory / f"{env.scene_id}_{route}.png")


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames", type=Path, help="Render a microphone keyframe for each supported route"
    )
    parser.add_argument("--smoke", type=Path, help="Write 66 extra equipment checks to a new JSONL file")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not args.frames and not args.smoke:
        parser.error("select --frames, --smoke or both")
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=False)
        for name, routes in SCENES.items():
            for route in routes:
                result = checkout((name, route, "018_microphone", "compound", args.frames))
                print(name, route, result["fixture"], flush=True)
    if args.smoke:
        args.smoke.parent.mkdir(parents=True, exist_ok=True)
        jobs = [
            (name, SCENES[name][0], oid, case, None)
            for oid in ITEMS
            for name in ("nest", "portal", "slow_line")
            for case in ("compound", "clean")
        ]
        with args.smoke.open("x", encoding="utf8", newline="\n") as out, ProcessPoolExecutor(
            args.jobs
        ) as pool:
            rows = list(pool.map(checkout, jobs))
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        passed = sum(r["successful"] and r["fixture"]["ok"] and not r["errors"] for r in rows)
        print(f"Verified {passed} / {len(rows)} commissioning cases")
        if passed != len(rows):
            raise SystemExit(1)
