"""Render four newly simulated motions, verifying the scored traces before export."""
import argparse
import json
import gzip
import os
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .run import evaluate, suite

PANELS = [
    ("reverse", "018_microphone", "REVERSE", "i5H → i10H", "cohold"),
    ("orientation", "032_screwdriver", "ORIENTATION", "目标方向  +22°", "placed"),
    ("regrasp", "018_microphone", "REGRASP", "台面松手 · 改抓中央", "regrip"),
    ("joint_carry", "lab_beam", "JOINT LIFT", "双臂同步搬运  140 mm", "cross_together"),
]


def capture(s, task, mark):
    t = mark - 0.44 if task == "joint_carry" else mark + 0.1 if task == "regrasp" else mark
    at, q, *_ = min(s.hist, key=lambda h: abs(h[0] - t))
    m = s.m
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.qpos[-7:-4]
    cam.lookat[2] += 0.032
    cam.azimuth = 83
    cam.elevation = -18
    cam.distance = 0.535
    if task == "orientation":
        cam.lookat[2] -= 0.032
        cam.azimuth = 90
        cam.elevation = -85
        cam.distance = 0.395
    if task == "joint_carry":
        cam.azimuth = 71
        cam.distance = 0.57
        cam.elevation = -31
    if task == "regrasp":
        cam.azimuth = 105
        cam.elevation = -23
        cam.distance = 0.495
    m.vis.rgba.fog[:3] = (0.08, 0.13, 0.18)
    with mj.Renderer(m, height=552, width=940) as renderer:
        renderer.update_scene(d, camera=cam)
        return Image.fromarray(renderer.render()), at


def render(root):
    archive = {
        x["id"]: x
        for x in (
            json.loads(row)
            for row in gzip.decompress((root / "evidence.jsonl.gz").read_bytes()).splitlines()
        )
    }
    w, h = 940, 552
    gap = 16
    img = Image.new("RGB", (2 * w + 3 * gap, 2 * (h + 86) + 3 * gap), "#07141f")
    dr = ImageDraw.Draw(img)
    font = lambda n: ImageFont.truetype(os.getenv("RUA_FONT", "C:/Windows/Fonts/msyhbd.ttc"), n)
    for i, (task, item, tag, title, milestone) in enumerate(PANELS):
        config = next(c for c in suite() if c[0] == task and c[1] == item)
        trace, s = evaluate(config, return_sim=True)
        stored = archive[trace["id"]]
        if not trace["score"]["success"] or trace["segments"] != stored["segments"]:
            raise ValueError("could not reproduce " + task)
        frame, t = capture(s, task, trace["score"]["milestones_s"][milestone])
        x = gap + (i % 2) * (w + gap)
        y = gap + (i // 2) * (h + 86 + gap)
        img.paste(frame, (x, y))
        dr.rectangle((x, y + h, x + w - 1, y + h + 85), fill="#132939")
        dr.text((x + 24, y + h + 43), tag, font=font(23), fill="#78e0ce", anchor="lm")
        dr.text((x + 312, y + h + 43), title, font=font(27), fill="#eef6fa", anchor="lm")
        dr.text((x + w - 24, y + h + 43), f"{t:.2f} s", font=font(24), fill="#a9c1d2", anchor="rm")
    img.save(root / "overview.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    render(p.parse_args().folder)
