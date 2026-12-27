"""Render three contact sheets from live training rollouts, without network access."""
import argparse
from pathlib import Path
import os

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .core import cases, make, tasks

OUT = Path(__file__).resolve().parents[2] / "docs" / "factory"
STYLE = {
    "A": ("transfer", "双机协作与转运", "#68ddc6"),
    "L": ("line", "产线与移动物流", "#ffb25d"),
    "M": ("machine", "机械工位与质检", "#8cbcff"),
}
CARGO = (
    "018_microphone",
    "030_drill",
    "091_kettle",
    "057_toycar",
    "112_tea-box",
    "061_battery",
    "046_alarm-clock",
    "001_bottle",
    "099_fan",
    "089_globe",
)
# Sample time in simulated seconds, indexed by task number. Each scene starts from reset.
AT = {
    "A": (5.34, 6.64, 4.68, 4.43, 8.08, 2.74, 6.96, 9.14, 2.74, 4.02),
    "L": (1.13, 0.49, 1.26, 1.57, 1.88, 1.06, 1.31, 2.43, 1.72, 1.14),
    "M": (1.39, 1.80, 1.76, 1.63, 1.03, 1.54, 2.71, 1.08, 1.12, 2.43),
}
# Authorial camera placement only. No changes to scene or state.
# x, y, z of focus, distance, azimuth, elevation
CAM = {
    "A01": (0, 0, 0.178, 0.585, 75, -17),
    "A02": (0, 0, 0.070, 0.535, 116, -32),
    "A03": (0, 0, 0.136, 0.845, 102, -18),
    "A04": (0.292, 0, 0.096, 0.471, 73, -23),
    "A05": (-0.129, 0.069, 0.132, 0.677, 117, -25),
    "A06": (-0.246, 0, 0.076, 0.538, 89, -25),
    "A07": (0, 0.07, 0.185, 0.475, 29, -22),
    "A08": (0.035, 0.06, 0.115, 0.76, 104, -19),
    "A09": (0, 0.097, 0.056, 0.467, 126, -39),
    "A10": (0, 0, 0.134, 0.493, 115, -18),
    "L01": (0, 0, 0.067, 0.965, 99, -48),
    "L02": (0, 0, 0.022, 1.104, 64, -43),
    "L03": (0, 0, 0.106, 0.855, 102, -34),
    "L04": (0, 0, 0.274, 0.970, 72, -24),
    "L05": (0, 0, 0.119, 0.802, 78, -22),
    "L06": (0, 0, 0.125, 0.823, 111, -24),
    "L07": (0, 0, 0.093, 1.25, 80, -43),
    "L08": (0, 0, 0.151, 0.784, 102, -23),
    "L09": (0, 0, 0.121, 0.902, 72, -37),
    "L10": (0, 0, 0.255, 0.996, 109, -16),
    "M01": (0, 0, 0.218, 0.634, 61, -22),
    "M02": (0, 0, 0.181, 0.570, 107, -28),
    "M03": (0, 0, 0.194, 0.587, 137, -37),
    "M04": (0, 0, 0.170, 0.500, 113, -24),
    "M05": (0, 0, 0.207, 0.621, 106, -17),
    "M06": (0, 0, 0.213, 0.501, 105, -14),
    "M07": (0, 0, 0.197, 0.583, 113, -14),
    "M08": (0, 0, 0.189, 0.536, 120, -25),
    "M09": (0, 0, 0.186, 0.612, 67, -25),
}


def view(env, code):
    cam = env.camera
    if code in CAM:
        x, y, z, distance, az, el = CAM[code]
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = (x, y, z)
        cam.azimuth, cam.elevation, cam.distance = az, el, distance
    with mj.Renderer(env.m, height=672, width=1344) as renderer:
        renderer.update_scene(env.d, camera=cam)
        return Image.fromarray(renderer.render())


def capture(case, at):
    env = make(case, visual=True)
    frame = None

    def advance():
        nonlocal frame
        env.tick()
        if frame is None and abs(env.d.time - at) < 1e-6:
            frame = view(env, case.task)

    for _ in range(32):
        name = env.expert(env.observe())
        if name == "finish":
            break
        env.step(name, advance)
    result = env.grade()
    if frame is None or not result["passed"]:
        raise ValueError((case.key, at, result))
    return frame, env.item["label"] if case.asset else ""


def sheet(group, out, font):
    filename, heading, accent = STYLE[group]
    label, info, title, heading_font = (ImageFont.truetype(font, n) for n in (26, 23, 31, 46))
    width, height, gap, pad = 768, 384, 22, 32
    row = height + 80
    page = Image.new("RGB", (width * 2 + gap + 2 * pad, 132 + 5 * row + 6), "#071622")
    d = ImageDraw.Draw(page)
    d.rectangle((pad, 28, pad + 9, 95), fill=accent)
    d.text((pad + 34, 59), heading, font=heading_font, fill="#f3f7fb", anchor="lm")
    d.text(
        (page.width - pad, 44),
        "MuJoCo   /   FACTORY     " + group,
        font=label,
        fill=accent,
        anchor="rm",
    )
    d.text((page.width - pad, 81), "训练集  ·  规则参考轨迹  ·  仿真时刻", font=info, fill="#aac3d5", anchor="rm")
    registry = tasks()
    selected = [c for c in cases(group) if c.split == "train"]
    for i, at in enumerate(AT[group]):
        code = f"{group}{i+1:02d}"
        case = next(
            c
            for c in selected
            if c.task == code
            and (c.asset == CARGO[i] if group == "A" else c.seed == (11, 47, 61)[i % 3])
        )
        frame, cargo = capture(case, at)
        x, y = pad + (i % 2) * (width + gap), 124 + (i // 2) * row
        page.paste(frame.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        d.rectangle((x, y + height, x + width - 1, y + height + 60), fill="#102638")
        d.text((x + 16, y + height + 29), code, font=label, fill=accent, anchor="lm")
        d.text(
            (x + 92, y + height + 28), registry[code]["title"], font=title, fill="#eef4fa", anchor="lm"
        )
        data = (cargo + "   /   " if cargo else f"#{case.seed:04d}   /   ") + f"{at:.2f} s"
        d.text((x + width - 16, y + height + 29), data, font=info, fill="#bbcedc", anchor="rm")
        print(case.key, at, flush=True)
    page.save(out / (filename + ".jpg"), quality=93, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default="ALM")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--font", default=os.environ.get("RUA_FONT", "C:/Windows/Fonts/msyhbd.ttc"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for group in args.groups:
        sheet(group, args.out, args.font)
