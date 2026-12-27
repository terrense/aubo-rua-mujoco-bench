"""Render the +6 mm matched triplet. No images or measured poses are interpolated."""
from functools import lru_cache
import os

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .press import Cell, GOAL

BG = "#081725"
MINT = "#4ce6bc"
WHITE = "#eff8ff"
SOFT = "#a3bbd0"
GOLD = "#ffba63"
RED = "#ff7276"
LABELS = {"guarded": "重新定位", "retry": "原位重试", "blind": "继续下压"}
PALETTE = {"guarded": MINT, "retry": GOLD, "blind": RED}


@lru_cache(maxsize=32)
def font(size):
    return ImageFont.truetype(os.getenv("RUA_FONT", "C:/Windows/Fonts/msyhbd.ttc"), size)


def poster(root):
    canvas = Image.new("RGB", (1616, 850), BG)
    d = ImageDraw.Draw(canvas)

    def text(x, y, t, n=22, color=WHITE, anchor="lm"):
        d.text((x, y), t, fill=color, font=font(n), anchor=anchor)

    text(28, 43, "ASSEMBLY    /    01", 25, MINT)
    text(342, 43, "双臂交接与插接恢复", 31)
    text(1584, 43, "插座偏移  +6 mm      /      MuJoCo    500 Hz", 23, SOFT, "rm")
    data = {}
    for mode in PALETTE:
        with np.load(root / (mode + "_+06.npz")) as z:
            data[mode] = z["report"]
    c = Cell(6)
    # The images are taken from a full integration of the successful control channel.
    with np.load(root / "guarded_+06.npz") as z:
        ctrl = z["ctrl"]
    with mj.Renderer(c.m, height=576, width=960) as render:
        panels = [
            (6.96, (0.0, 0.0, 0.935), 77, -15, 0.37, "01   双臂空中共持"),
            (11.454, (GOAL, 0.006, 0.777), 75, -14, 0.275, "02   销轴碰到孔边"),
            (15.334, (GOAL, 0.006, 0.772), 64, -32, 0.295, "03   对准后落座"),
        ]
        k = 0
        for i, (time, xyz, az, el, dist, label) in enumerate(panels):
            while k < round(time * 500):
                c.step(ctrl[k])
                k += 1
            np.testing.assert_allclose(c.history[-1], data["guarded"][k - 1], rtol=1e-6, atol=1e-7)
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = xyz
            cam.azimuth = az
            cam.elevation = el
            cam.distance = dist
            render.update_scene(c.d, camera=cam)
            img = Image.fromarray(render.render()).resize((512, 307), Image.Resampling.LANCZOS)
            x = 24 + 528 * i
            canvas.paste(img, (x, 89))
            text(x, 424, label, 23, WHITE)
            text(x + 512, 424, f"{time:.3f} s", 20, MINT, "rm")
    x0, x1 = 208, 1568

    def xp(t):
        return x0 + (x1 - x0) * (t - 10.5) / 5.15

    for i, (title, unit, lo, hi) in enumerate([("插入深度", "mm", -28, 30), ("法向载荷", "N", 0, 13)]):
        y0 = 512 + 147 * i

        def yp(v):
            return y0 + 110 * (hi - v) / (hi - lo)

        text(28, y0 + 25, title, 23)
        text(28, y0 + 62, unit, 20, SOFT)
        for v in (0, 28) if i == 0 else (0, 10):
            y = yp(v)
            d.line((x0, y, x1, y), "#344d61", width=2)
            text(x0 - 20, y, str(v), 18, SOFT, "rm")
        for v in range(11, 16):
            x = xp(v)
            d.line((x, y0, x, y0 + 110), "#233c52", width=1)
            if i == 1:
                text(x, 806, str(v) + " s", 18, SOFT, "mm")
        for mode in ("guarded", "retry", "blind"):
            series = data[mode]
            tail = series[series[:, 0] >= 10.5]
            signal = tail[:, 9] * 1000 if not i else tail[:, 13] + tail[:, 14]
            line = [(xp(t), yp(v)) for t, v in zip(tail[:, 0], signal)]
            d.line(line, PALETTE[mode], width=3)
            x, y = line[-1]
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=PALETTE[mode])
    for j, mode in enumerate(("guarded", "retry", "blind")):
        x = 852 + 252 * j
        d.line((x, 478, x + 36, 478), fill=PALETTE[mode], width=5)
        text(x + 51, 478, LABELS[mode], 21, PALETTE[mode])
    canvas.save(root / "press.jpg", quality=94, subsampling=0)
