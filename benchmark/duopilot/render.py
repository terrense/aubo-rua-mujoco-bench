"""Film paired AUBO demonstrations from the pilot's 500 Hz MuJoCo state records.

Each video projects a recorded world into a static and a tracking camera. The
renderer never controls the demonstration. Labels come from the same physics
step as the displayed pose. Set AUBO_FONT and AUBO_FONT_BOLD for non-Windows
Chinese font paths. Existing pilot data are opened read-only.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
HZ = 500
SIZE = (1920, 1080)
STEP = 2 * HZ // FPS
BG = "#081521"
CARD = "#122838"
WHITE = "#f2f7fc"
MUTED = "#a6bfd3"
STEEL = "#324b61"
BLUE = "#69bcff"
AMBER = "#ffba64"
OK = "#6aefd2"
ERROR = "#ff8b8b"
ROUTES = {"direct": ("空中手递手", "HANDOFF"), "relay": ("桌面中转", "TABLE RELAY")}
SUPPORT = ("悬空", "小车料筐", "中转台 A", "目标台 B", "其他接触")


@lru_cache(None)
def font(size, bold):
    path = os.getenv("AUBO_FONT_BOLD" if bold else "AUBO_FONT")
    default = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(path or "C:/Windows/Fonts/" + default, size)


def text(g, x, y, s, size=26, color=WHITE, *, bold=False, align="lm", limit=None):
    f = font(size, bold)
    while limit and f.getlength(s) > limit and size > 14:
        size -= 1
        f = font(size, bold)
    g.text((x, y), s, fill=color, font=f, anchor=align)


def card(g, x, y, w, h, fill=CARD, r=8):
    g.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=r, fill=fill)


def camera(x, y, z, distance, azimuth, elevation):
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.lookat[:] = (x, y, z)
    c.distance = distance
    c.azimuth = azimuth
    c.elevation = elevation
    return c


def spans(mask):
    """Return exact inclusive/exclusive runs, preserving sub-frame contacts."""
    return np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0)).reshape(-1, 2)


class Episode:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.info = json.loads(str(data["meta"].item()))
            self.q = data["qpos"]
            self.signals = data["signals"]
        self.n = len(self.q)
        if self.q.shape != (self.n, 23) or self.signals.shape != (self.n, 10) or not self.n:
            raise ValueError(f"Invalid recording {path}")
        if not np.isfinite(self.q).all():
            raise ValueError(f"Nonfinite states in {path}")
        self.short = str(self.info["short"]).zfill(3)
        self.route = self.info["route"]
        self.label = self.info["label"]
        self.title, self.english = ROUTES[self.route]
        self.grade = self.info["grade"]
        from benchmark.duopilot.judge import grade

        if abs(float(self.info["dt"]) - 1 / HZ) > 1e-12:
            raise ValueError("Unsupported time step")
        if self.grade != grade(self.route, self.signals):
            raise ValueError(f"Inconsistent verdict {path}")
        self.duration = self.n / HZ
        self.tag = f"{self.short}_{self.route}"
        self.stages = self.info["stages"]
        self.samples = list(range(0, self.n - 1, STEP)) + [self.n - 1]
        self.spans = tuple(spans(self.signals[:, i] > 0) for i in (0, 1))
        self.initial = math.degrees(
            math.atan2(
                2 * (self.q[0, -4] * self.q[0, -1] + self.q[0, -3] * self.q[0, -2]),
                1 - 2 * (self.q[0, -2] ** 2 + self.q[0, -1] ** 2),
            )
        )

    def key_sample(self):
        """Nearest recorded video frame to the middle of the longest qualifying hold."""
        if not self.grade["passed"]:
            return None
        s = self.signals
        if self.route == "direct":
            mask = (s[:, 0] > 0) & (s[:, 1] > 0) & (s[:, 4] == 0) & (s[:, 5] > 0)
        else:
            mask = (s[:, :4] == 0).all(axis=1) & (s[:, 4] == 2) & (s[:, 6] > 0)
        start, end = max(spans(mask), key=lambda row: row[1] - row[0])
        candidates = [i for i, x in enumerate(self.samples) if start <= x < end]
        return min(candidates, key=lambda i: abs(self.samples[i] - (start + end - 1) / 2), default=None)

    def metrics(self):
        key, label = ("cohold_s", "空中共持") if self.route == "direct" else ("stage_s", "A 台中转")

        def ms(key):
            val = self.grade.get(key)
            return f"{1000 * val:.0f} ms" if val is not None else "未记录"

        return f"{label}  {ms(key)}", f"B 台稳定  {ms('placed_s')}"

    def step(self, index):
        for j, entry in enumerate(self.stages):
            if entry["start"] <= index < entry["end"]:
                return j + 1, entry["name"]
        return len(self.stages), "终态检查"

    def outcome(self):
        return ("通过", OK) if self.grade["passed"] else ("未通过", ERROR)

    def holder(self, index, arm):
        s = self.signals[index]
        if s[arm]:
            return "双指夹持"
        return "触碰" if s[arm + 2] else "未接触"

    def panel(self, im, index):
        g = ImageDraw.Draw(im)
        done = index == self.n - 1
        j, step = self.step(index)
        status, color = self.outcome()
        support = SUPPORT[int(self.signals[index, 4])]
        # Header and route
        card(g, 44, 27, 7, 75, OK, 0)
        text(g, 76, 49, f"{self.label}   /   {self.title}", 43, bold=True, limit=960)
        text(
            g,
            77,
            96,
            f"RoboTwin-OD   {self.short}      ·      {self.english}      ·      MuJoCo   500 Hz",
            22,
            MUTED,
        )
        text(g, 1876, 50, "AUBO    i10H   +   i5H", 32, WHITE, align="rm", bold=True)
        text(g, 1876, 96, f"初始偏航  {self.initial:+.1f}°    /    物理轨迹回放    /    2×", 23, OK, align="rm")
        # Camera IDs
        for x, c, s in [(64, BLUE, "i10H    递出"), (1038, AMBER, "i5H    接收")]:
            card(g, x, 151, 186, 48, BG)
            text(g, x + 93, 174, s, 25, c, align="mm", bold=True)
        card(g, 1288, 151, 152, 45, BG)
        text(g, 1364, 173, "物体跟拍", 23, WHITE, align="mm", bold=True)
        # Sensor panel
        card(g, 1268, 536, 608, 316)
        text(g, 1296, 576, "动作 " + f"{j:02d} / {len(self.stages):02d}" if not done else "终态判分", 23, MUTED)
        text(g, 1849, 576, f"{(index + 1)/HZ:.2f} / {self.duration:.2f} s", 24, WHITE, align="rm")
        text(
            g,
            1296,
            630,
            step if not done else status,
            33,
            WHITE if not done else color,
            bold=True,
            limit=555,
        )
        for arm, x, c, name in [(0, 1296, BLUE, "i10H"), (1, 1580, AMBER, "i5H")]:
            card(g, x, 674, 267, 64, BG)
            text(g, x + 16, 706, name, 24, c, bold=True)
            hold = self.holder(index, arm)
            text(g, x + 250, 706, hold, 24, WHITE if hold != "未接触" else MUTED, bold=True, align="rm")
        text(g, 1296, 773, "支撑面", 23, MUTED)
        text(g, 1848, 773, support, 24, OK if support == "悬空" else WHITE, align="rm", bold=True)
        text(g, 1296, 819, "物体中心   X / Y / Z", 23, MUTED)
        coords = "  /  ".join(str(round(x * 1000)) for x in self.q[index, -7:-4])
        text(g, 1848, 819, coords + "  mm", 23, WHITE, align="rm")
        # Two independent measured timelines from 500 Hz samples.
        text(g, 44, 905, "双指夹持时段", 26, WHITE, bold=True)
        if done:
            text(g, 325, 905, "     /     ".join(self.metrics()), 25, color, bold=True)
        else:
            measured = self.info.get("measured", [])
            if len(measured) == 2:
                text(g, 304, 905, "局部抓位 X / 夹宽", 23, MUTED)
                for i, x, col in ((0, 528, BLUE), (1, 844, AMBER)):
                    a = measured[i]
                    grasp = 1000 * a["grip"]["x"]
                    width = 1000 * a["grip"]["width"]
                    text(
                        g,
                        x,
                        905,
                        f"{a['arm']}   {grasp:+.1f} / {width:.1f} mm",
                        23,
                        col,
                        bold=True,
                        limit=300,
                    )
            if "exchange_mm" in self.info:
                pos = "  /  ".join(str(round(v)) for v in self.info["exchange_mm"])
                text(g, 1190, 905, f"交接目标     {pos}  mm", 23, MUTED, limit=520)
        text(g, 1876, 905, "时间轴   →", 23, MUTED, align="rm")
        a, b = 180, 1876
        xpos = lambda k: a + round((b - a) * k / self.n)
        for arm, c, name in [(0, BLUE, "i10H"), (1, AMBER, "i5H")]:
            y = 966 + arm * 53
            text(g, 44, y, name, 26, c, bold=True)
            card(g, a, y - 8, b - a, 16, STEEL, 4)
            for start, end in self.spans[arm]:
                if start > index:
                    break
                x = xpos(start)
                card(g, x, y - 10, max(2, xpos(min(end, index + 1)) - x), 20, c, 4)
        pos = xpos(index + 1)
        g.line([(pos, 941), (pos, 1043)], fill=WHITE, width=4)
        g.polygon([(pos - 7, 939), (pos + 7, 939), (pos, 949)], fill=WHITE)
        return im


class Movie:
    def __init__(self, path):
        self.path = path
        self.tmp = path.with_suffix(".partial.mp4")
        self.n = 0

    def __enter__(self):
        self.writer = ffmpeg.write_frames(
            str(self.tmp),
            SIZE,
            fps=FPS,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=None,
            output_params=[
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-movflags",
                "+faststart",
            ],
            ffmpeg_log_level="error",
        )
        self.writer.send(None)
        return self

    def append(self, frame, reps=1):
        buf = frame.tobytes()
        for _ in range(reps):
            self.writer.send(buf)
            self.n += 1

    def __exit__(self, exc, *rest):
        self.writer.close()
        if exc is not None:
            return
        n, _ = ffmpeg.count_frames_and_secs(str(self.tmp))
        if n != self.n:
            raise RuntimeError(f"Expected {self.n} frames, got {n}")
        self.tmp.replace(self.path)
        print(self.path.name, self.n, "frames", f"{self.n/FPS:.2f} s", flush=True)


class Cameras:
    def __init__(self, m):
        self.m = m
        # Reduce the bright distant horizon without changing any physical state.
        self.m.vis.rgba.fog[:3] = (0.08, 0.13, 0.18)
        self.d = mj.MjData(m)
        self.wide = camera(-0.112, 0.0, 0.934, 2.03, 88, -29)
        self.detail = camera(
            0.0, 0.0, 0.0, max(0.297, 1.17 * m.geom("render_item").rbound[0] * 2 + 0.112), 102, -27
        )

    def __enter__(self):
        self.stack = ExitStack()
        self.wr = self.stack.enter_context(mj.Renderer(self.m, height=720, width=1200))
        self.dr = self.stack.enter_context(mj.Renderer(self.m, height=384, width=608))
        return self

    def __exit__(self, *args):
        self.stack.close()

    def draw(self, q):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        self.detail.lookat[:] = self.d.qpos[-7:-4] + [0.0, 0.0, 0.021]
        frame = Image.new("RGB", SIZE, BG)
        for renderer, cam, xy in ((self.wr, self.wide, (44, 132)), (self.dr, self.detail, (1268, 132))):
            renderer.update_scene(self.d, camera=cam)
            frame.paste(Image.fromarray(renderer.render()), xy)
        return frame


def single(path):
    from benchmark.duopilot.station import model_for

    e = Episode(path)
    model = model_for(e.short)
    with Cameras(model) as c, Movie(path.parent.parent / (e.tag + ".mp4")) as movie:
        for i in e.samples:
            frame = e.panel(c.draw(e.q[i]), i)
            movie.append(frame, 36 if i == e.n - 1 else 1)


def overview_panel(frame, shots, episodes, indices, page, count, highlight=False):
    g = ImageDraw.Draw(frame)
    card(g, 44, 26, 7, 76, OK, 0)
    text(g, 76, 50, "双臂递送    /    " + episodes[0].label, 42, WHITE, bold=True, limit=1060)
    text(
        g,
        76,
        97,
        f"AUBO    i10H  +  i5H      ·      MuJoCo      ·      RoboTwin-OD   {episodes[0].short}",
        23,
        MUTED,
    )
    text(g, 1876, 48, f"{page:02d}   /   {count:02d}", 32, OK, bold=True, align="rm")
    text(
        g,
        1876,
        96,
        "关键帧对照    ·    分别取自两次仿真" if highlight else "同物体双路线    ·    4× 回放",
        23,
        OK if highlight else WHITE,
        align="rm",
    )
    for j, (shot, e, i) in enumerate(zip(shots, episodes, indices)):
        x = 44 + 928 * j
        frame.paste(
            shot.crop((44, 132, 1244, 852)).resize((904, 542), Image.Resampling.BILINEAR), (x, 132)
        )
        card(g, x, 690, 904, 344, CARD)
        thumb = shot.crop((1268, 132, 1876, 516)).resize((494, 312), Image.Resampling.BILINEAR)
        frame.paste(thumb, (x + 16, 706))
        text(g, x + 536, 744, e.title, 34, WHITE, bold=True)
        text(g, x + 878, 745, f"{(i+1)/HZ:.2f} s", 24, MUTED, align="rm")
        finished = i == e.n - 1
        if highlight:
            major = "双臂空中共持" if j == 0 else "两臂均松开，物体在 A 台"
            text(g, x + 536, 818, major, 26, OK, bold=True, limit=340)
            text(g, x + 536, 880, e.metrics()[0], 24, WHITE)
            text(g, x + 536, 938, "本次回合   " + e.outcome()[0], 25, WHITE, bold=True)
        elif finished:
            word, col = e.outcome()
            text(g, x + 536, 819, word, 29, col, bold=True)
            for k, value in enumerate(e.metrics()):
                text(g, x + 536, 887 + 57 * k, value, 25, WHITE)
        else:
            text(g, x + 536, 811, e.step(i)[1], 26, OK, bold=True, limit=340)
            for k, (name, col, value) in enumerate(
                [
                    ("i10H", BLUE, e.holder(i, 0)),
                    ("i5H", AMBER, e.holder(i, 1)),
                    ("支撑面", MUTED, SUPPORT[int(e.signals[i, 4])]),
                ]
            ):
                text(g, x + 536, 867 + 48 * k, name, 24, col, bold=True)
                text(g, x + 878, 867 + 48 * k, value, 25, WHITE, align="rm")
        card(g, x, 1050, 904, 7, STEEL, 3)
        card(g, x, 1050, max(1, round(904 * (i + 1) / e.n)), 7, OK, 3)
    return frame


def overview(folder, shorts):
    with Movie(folder / "overview.mp4") as out:
        for page, short in enumerate(shorts, 1):
            pair = [Episode(folder / "data" / (short + "_" + r + ".npz")) for r in ROUTES]
            sources = [ffmpeg.read_frames(str(folder / (e.tag + ".mp4")), pix_fmt="rgb24") for e in pair]
            try:
                freeze = [None, None]
                keys = [e.key_sample() for e in pair]
                for src, e in zip(sources, pair):
                    props = next(src)
                    if props["size"] != SIZE or props["fps"] != FPS:
                        raise ValueError(f"Invalid film for {e.tag}")
                shots = [None, None]
                indices = [0, 0]
                longest = max(len(e.samples) for e in pair)
                for j in range(longest):
                    for k, (stream, e) in enumerate(zip(sources, pair)):
                        if j < len(e.samples):
                            raw = next(stream)
                            if j == keys[k]:
                                freeze[k] = Image.frombytes("RGB", SIZE, raw)
                            if j % 2 == 0 or j == len(e.samples) - 1:
                                shots[k] = Image.frombytes("RGB", SIZE, raw)
                                indices[k] = e.samples[j]
                    if j % 2 == 0 or j == longest - 1:
                        im = overview_panel(
                            Image.new("RGB", SIZE, BG), shots, pair, indices, page, len(shorts)
                        )
                        out.append(im, 28 if j == longest - 1 else 1)
                if all(im is not None for im in freeze):
                    idx = [e.samples[i] for i, e in zip(keys, pair)]
                    im = overview_panel(
                        Image.new("RGB", SIZE, BG), freeze, pair, idx, page, len(shorts), True
                    )
                    out.append(im, 42)
                print("paired", short, "frames", keys, flush=True)
            finally:
                for source in sources:
                    source.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--short", nargs="+", help="Three-digit ids, in desired playback order")
    p.add_argument("--overview-only", action="store_true")
    p.add_argument("--singles-only", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    files = sorted((args.folder / "data").glob("[0-9][0-9][0-9]_*.npz"))
    shorts = args.short or sorted({f.name[:3] for f in files})
    paths = [f for short in shorts for f in files if f.name[:3] == short]
    if not paths:
        raise ValueError("No recordings")
    if not args.overview_only:
        if args.jobs <= 1:
            for f in paths:
                single(f)
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(args.jobs) as pool:
                list(pool.map(single, paths))
    if not args.singles_only:
        overview(args.folder, shorts)


if __name__ == "__main__":
    main()
