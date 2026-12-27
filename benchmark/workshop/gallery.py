"""Build the GitHub artwork from the released simulation, with no network requests."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from .film import Replay, free, put, INK, NAVY, MUTED, MINT, BLUE, GOLD
from .. import ROOT

DATA = ROOT / "benchmark_release" / "v1_1" / "workshop"


def banner(r, out):
    r.seek(17.7)
    photo = r.snap(free((-0.02, -0.01, 0.82), 84, -22, 2.26)).resize(
        (1100, 660), Image.Resampling.LANCZOS
    )
    base = Image.new("RGB", (1740, 660), NAVY)
    canvas = Image.new("RGB", base.size)
    canvas.paste(photo, (640, 0))
    y, x = np.ogrid[:660, :1740]
    alpha = np.clip((x - 640) / 222.0, 0.0, 1.0) * np.clip((695 - y) / 216.0, 0.16, 1.0)
    a = Image.composite(canvas, base, Image.fromarray(np.uint8(255 * alpha)))
    d = ImageDraw.Draw(a)
    for row in range(12):
        for col in range(6):
            x, y = 610 + col * 23, 126 + row * 23
            d.ellipse((x, y, x + 2, y + 2), fill="#24425b")
    for k, c in enumerate((MINT, BLUE, GOLD)):
        x = 76 + 24 * k
        d.polygon([(x, 88), (x + 14, 58), (x + 30, 58), (x + 16, 88)], c)
    put(d, 176, 73, "MUJOCO    /    1.1", 23, MUTED, True)
    put(d, 67, 209, "AUBO", 111, INK, True)
    put(d, 67, 323, "Bench", 111, MINT, True)
    put(d, 76, 447, "双臂协作与故障恢复评测", 41, INK, True)
    put(d, 78, 512, "BIMANUAL   •   TRANSFER   •   RECOVERY", 21, MUTED, True)
    d.line((78, 572, 1660, 572), fill="#456073", width=2)
    put(d, 78, 610, "01    /    WORKSHOP", 22, MINT, True)
    put(d, 396, 610, "调度入场     →     装载过窗     →     交付验收     →     空盘归位", 21, INK)
    put(d, 1660, 610, "i10H    +    i5H", 22, INK, True, "rm")
    a.save(out / "cover.jpg", quality=95, subsampling=0)


def loop(r, out):
    cuts = [
        ("01    小车调度", "AGV", np.linspace(0.2, 12.74, 16)),
        ("02    装载过窗", "LOAD", np.linspace(13, 20.7, 12)),
        ("03    按键复核", "FORWARD", np.linspace(22.2, 24, 6)),
        ("04    信号缺失，主动复查", "QUERY", np.linspace(24.2, 30.1, 12)),
        ("05    右臂接取", "DELIVER", np.linspace(31, 37.5, 10)),
        ("06    空盘回送", "REVERSE", np.linspace(40.7, 50.7, 16)),
    ]
    frames = []
    for index, (label, en, times) in enumerate(cuts):
        for t in times:
            r.seek(t)
            if index == 0:
                cam = r.wide(t)
            elif index == 2:
                cam = free((-0.3, -0.17, 0.8), 85, -32, 0.79)
            elif index == 4:
                cam = free((0.54, 0.04, 0.89), 108, -28, 1.32)
            else:
                cam = free((-0.04, 0, 0.76), 84, -28, 2.21)
            a = Image.new("RGB", (800, 528), NAVY)
            a.paste(r.snap(cam).resize((800, 480), Image.Resampling.LANCZOS))
            d = ImageDraw.Draw(a)
            put(d, 18, 503, label, 20, INK, True)
            put(d, 505, 503, en, 18, MINT, True, "rm")
            put(d, 780, 503, f"加速回放   /   {t:05.2f} s", 18, MUTED, True, "rm")
            d.rectangle((0, 525, round(799 * t / r.total), 527), fill=MINT)
            frames.append(
                a.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            )
    frames[0].save(out / "cycle.gif", save_all=True, append_images=frames[1:], duration=135, loop=0)


def mobile_card(out):
    import json

    root = DATA.parent / "mobile"
    settings = json.loads((root / "sensors.json").read_bytes())
    heat = np.array([[252, 191, 90], [29, 215, 184], [29, 107, 160], [13, 40, 76]], float)
    a = Image.new("RGB", (1552, 474), NAVY)
    d = ImageDraw.Draw(a)
    put(d, 32, 46, "02    /    MOBILE", 25, MINT, True)
    put(d, 310, 46, "车载视角与泊车实测", 27, INK, True)
    put(d, 1518, 46, "A*    +    50 Hz    /    麦克风 · 复合故障", 21, MUTED, True, "rm")
    with np.load(root / "frame_02.npz") as f:
        raw, depth, t = f["rgb"], f["depth_m"], f["time_s"]
        d01 = np.nan_to_num(depth, nan=5.0, posinf=5.0)
        pixels = np.stack([np.interp(d01, [0.0, 1.0, 2.5, 5.0], v) for v in heat.T], axis=-1)
        pixels[depth <= 0] = 0
    for i, img in enumerate([raw, pixels.astype(np.uint8)]):
        a.paste(Image.fromarray(img).resize((480, 270)), (32 + i * 504, 92))
    board = Image.open(root / "map.pgm").convert("L")
    board = ImageOps.colorize(board, "#99b8cf", "#1b3850").resize(
        (480, round(board.height * 480 / board.width)), Image.Resampling.NEAREST
    )
    y0 = (board.height - 270) // 2
    a.paste(board.crop((0, y0, 480, y0 + 270)), (1040, 92))
    with np.load(root / "odometry_imu.npz") as odom:
        path = odom["odom"][:, :2] + np.array(settings["door_pose"][:2])
        i = np.argmin(abs(odom["time_s"] - t))
    coords = (path - np.array(settings["origin_m"])) / settings["cell_m"] * 480 / 152
    line = [(x + 1040, 92 + board.height - y0 - y) for x, y in coords]
    d.line(line, fill=MINT, width=5)
    for j, color in [(0, INK), (i, GOLD), (-1, MINT)]:
        x, y = line[j]
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline=NAVY, width=3)
    for x, head, sub in [
        (32, "RGB  /  车载相机", f"{float(t):.2f} 秒   ·   仿真 D435i"),
        (536, "DEPTH  /  同步深度", "0.2–3.0 m，深蓝为无效深度"),
        (1040, "ODOM  /  实际轨迹", "白色起点，橙色当前，绿色停靠"),
    ]:
        put(d, x, 397, head, 23, INK, True)
        put(d, x, 435, sub, 20, MUTED)
    a.save(out / "mobile.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    r = Replay(DATA / "compound")
    try:
        banner(r, a.out)
        mobile_card(a.out)
        loop(r, a.out)
    finally:
        r.close()


if __name__ == "__main__":
    main()
