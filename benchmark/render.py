"""Render a case from simulated poses and receipts. This does not make policy calls."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw
import imageio_ffmpeg
from .scenes import build_model, ITEMS
from model_replay import cosmetics, put, multiline, feedback, detail, pic, VERBS

W, H = 1440, 856
INK = "#0a1723"
LIGHT = "#edf4fa"
MUTED = "#abbdcf"
AQUA = "#69e4d1"
GOLD = "#ffcc81"
RED = "#fc9a8b"


def frames(case, motion, fps):
    ep = case["episode"]
    item = ITEMS[ep["item"]]
    if ep["route"] != "conveyor":
        raise ValueError("the inspection movie targets the conveyor workcell")
    model = build_model(ep["scene"], ep["item"])
    model.vis.rgba.fog[:3] = (0.08, 0.13, 0.18)
    data = mj.MjData(model)
    rows = case["steps"]
    total = rows[-1]["t1"]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    score = case["score"]
    label = {"reference": "RUA  /  规则基线", "rua_replay": "RUA  /  DeepSeek 归档复放"}.get(
        case["policy"], case["policy"]
    )
    with np.load(motion) as f:
        qt, q, vel, flags = [f[k] for k in ("time", "qpos", "qvel", "flags")]
    with mj.Renderer(model, 640, 968) as renderer:
        for frame in range(int((total + 2) * fps)):
            t = min(total, frame / fps)
            i = int(np.searchsorted([s["t1"] for s in rows], t, side="right"))
            j = max(0, int(np.searchsorted(qt, t + 0.01, side="right")) - 1)
            current = rows[min(i, len(rows) - 1)]
            prev = rows[i - 1] if i else None
            witness = prev["truth"] if prev else case["initial"]
            n = sum(v <= t for v in score["times"].values())
            name = current["capability"]
            owner, skill = name.split(".")
            arm = {"station": "系统", "i10h": "i10H", "i5h": "i5H", "agv": "小车"}[owner]
            skill = current["result"].get("skill", skill)
            data.qpos[:] = q[j]
            data.qvel[:] = vel[j]
            mj.mj_forward(model, data)
            f = flags[j]
            cosmetics(model, data, f[3])
            image = Image.new("RGB", (W, H), INK)
            dr = ImageDraw.Draw(image)
            put(dr, 26, 41, "过窗递送", 34, LIGHT, True)
            put(dr, 201, 44, item["label"] + "   /   复合故障", 23, MUTED)
            put(dr, 1413, 43, label, 22, AQUA, True, "rm")
            image.paste(pic(renderer, data, "wide"), (24, 83))
            near, caption = detail(cam, skill, arm, data, True, item["extents"][0])
            image.paste(
                pic(renderer, data, near).resize((402, 266), Image.Resampling.LANCZOS), (1014, 83)
            )
            dr.rounded_rectangle((1026, 94, 1242, 130), radius=6, fill=INK)
            put(dr, 1037, 112, caption, 16, LIGHT, True)
            dr.rounded_rectangle((1014, 366, 1416, 723), radius=10, fill="#142c40")
            put(dr, 1036, 398, "当前决策" if i < len(rows) else "终局裁判", 19, MUTED, True)
            put(dr, 1393, 399, f"{min(i+1,len(rows)):02d} / {len(rows):02d}", 19, AQUA, True, "rm")
            if i < len(rows):
                title = arm + "   " + VERBS.get(skill, skill)
            else:
                title = "核验通过，交付完成" if score["success"] else "未通过交付核验"
            put(dr, 1036, 443, title, 23, LIGHT, True)
            put(dr, 1036, 501, "公开回执  /  上一步", 18, AQUA, True)
            multiline(dr, 1036, 539, feedback(prev), 19, 352, LIGHT)
            dr.line((1036, 589, 1393, 589), fill="#3d576c")
            put(dr, 1036, 620, "裁判真值  /  不传给策略", 18, GOLD, True)
            put(
                dr,
                1036,
                659,
                f"停车余量 {1000*witness['park_margin_m']:+.0f} mm     料盒 x {1000*witness['tray_x_m']:.2f} mm",
                17,
                LIGHT,
            )
            put(dr, 1036, 694, "已触发按钮    左 %d 次    右 %d 次" % tuple(witness["presses"]), 18, LIGHT)
            bottom = ["悬空", "小车料筐", "输送盒", "桌面 B", "地面"][f[2]]
            who = "i10H" if f[0] else "i5H" if f[1] else "无"
            put(dr, 25, 769, f"支撑面    {bottom}", 20, LIGHT)
            put(dr, 286, 769, f"双指接触    {who}", 20, LIGHT)
            put(dr, 564, 769, f"带速    {abs(vel[j,17]):.3f} m/s", 20, LIGHT)
            put(dr, 867, 769, f"里程碑    {n}/9", 21, AQUA, True)
            put(dr, 1416, 769, f"{t:05.2f}  /  {total:05.2f} s", 22, LIGHT, True, "rm")
            dr.rounded_rectangle((25, 813, 1415, 823), 5, fill="#31465a")
            dr.rounded_rectangle((25, 813, 25 + max(10, int(t / total * 1390)), 823), 5, fill=AQUA)
            yield image


def render(folder, name, fps):
    case = json.loads((folder / "cases" / (name + ".json")).read_text(encoding="utf8"))
    target = folder / (name + ".mp4")
    if target.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(".part.mp4")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, x in enumerate(frames(case, folder / "motion" / (name + ".npz"), fps)):
            if i == round(fps * 19.96):
                x.save(folder / (name + ".jpg"), quality=91)
            proc.stdin.write(x.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    tmp.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--name", default="reference")
    p.add_argument("--fps", type=int, default=12)
    a = p.parse_args()
    render(a.folder, a.name, a.fps)
