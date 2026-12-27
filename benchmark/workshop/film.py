"""Re-render MuJoCo poses. Audio is mixed in simulation time, never through system playback."""
from pathlib import Path
import argparse, json, math, os, subprocess, wave
from functools import lru_cache
import numpy as np
import mujoco as mj
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from .geometry import model, KEYS
from .. import ROOT

NAVY = "#081725"
PANEL = "#11293c"
INK = "#ecf4f8"
MUTED = "#95afc3"
MINT = "#47e3bc"
BLUE = "#6eb9ff"
GOLD = "#ffbc59"
RED = "#ff7c70"
WORDS = {
    "agv.dispatch": "调度小车从西门入场",
    "agv.repark": "按实测余量修正泊车",
    "station.check_dock": "核验整车入框和静止状态",
    "station.check_load": "确认麦克风在盘内放稳",
    "i10h.press": "按左侧正送启动键",
    "i5h.press": "按右侧正送停止键",
    "i10h.load": "从车筐提起，装入输送盘",
    "station.panel": "复核指令、带速和位置",
    "station.watch": "等待全局相机通知",
    "station.query_camera": "主动查询接取位置",
    "i5h.deliver": "送至桌面 B 并松开",
    "station.verify_delivery": "核验桌面交付",
    "i10h.prepare_return": "左臂到回程停止键待命",
    "i5h.start_return": "右臂启动空盘回程",
    "station.watch_return": "等待左侧接近开关",
    "i10h.stop_return": "左臂按停回程",
    "station.verify_cycle": "复核空盘归位与驱动关闭",
}
for side, arm in (("i10h", "左臂"), ("i5h", "右臂")):
    for verb, t in (("observe", "定位目标"), ("pick", "执行抓取"), ("verify_grasp", "核验夹持")):
        WORDS[side + "." + verb] = arm + t
ALERT = {"jam": "传送带卡滞", "parking": "车辆越界", "signal": "到位通知缺失", "return_miss": "回程启动按空"}


@lru_cache(maxsize=48)
def font(n, b):
    return ImageFont.truetype(
        os.getenv("RUA_FONT", "C:/Windows/Fonts/" + ("msyhbd.ttc" if b else "msyh.ttc")), n
    )


def put(d, x, y, t, n=20, col=INK, b=False, anchor="lm"):
    d.text((x, y), t, font=font(n, b), fill=col, anchor=anchor)


def free(target, azimuth, elevation, distance):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    return cam


class Replay:
    def __init__(self, folder, w=1080, h=648):
        self.root = folder
        self.report = json.loads((folder / "case.json").read_bytes())
        self.m = m = model(self.report["item"])
        self.d = mj.MjData(m)
        self.m.vis.rgba.fog[:3] = (0.12, 0.18, 0.24)
        self.m.vis.map.fogstart = 2.0
        self.m.vis.map.fogend = 5.0
        self.r = mj.Renderer(m, h, w)
        with np.load(folder / "motion.npz") as z:
            self.qt, self.q, self.dq, self.flags = [z[k] for k in ("time", "qpos", "qvel", "flags")]
        self.rows = self.report["steps"] or [dict(capability="finish", t1=self.report["sim_s"])]
        self.total = self.report["sim_s"]

    def seek(self, t):
        j = max(0, int(np.searchsorted(self.qt, t + 0.01, side="right")) - 1)
        i = min(len(self.rows) - 1, int(np.searchsorted([s["t1"] for s in self.rows], t, side="right")))
        self.i = i
        self.row = self.rows[i]
        m, d = self.m, self.d
        d.qpos[:] = self.q[j]
        d.qvel[:] = self.dq[j]
        mj.mj_forward(m, d)
        self.f = f = self.flags[j]
        self.alert = next(
            (a["code"] for a in self.report["alerts"] if a["t0"] <= t < (a["t1"] or self.total + 4)),
            None,
        )
        for k in range(2):
            m.geom("lamp" + str(k)).rgba[:] = [0.02, 1, 0.18, 1] if f[3] else [1, 0.78, 0.01, 1]
            m.geom("alert" + str(k)).rgba[:] = [1, 0.01, 0.005, 1] if f[8] else [0.24, 0.04, 0.035, 1]
        for k in range(22):
            d.geom("rib" + str(k)).xpos[0] = -0.475 + k * 0.05 + (d.qpos[19] % 0.05)
        a = d.qpos[16] / 0.076
        c, s = math.cos(a), math.sin(a)
        for x in (-1, 1):
            for y in (-1, 1):
                d.geom(f"spoke{x}_{y}").xmat[:] = [c, 0, s, 0, 1, 0, -s, 0, c]

    def snap(self, cam):
        self.r.update_scene(self.d, camera=cam)
        return Image.fromarray(self.r.render())

    def close(self):
        self.r.close()

    def focus(self):
        k = self.row["capability"]
        if k.startswith("agv.") or k == "station.check_dock":
            return "d435i", "车载深度相机  /  RGB"
        if k in ("station.panel", "station.verify_cycle"):
            k = self.rows[self.i - 1]["capability"]
        idx = {
            "i10h.press": 0,
            "i5h.press": 1,
            "i10h.prepare_return": 2,
            "i10h.stop_return": 2,
            "i5h.start_return": 3,
        }.get(k)
        if idx is not None:
            x, y, z = KEYS[idx]
            return free((x, y, z + 0.035), 82, -29, 0.49), "正送  /  黑色按钮" if idx < 2 else "回程  /  蓝色按钮"
        if k in ("station.watch", "station.query_camera"):
            return "global_cam", "全局相机"
        if k == "station.watch_return":
            return free((-0.242 + self.d.qpos[19], 0, 0.685), 92, -45, 0.77), "回送空盘"
        return free(self.d.qpos[-7:-4] + [0, 0, 0.03], 78, -31, 0.46), "工位特写"

    def wide(self, t):
        if t < 12.75:
            return free((-2.03, -0.77, 0.0), 90, -80, 5.04)
        return free((-0.03, -0.02, 0.78), 75, -24, 2.78)

    def frame(self, t):
        self.seek(t)
        f = self.f
        c = Image.new("RGB", (1536, 896), NAVY)
        d = ImageDraw.Draw(c)
        put(d, 24, 44, "AUBO BENCH", 27, MINT, True)
        put(
            d,
            240,
            44,
            "车间闭环  /  "
            + {"compound": "四重故障", "jam": "持续卡滞", "clean": "正常", "return_miss": "回程按空"}[
                self.report["condition"]
            ],
            25,
            INK,
            True,
        )
        tag = "规则基线" if self.report["policy"] == "reference" else "外部策略"
        put(d, 1510, 44, "MUJOCO   1.1     /     RUA   ·   " + tag, 20, MUTED, True, "rm")
        c.paste(self.snap(self.wide(t)), (24, 87))
        cam, name = self.focus()
        c.paste(self.snap(cam).resize((388, 233), Image.Resampling.LANCZOS), (1124, 87))
        d.rounded_rectangle((1136, 98, 1385, 132), 6, NAVY)
        put(d, 1146, 115, name, 17, INK, True)
        d.rounded_rectangle((1124, 337, 1512, 735), 12, PANEL)
        put(d, 1144, 372, "当前技能", 18, MUTED, True)
        put(d, 1490, 372, f"{self.i+1:02d} / {len(self.rows):02d}", 18, MINT, True, "rm")
        title = WORDS.get(self.row["capability"], self.row["capability"])
        if self.report["item"] != "018_microphone":
            title = title.replace("麦克风", "物品")
        if t >= self.total:
            score = self.report["score"]
            title = "空盘到位，闭环通过" if score["cycle"] else ("驱动已关，等待排障" if score["safe_stop"] else "未通过验收")
        put(d, 1144, 418, title, 22, INK, True)
        put(d, 1144, 458, self.row["capability"], 17, BLUE)
        d.line((1144, 491, 1492, 491), fill="#31536a")
        put(d, 1144, 524, "隐藏物理真值", 18, GOLD, True)
        for k, (label, value) in enumerate(
            [
                ("支撑", ["悬空", "车筐", "输送盘", "桌面 B", "地面"][f[2]]),
                ("盘位", f"{(-.242+self.d.qpos[19])*1000:+.1f} mm"),
                ("带速", f"{self.d.qvel[19]*1000:+.1f} mm/s"),
                ("正送 / 回程", f"{f[0+4]} · {f[5]}   /   {f[7]} · {f[6]}"),
            ]
        ):
            put(d, 1144, 568 + k * 40, label, 18, MUTED)
            put(d, 1490, 568 + k * 40, value, 18, INK, True, "rm")
        put(d, 24, 783, f"{min(self.total,t):05.2f} / {self.total:.2f} s", 22, INK, True)
        put(d, 310, 783, {1: "正向输送", -1: "空盘返程", 0: "驱动关闭"}[f[3]], 22, MINT if f[3] else GOLD, True)
        if self.alert:
            d.rounded_rectangle((544, 758, 1080, 809), 6, fill="#812834" if f[8] else "#431e2b")
            put(d, 563, 783, "语音报警   /   " + ALERT[self.alert], 21, INK, True)
        put(d, 1510, 783, "固定参考机体    i10H  +  i5H", 18, MUTED, False, "rm")
        d.rounded_rectangle((24, 837, 1512, 846), 4, fill="#284259")
        d.rounded_rectangle(
            (24, 837, 24 + max(10, int(1488 * min(t / self.total, 1))), 846), 4, fill=MINT
        )
        return c


def audio_track(root, report, seconds):
    if not (root / "voice").is_dir():
        root = ROOT / "benchmark_release" / "v1_1" / "workshop"
    sample_rate = 22050
    output = np.zeros(round(seconds * sample_rate))
    for a in report["alerts"]:
        with wave.open(str(root / "voice" / (a["code"] + ".wav"))) as src:
            if src.getnchannels() != 1 or src.getsampwidth() != 2:
                raise ValueError("need mono PCM16")
            src_rate = src.getframerate()
            y = np.frombuffer(src.readframes(src.getnframes()), "<i2")
            t = np.arange(round(len(y) * sample_rate / src_rate)) * src_rate / sample_rate
            y = np.interp(t, np.arange(len(y)), y)
            start = round(a["t0"] * sample_rate)
            tail = output[start : start + len(y)]
            tail += y[: len(tail)]
    return np.clip(output, -32768, 32767).astype("<i2").tobytes()


def film(folder, fps=12):
    import tempfile

    r = Replay(folder)
    n = math.ceil((r.total + 3.5) * fps)
    try:
        with tempfile.TemporaryDirectory() as t:
            a = Path(t) / "speech.s16"
            a.write_bytes(audio_track(folder.parent, r.report, n / fps))
            cmd = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1536x896",
                "-r",
                str(fps),
                "-i",
                "-",
                "-f",
                "s16le",
                "-ar",
                "22050",
                "-ac",
                "1",
                "-i",
                str(a),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(folder / "cycle.mp4"),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            try:
                for i in range(n):
                    proc.stdin.write(r.frame(i / fps).tobytes())
            finally:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("error encoding MP4")
    finally:
        r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--preview", type=float)
    a = p.parse_args()
    if a.preview is None:
        film(a.folder, a.fps)
    else:
        replay = Replay(a.folder)
        replay.frame(a.preview).save(a.folder / "preview.jpg", quality=92)
        replay.close()
