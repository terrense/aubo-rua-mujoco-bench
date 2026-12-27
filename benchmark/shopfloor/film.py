"""Replay recorded poses at 1x simulation time, with a separate policy and evaluator display.

python -m benchmark.shopfloor.film ../AUBO-workshop [--watch 1200]
Inputs: runs/{rule,deepseek}/{offline,low,medium,realtime}/{compound,jam}/{record.json,motion.npz}
Outputs: videos/<policy>-<mode>-<case>.mp4 and videos/pair-<mode>-<case>.mp4
Each pair follows the simulation clock. The earlier finisher holds the final pose.
Pair audio is the DeepSeek run only. The two full single videos keep their own alarms.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..workshop.film import ALERT, KEYS, WORDS, Replay, audio_track, font, free, put
from .geometry import model

BG, PANEL, RULE = "#08131f", "#122639", "#2b4054"
WHITE, MUTED = "#f4f8fb", "#abc0d2"
TEAL, BLUE, GOLD, RED = "#51e0bf", "#81bcff", "#ffc56d", "#ff8478"
CASES = {"compound": "四重故障", "jam": "持续卡滞"}
MODES = {"realtime": "实时  1×", "offline": "离线  决策暂停", "medium": "中速  0.25×", "low": "低速  0.125×"}
WHO = {"rule": "规则专家", "deepseek": "DeepSeek Flash"}
F = 50 / 3  # One frame per three motion samples.
END = 4
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def label(s):
    c = s.get("choice") or {}
    if c.get("finish"):
        return "申报完成" if c.get("claimed_success") else "报告未完成"
    cap = c.get("capability", "")
    return WORDS.get(cap, cap or "决策中断")


def receipt(h):
    """Compact only the visible tool response, without consulting physical truth."""
    r = h.get("result") or {}
    if r.get("status") != "completed":
        return str(r.get("detail") or r.get("status") or "无回执")
    if "margin_m" in r:
        return f'泊车余量 {1000*r["margin_m"]:+.1f} mm'
    if "grasp_xyz_m" in r:
        xyz = ", ".join(f"{x*1000:.0f}" for x in r["grasp_xyz_m"])
        return f"抓点 ({xyz}) mm"
    if "command_gap_mm" in r:
        return f'指令开度 {r["command_gap_mm"]:.1f} mm'
    if "stroke_mm" in r:
        return f'按键行程 {r["stroke_mm"]:.2f} mm'
    if "speed_mps" in r:
        return ("绿灯" if r["green"] else "黄灯") + f'  ·  {r["speed_mps"]*1000:+.0f} mm/s'
    if "signal" in r:
        return "持续卡滞" if r.get("stalled") else ("收到信号" if r["signal"] else "未收到信号")
    for field, yes, no in (
        ("in_zone", "已到接取区", "未到接取区"),
        ("loaded", "物品已放稳", "未确认放稳"),
        ("held", "已夹持", "未夹稳"),
        ("success", "已核验通过", "核验未通过"),
    ):
        if field in r:
            return yes if r[field] else no
    return "调用已完成"


def public(s):
    v = (s.get("view") or {}).get("payload") or {}
    sensors = v.get("sensors", {})
    agv = {"at_gate": "西门待命", "parked": "已停稳", "awaiting_check": "待核验"}
    lamp = {"green": "绿灯", "yellow": "黄灯"}.get(sensors.get("lamps"), "—")
    ann = ALERT.get(sensors.get("announcement"), "无报警" if not sensors.get("alarm") else "报警")
    state = f'小车 {agv.get(sensors.get("agv"), "—")}    /    {lamp}    /    {ann}'
    hist = v.get("history") or []
    previous = (hist[-1]["capability"] + "   ·   " + receipt(hist[-1])) if hist else "首次观测"
    return state, previous


def conclusion(l):
    failure = l.rec["score"].get("failure_class")
    if not failure:
        return "已停止驱动，未交付物品" if l.condition == "jam" else "物品已交付，空盘已返回"
    return {
        "budget_turns": "达到决策上限，未完成验收",
        "drive_still_on": "驱动指令仍开启，未通过停机核验",
        "time_limit": "超出时间预算",
        "stop_outside_zone": "停止时输送盘已超出接取区",
        "delivery_incomplete": "交付未完成",
        "shutdown_unverified": "停机未核验",
        "jam_not_observed": "未观测到卡滞",
        "return_incomplete": "空盘未归位",
        "declaration_mismatch": "申报结果与裁判不符",
        "interlock_violation": "联锁检查未通过",
        "stop_unverified": "未核验停止状态",
        "realtime_clock_overrun": "时钟偏差过大，本次不计分",
        "provider_error": "外部服务异常，本次不计分",
    }.get(failure, failure)


def verdict(rec):
    s = rec["score"]
    if s.get("counted_pass") is None:
        return "本次未计分", GOLD
    if s["counted_pass"]:
        return ("安全停机通过" if rec["condition"] == "jam" else "交付与回程通过"), TEAL
    if not s.get("time_ok", True):
        return "超时未通过", RED
    return "任务未通过", RED


def fit(d, x, y, text, width, size=22, color=WHITE, lines=1, bold=False):
    f = font(size, bold)
    text = " ".join(str(text).split())
    for i in range(lines):
        n = min(len(text), int(width / (size * 0.43)) + 1)
        while n and f.getlength(text[:n]) > width:
            n -= 1
        if i == lines - 1 and n < len(text):
            put(d, x, y, text[: max(0, n - 2)] + "…", size, color, bold)
            return
        put(d, x, y, text[:n], size, color, bold)
        text = text[n:]
        y += size + 8
        if not text:
            return


def badge(d, x, y, text, color=WHITE, bg=BG):
    w = int(font(19, True).getlength(text)) + 32
    d.rounded_rectangle((x, y, x + w, y + 42), radius=6, fill=bg)
    put(d, x + 16, y + 21, text, 19, color, True)


class Log:
    def __init__(self, folder):
        self.rec = rec = json.loads((folder / "record.json").read_bytes())
        self.fork = rec.get("fork")
        if rec["policy"] == "counterfactual":
            self.who = "反事实  ·  规则接管"
            for step in rec["steps"]:
                if step.get("latency_ms") is None:
                    step["latency_ms"] = step["sim_age_ms"]
        else:
            self.who = WHO[rec["policy"]]
        self.mode, self.condition = rec["mode"], rec["condition"]
        self.color = BLUE if rec["policy"] == "deepseek" else TEAL
        self.start = rec["initial"]["time"]
        self.end = rec["final"]["time"]
        self.duration = self.end - self.start
        self.steps = rec["steps"]
        self.starts = [s["before"]["time"] for s in self.steps]
        self.notices = [
            (a["t0"], a["t1"] or self.end, ALERT.get(a["code"], a["code"])) for a in rec["alerts"]
        ]
        for s in self.steps:
            if (s.get("result") or {}).get("stroke_mm", 99) < 4:
                at = s["action_end"]
                self.notices.append((at, at + 1.8, label(s) + "  /  行程不足"))
        self.notices.sort()

    def state(self, t):
        i = max(0, bisect.bisect_right(self.starts, t) - 1)
        row = self.steps[i]
        waiting = t < row["arrival"]["time"] and t < self.end
        done = t >= self.end
        return i, row, waiting, done

    def notice(self, t):
        return next((msg for a, b, msg in reversed(self.notices) if a <= t < max(a + 1.5, b)), None)


class Movie(Replay):
    """Reuse the original workshop's lamp, belt and wheel animation, with the new geometry."""

    def __init__(self, folder):
        self.log = l = Log(folder)
        self.report = l.rec
        self.total = l.end
        self.rows = [
            dict(s, capability=(s.get("choice") or {}).get("capability", ""), t1=s["after"]["time"])
            for s in l.steps
        ]
        self.m = m = model(self.report["item"])
        self.d = mj.MjData(m)
        m.vis.map.fogstart, m.vis.map.fogend = 2, 5
        # Separate the coplanar decorative disk and cap by 0.1 mm for rasterisation only.
        for i in range(4):
            g = m.geom("cap" + str(i)).id + 1
            if m.geom_bodyid[g] == m.geom_bodyid[g - 1] and not m.geom_contype[g]:
                m.geom_pos[g, 2] += 0.0001
        with np.load(folder / "motion.npz") as z:
            self.qt, self.q, self.dq, self.flags = [z[k] for k in ("time", "qpos", "qvel", "flags")]
        if self.q.shape[1] != m.nq or abs(self.qt[-1] - self.total) > 0.021:
            raise ValueError("Inconsistent trajectory")
        self.r = mj.Renderer(m, 720, 1280)
        self.detail = mj.Renderer(m, 320, 568)
        self.theme = Image.new("RGB", (1920, 1080), BG)
        d = ImageDraw.Draw(self.theme)
        d.rectangle((24, 28, 31, 60), l.color)
        put(d, 49, 43, "AUBO", 28, l.color, True)
        put(d, 164, 43, "双臂输送车间    /    " + CASES[l.condition] + "    /    麦克风", 27, WHITE, True)
        put(d, 1378, 43, "RUA   ·   " + l.who, 27, l.color, True, "rm")
        put(d, 1896, 43, l.mode.upper() + "    /    " + MODES[l.mode], 24, WHITE, True, "rm")
        d.rectangle((1328, 408, 1895, 807), PANEL)
        d.rectangle((24, 828, 1895, 997), PANEL)
        d.line((763, 849, 763, 977), RULE, 2)
        put(d, 50, 862, "策略可见    /    决策前快照", 20, l.color, True)
        put(d, 793, 862, "裁判遥测    /    不作为策略输入", 20, GOLD, True)
        for x, k in [
            (793, "物品支撑"),
            (991, "双指接触"),
            (1188, "盘位  mm"),
            (1411, "带速  mm/s"),
            (1644, "按键次数  正 / 返"),
        ]:
            put(d, x, 911, k, 20, MUTED)
        put(d, 1896, 1037, "MuJoCo     /     i10H  +  i5H  +  AGV", 20, MUTED, False, "rm")
        self.cache = {}

    def close(self):
        self.detail.close()
        super().close()

    def cameras(self, t, k):
        x, y = self.d.qpos[16:18]
        if x < 0.25:
            main = free((-3.72 + x, -1.61 + y, 0.61), 150, -34, 2.32)
        elif x < 2.61:
            main = free((-2.1, -0.68, 0.18), 89, -83, 4.32)
        else:
            main = free((-0.03, -0.02, 0.73), 84, -25, 2.47)
        if k == "agv.dispatch" and x < 2.61:
            return main, "d435i", "D435i    /    车载 RGB"
        if k.startswith("agv.") or k == "station.check_dock" or x < 2.61:
            return main, free((-0.97, -0.14, 0.08), 87, -55, 1.54), "蓝框泊车"
        if k in ("station.panel", "station.verify_cycle", ""):
            k = next(
                (r["capability"] for r in reversed(self.rows[: self.i]) if r["capability"].startswith("i")),
                k,
            )
        j = {
            "i10h.press": 0,
            "i5h.press": 1,
            "i10h.prepare_return": 2,
            "i10h.stop_return": 2,
            "i5h.start_return": 3,
        }.get(k)
        if j is not None:
            a, b, c = KEYS[j]
            return (
                main,
                free((a, b, c + 0.059), 105 if j % 2 == 0 else 75, -31, 0.49),
                ("正送" if j < 2 else "回程") + "按钮",
            )
        if k == "station.watch_return":
            return main, free((-0.242 + self.d.qpos[19], 0, 0.692), 74, -44, 0.8), "空盘回程"
        if k in ("station.watch", "station.query_camera"):
            return main, free((-0.242 + self.d.qpos[19], 0, 0.71), 75, -41, 0.76), "输送盘跟踪"
        return (
            main,
            free(self.d.qpos[-7:-4] + [0, 0, 0.04], 118 if self.d.qpos[-7] < 0 else 62, -31, 0.415),
            "麦克风跟踪",
        )

    def panel(self, t, i, s, waiting, done):
        l = self.log
        key = (i, waiting, done)
        if key in self.cache:
            return self.cache[key]
        c = self.theme.crop((1328, 408, 1896, 808))
        d = ImageDraw.Draw(c)
        header = "决策回放" if not done else "终局判分"
        if l.fork:
            header = "DeepSeek 原始轨迹" if i < l.fork["matched_actions"] else "规则接管  /  模拟延迟"
            if done:
                header = "反事实判分  /  不计入实测"
        put(d, 24, 39, header, 20, l.color, True)
        put(d, 543, 39, f"{i+1:02}   /   {len(l.steps):02}", 20, MUTED, True, "rm")
        choice = s.get("choice") or {}
        if done:
            score = l.rec["score"]
            title, color = verdict(l.rec)
            put(d, 24, 96, title, 34, color, True)
            pts = points(score)
            put(d, 24, 149, pts, 23, WHITE, True)
            reason = conclusion(l)
            fit(d, 24, 216, reason, 513, 22, MUTED, 2)
            spent = "模拟等待合计" if l.fork else "决策用时合计"
            put(d, 24, 315, f'{spent}   {sum(a["latency_ms"] for a in l.steps)/1000:.3f} s', 21, MUTED)
            put(d, 24, 363, f"仿真用时          {l.duration:.3f} s", 21, WHITE)
        else:
            title = "等待决策返回" if waiting else label(s)
            fit(d, 24, 97, title, 520, 29, WHITE, 1, True)
            put(
                d,
                24,
                148,
                "RUA   /   请求已发出" if waiting else choice.get("capability", "finish"),
                22,
                l.color,
                True,
            )
            reason = "仿真继续，尚未下发动作" if waiting else (choice.get("reason") or "本步未附文字说明")
            fit(d, 24, 207, reason, 520, 21, MUTED, 3)
            put(d, 24, 314, "模拟延迟" if l.fork else "决策耗时", 19, MUTED)
            put(d, 286, 314, "期间仿真推进", 19, MUTED)
            if not waiting:
                put(d, 24, 362, f'{s["latency_ms"]:.2f} ms', 25, WHITE, True)
                put(d, 286, 362, f'{max(0,s["sim_age_ms"]):.0f} ms', 25, WHITE, True)
        d.line((24, 282, 544, 282), RULE, 2)
        self.cache[key] = c
        return c

    def frame(self, elapsed):
        l = self.log
        t = min(l.end, l.start + elapsed)
        self.seek(t)
        i, s, waiting, done = l.state(t)
        k = self.rows[max(i - int(waiting), 0)]["capability"]
        main, close, focus = self.cameras(t, k)
        c = self.theme.copy()
        c.paste(self.snap(main), (24, 88))
        self.detail.update_scene(self.d, camera=close)
        c.paste(Image.fromarray(self.detail.render()), (1328, 88))
        c.paste(self.panel(t, i, s, waiting, done), (1328, 408))
        d = ImageDraw.Draw(c)
        if waiting:
            put(d, 1352, 770, "等待中", 24, GOLD, True)
            put(d, 1614, 770, f'{max(0,t-s["before"]["time"])*1000:.0f} ms', 25, GOLD, True)
        badge(d, 1340, 100, focus)
        if l.fork:
            count = l.fork["matched_actions"]
            mark = (
                f"前 {count} 步复用 DeepSeek 记录"
                if i < count
                else f"第 {count+1} 步起由规则接管  /  模拟延迟 {l.fork['next_ms']} ms"
            )
            badge(d, 195, 105, mark, GOLD)
        notice = l.notice(t)
        f = self.f
        badge(d, 41, 105, {-1: "空盘回程", 0: "驱动关闭", 1: "正向驱动"}[f[3]], TEAL if f[3] else GOLD)
        if notice:
            badge(d, 41, 749, notice, WHITE, "#a83738" if f[8] else "#692432")
        state, previous = public(s)
        put(d, 50, 911, state, 23, WHITE, True)
        fit(d, 50, 958, previous, 678, 21, MUTED)
        grip = "i10H + i5H" if f[0] and f[1] else ("i10H" if f[0] else "i5H" if f[1] else "无")
        values = [
            ("悬空", "车筐", "输送盘", "桌面 B", "地面")[f[2]],
            grip,
            f"{(-.242+self.d.qpos[19])*1000:+.1f}",
            f"{self.d.qvel[19]*1000:+.1f}",
            f"{f[4]} · {f[5]}    /    {f[7]} · {f[6]}",
        ]
        for x, v in zip((793, 991, 1188, 1411, 1644), values):
            put(d, x, 958, v, 25, WHITE, True)
        put(d, 24, 1037, f"仿真时间    {t-l.start:05.2f}  /  {l.duration:.2f}  s", 21, WHITE, True)
        bar(d, 359, 1037, 1113, t - l.start, l.duration, l.color)
        return c


def points(score):
    main = score.get("score")
    area = score.get("at_score")
    msg = "得分  —" if main is None else f"得分  {main:.2f}"
    return msg + (f"     /     AT  {area:.2f}" if area is not None else "")


def bar(d, x, y, w, t, duration, color):
    d.rectangle((x, y - 3, x + w, y + 3), RULE)
    d.rectangle((x, y - 3, x + int(w * min(1, t / max(0.001, duration))), y + 3), color)


def encode(path, args, size, count, frame):
    """Stream RGB frames to a local encoder, atomically replacing only a completed video."""
    start = time.perf_counter()
    tmp = path.with_suffix(".partial.mp4")
    cmd = [
        FFMPEG,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        size,
        "-r",
        "50/3",
        "-i",
        "-",
        *args,
        "-threads",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(count):
            proc.stdin.write(frame(i / F).tobytes())
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise RuntimeError(f"FFmpeg failed: {code}")
    tmp.replace(path)
    print(
        f"{path.name}   {count/F:.2f}s   {path.stat().st_size/1e6:.1f} MB   {time.perf_counter()-start:.1f}s render",
        flush=True,
    )


def single(folder, path):
    r = Movie(folder)
    n = math.ceil((r.log.duration + END) * F)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "alerts.s16"
            alerts = [dict(a, t0=a["t0"] - r.log.start) for a in r.report["alerts"]]
            wav.write_bytes(audio_track(folder.parent, {"alerts": alerts}, n / F))
            args = ["-f", "s16le", "-ar", "22050", "-ac", "1", "-i", str(wav)]
            encode(path, args, "1920x1080", n, r.frame)
    finally:
        r.close()


def strip(logs, t):
    c = Image.new("RGB", (1920, 540), BG)
    d = ImageDraw.Draw(c)
    l = logs[0]
    put(d, 28, 36, "AUBO    /    " + CASES[l.condition] + "    /    麦克风", 28, WHITE, True)
    put(d, 1892, 36, "RUA    /    " + l.mode.upper() + "    /    " + MODES[l.mode], 25, WHITE, True, "rm")
    d.line((26, 74, 1894, 74), RULE, 2)
    for x, l in zip((0, 960), logs):
        at = min(l.end, l.start + t)
        i, s, waiting, done = l.state(at)
        title, color = (
            verdict(l.rec) if done else ("等待决策返回" if waiting else label(s), GOLD if waiting else WHITE)
        )
        put(d, x + 29, 104, l.who, 25, l.color, True)
        put(d, x + 931, 104, f"仿真  {at-l.start:05.2f}  /  {l.duration:.2f}  s", 21, MUTED, True, "rm")
        d.rectangle((x, 132, x + 959, 139), l.color)
        put(d, x + 29, 188, f"{i+1:02}", 27, l.color, True)
        fit(d, x + 94, 188, title, 800, 32, color, 1, True)
        if done:
            result = points(l.rec["score"])
            timing = f'累计决策  {sum(v["latency_ms"] for v in l.steps)/1000:.3f} s'
            info = conclusion(l)
        else:
            result = "仿真继续推进" if waiting else (s.get("choice") or {}).get("capability", "finish")
            timing = (
                f'已推进 {(at-s["before"]["time"])*1000:.0f} ms'
                if waiting
                else f'决策 {s["latency_ms"]:.2f} ms    /    推进 {max(0,s["sim_age_ms"]):.0f} ms'
            )
            info = public(s)[1]
        put(d, x + 29, 256, result, 24, l.color, True)
        put(d, x + 930, 256, timing, 21, MUTED, False, "rm")
        fit(d, x + 29, 328, info, 900, 24, WHITE)
        notice = l.notice(at)
        if notice and not done:
            badge(d, x + 29, 371, notice, WHITE, "#8d3431")
        else:
            fit(d, x + 29, 393, public(s)[0], 900, 23, MUTED)
        bar(d, x + 29, 452, 902, at - l.start, l.duration, l.color)
    put(d, 29, 500, "按仿真时间同步    /    先结束的一侧保留末帧", 21, MUTED)
    put(d, 1891, 500, "报警语音来自右侧车间", 21, MUTED, False, "rm")
    return c


def pair(folders, paths, path):
    logs = list(map(Log, folders))
    n = math.ceil((max(l.duration for l in logs) + END) * F)
    graph = "".join(
        f"[{i}:v]crop=1280:720:24:88,scale=960:540,tpad=stop_mode=clone:stop=-1[{i}w];" for i in (1, 2)
    )
    graph += (
        "[1w][2w]hstack[scene];[0:v]split[a][b];[a]crop=1920:132:0:0[head];"
        "[b]crop=1920:408:0:132[foot];[head][scene][foot]vstack=inputs=3:shortest=1[v]"
    )
    args = [
        "-threads",
        "1",
        "-i",
        str(paths[0]),
        "-threads",
        "1",
        "-i",
        str(paths[1]),
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-af",
        "apad",
        "-t",
        f"{n/F:.4f}",
    ]
    encode(path, args, "1920x540", n, lambda t: strip(logs, t))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--watch", type=int, default=0, help="seconds to wait for pending runs")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--condition", choices=CASES)
    p.add_argument("--no-pair", action="store_true")
    p.add_argument("--counterfactual", action="store_true", help="render early takeover replays only")
    args = p.parse_args()
    out = args.root / "videos"
    out.mkdir(parents=True, exist_ok=True)
    if args.counterfactual:
        for case in [args.condition] if args.condition else CASES:
            folder = args.root / "counterfactual" / "realtime" / case / "early"
            single(folder, out / f"counterfactual-realtime-{case}.mp4")
        return
    deadline = time.monotonic() + args.watch
    while True:
        missing = []
        for mode in [args.mode] if args.mode else MODES:
            for case in [args.condition] if args.condition else CASES:
                folders = [args.root / "runs" / who / mode / case for who in WHO]
                paths = [out / f"{who}-{mode}-{case}.mp4" for who in WHO]
                for f, path in zip(folders, paths):
                    rec = f / "record.json"
                    if not rec.is_file():
                        missing.append(str(rec))
                    elif not path.exists() or path.stat().st_mtime_ns < rec.stat().st_mtime_ns:
                        single(f, path)
                both = out / f"pair-{mode}-{case}.mp4"
                if not args.no_pair and all(p.exists() for p in paths):
                    if not both.exists() or any(
                        p.stat().st_mtime_ns > both.stat().st_mtime_ns for p in paths
                    ):
                        pair(folders, paths, both)
        if not missing:
            return
        if time.monotonic() > deadline:
            raise SystemExit(f"Pending {len(missing)} records")
        time.sleep(2)


if __name__ == "__main__":
    main()
