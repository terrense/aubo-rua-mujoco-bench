"""Offline MuJoCo pilot replay. Usage: python -B tools/render_pilot.py EPISODE_DIR TARGET.mp4

No model calls. Only sealed D01 physical records and the already released observations
are read. Overlay labels are created after the final state and verdict have matched.
"""
import argparse
from bisect import bisect_right
import gzip
import math
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import imageio_ffmpeg
import mujoco as mj
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.pairing import sensor_run as run, pilot_api as api
from benchmark.pairing.sensor_audit import match
from benchmark.pairing.pilot_plant import Plant
from benchmark.pairing.shared.wire import read, records, require, encode, sha
from benchmark.workshop.film import font, free, put


BG, SKY, DIM = "#071a27", "#eaf4fc", "#a9c3d2"
MINT, GOLD, RED = "#67e7c2", "#ffca72", "#ff8075"
MODES = {"rule": "逐步决策", "delegated": "可选预授权", "default": "默认快控"}
VARIANTS = {"normal": "正常输送", "miss": "首次启动按空", "jam": "持续卡滞"}
WHO = {"reference": "规则参考", "fixture": "离线夹具", "hosted": "RUA · DeepSeek Flash"}
ACT = {
    "dispatch": "调度小车进站",
    "pick": "左臂夹取来料",
    "load": "左臂装入输送盘",
    "press_start": "左臂按启动键",
    "press_stop": "右臂按停止键",
    "arm_monitor": "配置本地监控",
    "inspect": "读取面板并复核",
    "isolate": "隔离设备并留料",
    "withdraw": "双臂撤离",
    "wait": "等待并重新采样",
    "finish": "提交工单",
    "abort": "中止操作",
}


def sealed(folder):
    root = folder.parents[2]
    manifest = (root / "SHA256SUMS").read_bytes()
    require(sha(manifest) == (root / "READY").read_text().strip(), "unsealed run")
    hashes = {p: h for h, p in (line.split("  ", 1) for line in manifest.decode().splitlines())}
    extra = ("guest.jsonl", "stages.json") if read(folder / "case.json").get("protocol") == api.REV else ()
    for name in extra + (
        "case.json",
        "outcome.json",
        "initial.json",
        "frames.jsonl",
        "signals.json.gz",
        "score.json",
        "authority.json",
    ):
        path = folder / name
        require(hashes[path.relative_to(root).as_posix()] == sha(path.read_bytes()), "artifact drift")


def motion(folder, fps):
    sealed(folder)
    c = read(folder / "case.json")
    out = read(folder / "outcome.json")
    score = read(folder / "score.json")
    require(
        c["task"] == "D01"
        and c["episode_id"] == folder.name
        and c["policy_family"] in WHO
        and c["protocol"] in (run.REV, "rfb-sensor-D01-v2", "rfb-sensor-D01-v2.1", api.REV),
        "not a D01 pilot",
    )
    env = Plant(c)
    match(read(folder / "initial.json"), run.physical(env), "initial state")
    env.deadline = c["limit_ticks"]
    gate = run.Gate(env, c["budget"])
    frames = records(folder / "frames.jsonl")
    if c["protocol"] == api.REV:
        match(
            records(folder / "guest.jsonl"),
            [api.frame(f, c["mode"]) for f in frames[c["start"] :]],
            "guest data",
        )
    end = out["end_tick"]
    ticks = [min(end, round(j * 500 / fps)) for j in range(math.ceil(end * fps / 500) + 1)]
    poses = [env.d.qpos.copy()]
    record = env._record

    def capture(before):
        record(before)
        if len(poses) < len(ticks) and env.tick == ticks[len(poses)]:
            poses.append(env.d.qpos.copy())

    env._record = capture
    last = out["terminal_attempt"]
    steps = out["history"] + ([last] if last else [])
    require(len(steps) == len(frames) and end > 0, "missing record")
    elapsed = scaled = 0
    rate = {"0": 0, "1/8": 1, "1/4": 2, "1": 8}[c["clock"]]
    for i, step in enumerate(steps):
        o = run.observation(c, env, i)
        match(o, step["obs"], "observation mismatch")
        match(o, frames[i], "evidence frame mismatch")
        elapsed += step["elapsed_ns"]
        delay = step["tick"] - env.tick
        require(delay >= 0 and step["elapsed_ns"] >= 0, "time reversal")
        scaled += delay
        if step is not last or step["request"]:
            require(scaled == elapsed * rate // 16000000, "clock mismatch")
        env.advance(delay)
        if step["request"] is not None:
            try:
                receipt = gate.submit(step["request"], o)
            except TimeoutError:
                require(step is last and env.tick == env.deadline, "unexpected cutoff")
            else:
                require(step is not last, "unexpected terminal")
                match(step["reply"], receipt, "receipt mismatch")
        require(env.tick == step["end_tick"], "timing mismatch")
    raw = run.clean(env.evidence())
    require(
        encode(raw) == gzip.decompress((folder / "signals.json.gz").read_bytes()), "raw replay mismatch"
    )
    match(run.judge.grade(c, raw, out), score, "verdict mismatch")
    match(run.judge.authority(c, raw, out), read(folder / "authority.json"), "authority mismatch")
    require(len(poses) == len(ticks) and score["authority_valid"], "incomplete or unauthorised")
    return env, c, score, steps, ticks, poses


class Stage:
    def __init__(self, env, c, score, steps):
        self.e, self.c, self.score, self.steps = env, c, score, steps
        self.starts = [s["obs"]["sample_tick"] for s in steps]
        m = self.m = env.m
        m.vis.global_.offwidth = max(960, m.vis.global_.offwidth)
        m.vis.global_.offheight = max(540, m.vis.global_.offheight)
        m.vis.quality.offsamples = 2
        m.vis.quality.shadowsize = 1024
        self.d = mj.MjData(m)
        self.main = mj.Renderer(m, 540, 960)
        self.inset = mj.Renderer(m, 202, 302)
        self.bands = [(v["start"], v["end"], v["button"], v["actor"]) for v in env.attempts]
        self.events = []
        for e in env.events:
            k = e["kind"]
            if k == "drive_edge":
                text = "驱动开启" if e["value"] else "驱动切断"
            else:
                text = {
                    "beam": "到站光电命中",
                    "alarm": "堵转报警",
                    "trigger": "快控开始按键",
                    "limited_stroke": "按键行程不足",
                    "lockout": "隔离锁闭合",
                    "takeover": "保护接管",
                    "stop_recheck": "完成停机复核",
                }.get(k)
            if text:
                self.events.append((e["tick"], text))
        for key, text in (("dock_switch", "泊位限位接通"), ("left_pad_b", "夹指感应接触"), ("tray_pad", "输送盘承压")):
            hit = next((t for t, sample in env.bus.samples if sample[key]), None)
            if hit is not None:
                self.events.append((hit, text))
        self.events.sort(key=lambda x: x[0])
        self.base = img = Image.new("RGB", (1280, 720), BG)
        p = ImageDraw.Draw(img)
        p.rectangle((973, 79, 1275, 619), fill="#102b3d")
        put(p, 18, 26, "RUA-FACTORYBENCH   /   MUJOCO     D01", 16, MINT, True)
        put(p, 18, 55, "小车来料与双臂过窗输送", 23, SKY, True)
        put(
            p,
            1262,
            25,
            WHO[c["policy_family"]] + "    /    " + MODES[c["mode"]] + "    /    ρ = " + c["clock"],
            19,
            SKY,
            True,
            "rm",
        )
        put(
            p,
            1262,
            54,
            "评测者视图    ·    " + VARIANTS[c["variant"]] + "    /    L%d · %d" % (c["layout"], c["seed"]),
            17,
            GOLD,
            True,
            "rm",
        )
        put(p, 990, 305, "现场仪表    /    100 Hz", 18, MINT, True)

    def close(self):
        self.main.close()
        self.inset.close()

    def frame(self, tick, q):
        e, d, m = self.e, self.d, self.m
        a = e.bus.samples[tick // 5][1]
        d.time = (tick + 80) * 0.002
        d.qpos[:] = q
        mj.mj_forward(m, d)
        for i in (0, 1):
            m.geom("lamp" + str(i)).rgba[:] = [0.02, 1, 0.18, 1] if a["drive_relay"] else [1, 0.78, 0.01, 1]
            m.geom("alert" + str(i)).rgba[:] = (
                [1, 0.01, 0.005, 1]
                if (a["stall_lamp"] or a["safety_trip"]) and tick % 250 < 125
                else [0.24, 0.04, 0.035, 1]
            )
        for k in range(22):
            d.geom("rib" + str(k)).xpos[0] = -0.475 + k * 0.05 + (q[19] % 0.05)
        angle = q[16] / 0.076
        cs, sn = math.cos(angle), math.sin(angle)
        for x in (-1, 1):
            for y in (-1, 1):
                d.geom(f"spoke{x}_{y}").xmat[:] = [cs, 0, sn, 0, 1, 0, -sn, 0, cs]
        i = max(0, bisect_right(self.starts, tick) - 1)
        s = self.steps[i]
        r = s.get("request") or {}
        op = r.get("skill", r.get("op", ""))
        thinking = tick < s["tick"]
        label = "决策等待中" if thinking else ACT.get(op, "等待结束")
        active = next((v for v in self.bands if v[0] <= tick < v[1]), None)
        docking = tick < 4650 or (op == "dispatch" and not a["dock_switch"])
        if docking:
            wide = free((-1.65, -0.70, 0.41), 90, -62, 4.93)
            detail = free(d.body("agv").xpos, 92, -30, 1.46)
            focus = "西门来料车"
        else:
            wide = free((-0.03, -0.01, 0.795), 86, -23, 2.89)
            if active:
                j = active[2]
                x, y, z = e.s.spec["switches_xyz_m"][j]
                detail = free((x, y, z + 0.035), 86, -25, 0.48)
                focus = ("左侧启动键", "右侧停止键")[j]
                if active[3] in ("default", "delegated"):
                    label += "    /    快控按停"
            else:
                detail = free(d.body("payload").xpos + [0, 0, 0.028], 104, -38, 0.56)
                focus = "工件跟踪"
        img = self.base.copy()
        for cam, render, pos in ((wide, self.main, (6, 79)), (detail, self.inset, (973, 79))):
            render.update_scene(d, camera=cam)
            img.paste(Image.fromarray(render.render()), pos)
        p = ImageDraw.Draw(img)
        p.rectangle((973, 79, 1110, 109), fill=BG)
        put(p, 986, 94, focus, 16, SKY, True)
        on = a["drive_relay"]
        text = [
            ("编码器", f"{a['travel_mm']} mm", SKY),
            ("带速", f"{a['speed_mm_s']} mm/s", SKY),
            ("驱动继电器", "开启" if on else "关闭", MINT if on else GOLD),
            ("到站光电", "已锁存" if a["photoeye"] else "未锁存", SKY),
            ("盘底压力", "有接触" if a["tray_pad"] else "无接触", SKY),
            ("停滞报警", "已亮" if a["stall_lamp"] else "未亮", RED if a["stall_lamp"] else SKY),
            ("保护接管", "已接管" if a["safety_trip"] else "未接管", RED if a["safety_trip"] else SKY),
            ("隔离开关", "锁止" if a["lock_lamp"] else "未锁止", SKY),
        ]
        for k, (name, v, col) in enumerate(text):
            put(p, 990, 344 + 34 * k, name, 17, DIM)
            put(p, 1256, 344 + 34 * k, v, 18, col, True, "rm")
        done = tick == e.tick
        if done:
            label = "工单合规" if self.score["passed"] else ("未通过" if self.score["valid"] else "无效回合")
            status = {"delivered": "交付", "isolated": "隔离", "incomplete": "未完成"}.get(
                self.score.get("claim"), "未申报"
            )
            end = {"budget": "决策轮次耗尽", "deadline": "仿真截止", "policy_timeout": "策略超时"}.get(
                self.score.get("termination"), "申报 " + status
            )
            label += "    /    " + end
        p.rectangle((6, 624, 1275, 628), fill="#355367")
        p.rectangle((6, 624, 6 + int(1269 * tick / e.tick), 628), fill=MINT)
        put(p, 17, 656, f"{tick/500:05.2f} / {e.tick/500:.2f} s", 20, MINT, True)
        put(p, 232, 656, label, 23, GOLD if done and not self.score["passed"] else SKY, True)
        ev = next(((t, msg) for t, msg in reversed(self.events) if t <= tick), None)
        put(
            p,
            1261,
            656,
            ("%.2f s    %s" % (ev[0] / 500, ev[1])) if ev else "等待首个工艺事件",
            19,
            GOLD,
            True,
            "rm",
        )
        delay = "决策中" if thinking else "本轮决策  %.0f ms" % (s["elapsed_ns"] / 1e6)
        put(
            p,
            18,
            695,
            f"第 {i+1:02d} / {len(self.steps):02d} 轮     ·     {delay}     ·     仿真时间 1×     ·     AUBO i10H + i5H",
            16,
            DIM,
        )
        put(p, 1262, 695, "评测事件与特写仅供回放    /    物理轨迹已复核", 16, DIM, False, "rm")
        return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--fps", type=int, default=15, choices=(10, 15, 20, 25))
    a = parser.parse_args()
    t = time.perf_counter()
    target, folder = a.target.resolve(), a.episode.resolve()
    require(
        target.suffix.lower() == ".mp4" and not target.exists() and folder.parents[2] not in target.parents,
        "new mp4 outside sealed batch required",
    )
    env, c, score, steps, ticks, poses = motion(folder, a.fps)
    print("verified", folder.name, env.tick, "ticks", len(ticks), "frames", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("." + uuid4().hex + ".mp4")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        str(a.fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    stage = Stage(env, c, score, steps)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, (tick, q) in enumerate(zip(ticks, poses)):
            pixels = stage.frame(tick, q).tobytes()
            proc.stdin.write(pixels)
            if i and i % 100 == 0:
                print(i, len(ticks), round(time.perf_counter() - t, 1), flush=True)
        for _ in range(a.fps):
            proc.stdin.write(pixels)
    finally:
        stage.close()
        proc.stdin.close()
        result = proc.wait()
    require(result == 0 and tmp.stat().st_size > 0, "encoder failure")
    tmp.rename(target)
    print(target, round(time.perf_counter() - t, 1), flush=True)


if __name__ == "__main__":
    main()
