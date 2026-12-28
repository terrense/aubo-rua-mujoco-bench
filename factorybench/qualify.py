"""Audit complete Isaac work-order attempts. Every retry remains in the denominator."""
from copy import deepcopy
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
from pathlib import Path
from collections import Counter
import numpy as np
from . import DT, ROOT
from .gallery import collect, load, need, sha, PAGE

BASE = ROOT / "qualification"
REVIEW = "live08"


def verify_replay(folder):
    from .expert import replay
    from .drive_review import verify
    verify(folder)
    report = replay(folder)
    print("REPLAY", folder.parent.name, folder.name, report["steps"], report["status"], flush=True)
    return report["sha256"]


def verify_backend(folder):
    env = load(folder / "backend.json")
    need(env["dt_s"] == DT and env["device"].startswith("cuda") and env["pipeline"]
         and env["dynamics"] and env["broadphase"].lower() == "gpu" and env["probe"] == 0,
         f"Unqualified backend {folder}")
    paths = sorted(p.parent for p in folder.glob("*/input.json"))
    need(sorted(env["tasks"]) == sorted(load(folder / "completed.json")["cases"]) ==
         [p.name for p in paths], f"Batch inventory mismatch {folder}")
    return paths


def check_video(run, row):
    path = BASE / run.parent.name.replace("live", "film") / run.name
    meta = load(path / "manifest.json")
    need(row["videos"] and meta["physics_sha256"] == row["physics"] and
         meta["pose_sha256"] == sha(path / "poses.npz"), f"Missing / wrong render {path}")
    for name, value in meta["run_metadata_sha256"].items():
        need(name in ("input.json", "end.json", "backend.json") and
             sha((run.parent if name == "backend.json" else run) / name) == value,
             f"Video provenance mismatch {run}")
    with np.load(path / "poses.npz", allow_pickle=False) as z:
        ticks = z["indices"]
        need(ticks.ndim == 1 and len(ticks) == meta["frames"] == len(z["xyz_wxyz"]) and
             ticks[0] == 0 and ticks[-1] < row["steps"] and (np.diff(ticks)>0).all() and
             np.isfinite(z["xyz_wxyz"]).all(), f"Invalid sample order {path}")


def counterexample(code, record):
    """Original upstream fault injection, applied to current GPU evidence."""
    from .reference import invalidate, mark
    raw = record["evidence"]
    checks = mark(code, raw)
    need(checks == record["checks"] and all(checks.values()) == record["passed"],
         code + " changed judge")
    if not record["passed"]:
        return []
    damaged = deepcopy(raw)
    invalidate(code, damaged)
    failures = [key for key, ok in mark(code, damaged).items() if not ok]
    need(failures, code + " accepted missing evidence")
    return failures


def press_forces(folder):
    """Fixed [4, 9) s diagnostic interval. The original judge uses its own events."""
    from .compile import build
    scene, _ = build((folder.name,0,1000))
    ids = {g["name"]:g["id"] for b in scene["bodies"] for g in b["geoms"]}
    with np.load(folder / "physics.npz", allow_pickle=False) as tape:
        points = tape["contacts"]
        need(len(tape["q"]) >= 4500, "Incomplete lid interval")
    lever = ids["lever"]
    records = []
    for i in (0,1):
        pad = ids[f"i10H_jaw{i}_pad"]
        hit = (((points[:,1] == pad) & (points[:,2] == lever)) |
               ((points[:,2] == pad) & (points[:,1] == lever)))
        force = np.bincount(points[hit,0].astype(int), weights=points[hit,3], minlength=4500)[2000:4500]
        records.append(dict(zero_ticks=int((force == 0).sum()), median_N=round(float(np.median(force)),5)))
    return records


def audit():
    runs = sorted(BASE.glob("live[0-9][0-9]"))
    films = sorted(BASE.glob("film[0-9][0-9]"))
    report = collect(runs, films, BASE / "index.html", [REVIEW])
    fixed = load(BASE / REVIEW / "backend.json")
    roster = sorted(job["code"] for job in report["jobs"])
    need(len(roster) == 48 and sorted(fixed["tasks"]) == roster and fixed["shape"] == "round"
         and fixed["contacts_at"] == "step_start" and fixed["point_pair"] and fixed["gentle"]
         and fixed["compliant"] and fixed["soft_tip"] and not fixed["brace"], "Not the frozen batch")
    all_paths = {p for folder in runs for p in verify_backend(folder)}
    need(not report["skipped"] and len(all_paths) == report["attempts"], "Inventory mismatch")
    ref = {r["case_id"]: r["sha256"] for r in load(ROOT / "evidence/starts.json")["starts"]}
    history = {}
    for job in report["jobs"]:
        code = job["code"]
        need(job["attempts"], f"No run {code}")
        history[code] = []
        for row in job["attempts"]:
            folder = BASE / row["batch"] / code
            all_paths.remove(folder)
            need(row.get("case_id") == code + "/L0-1000" and row["scene"] == ref[row["case_id"]]
                 and row["state"] in ("pass", "fail", "error") and row["contact_width"] == 6,
                 f"Unpaired or invalid attempt {folder} {row['messages']}")
            record = load(folder / "expert.json")
            if row["batch"] == REVIEW:
                need(bool(record.get("gentle")) == (code in ("C01","D01","C06")) and
                     bool(record.get("compliance")) == (code=="H04") and not record.get("brace"),
                     f"Incompatible expert options {folder}")
            need(record["status"] in ("graded", "expert_error"), f"Invalid expert {folder}")
            rejected = counterexample(code, record) if record["status"] == "graded" else []
            check_video(folder, row)
            history[code].append(dict(batch=row["batch"], state=row["state"], steps=row["steps"],
                                      failed_checks=[k for k,v in row["checks"].items() if not v],
                                      diagnostics=row["messages"], mutated_failures=rejected))
            if code in ("F01", "F02"):
                history[code][-1]["pad_forces_ticks_2000_to_4499"] = press_forces(folder)
    def counts(rows):
        return dict(Counter(r["state"] for r in rows))
    summary = dict(case="L0-1000", orders=len(history), attempts=report["attempts"], videos=report["videos"],
                   first=counts(a[0] for a in history.values()),
                   review=counts(r for a in history.values() for r in a if r["batch"] == REVIEW),
                   latest=counts(a[-1] for a in history.values()),
                   overall=counts(r for a in history.values() for r in a), history=history)
    return report, summary


def table(data):
    lines = ["# 统一复核 · 48 项工单", "",
             "每一行对应 L0 / 1000 的同一张工单。复核列只取 live08。判项、时长和录像均对应这次复核。列出首轮结论便于查找重试。异常退出计入首轮分母。",
             "", "[失败分析与参数](../docs/qualification.md) · [本地打开全部尝试](index.html) · [完整记录](summary.json)", "",
             "| 工单 | 工艺 | 首轮 | 复核 | 满足判项 | 仿真时长 | 过程证据 |",
             "|---|---|---|---|---:|---:|---|"]
    states = {"pass":"通过", "fail":"未通过", "error":"异常"}
    for job in data["jobs"]:
        code = job["code"]
        first = job["attempts"][0]
        review, = [t for t in job["attempts"] if t["review"]]
        links = (f"[录像](film08/{code}/film.mp4) · [判项](live08/{code}/expert.json)"
                 f" · [轨迹](live08/{code}/physics.npz)")
        lines.append(f"| {code} | {job['title']} | {states[first['state']]} | {states[review['state']]} "
                     f"| {sum(review['checks'].values())}/{len(review['checks'])} "
                     f"| {review['duration_s']:.3f} s | {links} |")
    return ("\n".join(lines)+"\n").encode("utf8")


def decode():
    import imageio_ffmpeg
    logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)
    videos = samples = 0
    for f in sorted(BASE.glob("film*/*/manifest.json")):
        meta = load(f)
        for name in meta["movies"]:
            stream = imageio_ffmpeg.read_frames(str(f.parent / name),
                         output_params=["-vf", "scale=160:90", "-vsync", "0"])
            info = next(stream)
            need(info["source_size"] == (meta["width"], meta["height"]) and
                 abs(info["fps"]-meta["fps"]) < 1e-3, str(f))
            count = 0
            for frame in stream:
                need(len(frame) == 160*90*3, "Incomplete decode " + str(f))
                count += 1
            need(count == meta["frames"], "Wrong frame count " + str(f))
            videos += 1
            samples += count
    print("decoded", videos, "movies", samples, "frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true", help="read every MP4 to EOF")
    parser.add_argument("--write", action="store_true", help="regenerate offline report and summary")
    parser.add_argument("--replay", action="store_true", help="verify controller and original judge at every step")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only-replay", nargs="+", type=Path, help="recheck specific campaign folders")
    args = parser.parse_args()
    if args.replay or args.only_replay:
        paths = [p for run in args.only_replay or sorted(BASE.glob("live[0-9][0-9]"))
                 for p in verify_backend(run)]
        with ProcessPoolExecutor(args.jobs) as pool:
            results = list(pool.map(verify_replay, paths))
        print("verified", len(results), "transcripts")
    if args.only_replay:
        return
    if args.decode:
        decode()
    data, summary = audit()
    print({k:v for k,v in summary.items() if k!="history"})
    blob = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    files = {"README.md":table(data), "index.html": PAGE.replace("{{REPORT}}",blob).encode("utf8"),
             "summary.json": (json.dumps(summary,indent=2,ensure_ascii=False)+"\n").encode("utf8")}
    for name, raw in files.items():
        if args.write:
            (BASE / name).write_bytes(raw)
        else:
            need((BASE / name).read_bytes()==raw, "Stale release file " + name)


if __name__ == "__main__":
    main()
