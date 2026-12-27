"""Reconstruct a complete handoff from recorded evidence, on CPU only.

No state stepping, simulator imports, policy process or new action selection.
The process judge consumes only physical observations. A second pass checks
the issued commands, the fault, the guard and the policy interface.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image

import baselines
import driver
import plant
import rolling
import verify
from evidence import HERE, MASS, SCHEMA, digest, need, plan, sources, write
from interface import ACTIONS, data, obs, read, sha, state_digest, wire


def manifest(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        need(not path.is_symlink(), "symlink in evidence")
        if path.is_file() and path not in (folder/"score.json", folder/"receipt.json"):
            result[path.relative_to(folder).as_posix()] = digest(path)
    return result


def media(folder):
    marks = set(range(0, 8294, 200)) | {980, 1100, 2860, 3880, 4080, 5580, 7160}
    need(np.array_equal(np.loadtxt(folder/"frame_ticks.txt"), np.arange(0,8294,20)), "video clock")
    rgbd = folder/"rgbd"
    need(read(rgbd/"camera.json") == read(HERE/"rig_data/camera.json"), "unexpected calibration")
    need(len(list(rgbd.glob("*.png"))) == 2*len(marks), "incomplete RGB-D")
    for t in sorted(marks):
        for kind in ("rgb", "depth"):
            with Image.open(rgbd/f"{t:05d}-{kind}.png") as image:
                need(image.format == "PNG" and image.size == (640,480), "camera resolution")
                a = np.asarray(image)
                if kind == "rgb":
                    need(a.shape == (480,640,3) and np.ptp(a) > 15, "blank RGB")
                else:
                    need(a.ndim == 2 and a.dtype.itemsize >= 2 and np.mean(a>0) > .25, "bad depth")
    movie = folder/"wide.mp4"
    probe = imageio_ffmpeg.read_frames(str(movie))
    try:
        header = next(probe)
        need(header["source_size"] == (1280,720) and header["fps"] == 25., "video dimensions/rate")
    finally:
        probe.close()
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
                             "-nostats", "-progress", "pipe:1", "-i", str(movie), "-map", "0:v:0",
                             "-fps_mode", "passthrough", "-f", "null", "-"],
                            capture_output=True, text=True, check=True)
    stats = dict(line.split("=",1) for line in result.stdout.splitlines() if "=" in line)
    need(not result.stderr.strip() and stats["progress"] == "end" and int(stats["frame"]) == 415
         and abs(float(stats["out_time_us"])/1e6 - 16.60) < .041, "missing or damaged video frames")
    return dict(frames=415, fps=25, duration_s=16.60, rgbd=len(marks), sha256=digest(movie))


def check_plant(d, meta, backend, config):
    kind = config["object"]
    for key in ("object", "scene"):
        need(meta[key] == backend[key] == config[key], key)
    need(meta["initial_y_offset_mm"] == backend["initial_y_offset_mm"] == config["y_mm"] and
         meta["initial_yaw_offset_deg"] == backend["initial_yaw_offset_deg"] == config["yaw_deg"],
         "initial position receipt")
    need(meta["dt"] == backend["physics_dt_s"] == .002 and
         meta["backend"] == backend["device"] == backend["dof_device"] == "cuda:0" and
         backend["gpu_dynamics"] and backend["pipeline"] and backend["broadphase"].lower()=="gpu",
         "GPU dynamics required")
    need(abs(meta["body"]["masses"][0][0]-MASS[kind]) < 1e-6, "mass")
    need(meta["force_sensor_paths"] == [f"/World/{a}/jaw{j}" for a in ("i10H","i5H") for j in (0,1)],
         "force sensor order")
    shapes = {"tactile_N":(8383,2,2), "normal_N":(8383,), "torque":(8383,3), "force":(8383,3),
              "receiver_cap_N":(8383,2), "demand":(8383,2,2,8)}
    for name,shape in shapes.items():
        need(d[name].shape == shape and np.isfinite(d[name]).all(), "bad "+name)
    need(np.all(d["tactile_N"] >= 0), "negative force norm")
    xy = d["xyz"][0,:2]
    need(np.max(abs(xy-[-.43396278,-.01912796+config["y_mm"]*.001])) < .00001, "initial XY")
    w,x,y,z = d["quat"][0].astype(float)
    yaw = np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    need(abs(yaw-19.15477-config["yaw_deg"]) < .002, "initial yaw")
    lever = rolling.LEVER_M if kind == "mic" else 0.
    need(meta["rolling_lever_m"] == lever, "rolling model")
    c = d["surface_contacts"]
    need(c.ndim == 2 and c.shape[1] == 10 and np.isfinite(c).all() and
         np.isin(c[:,0], d["tick"]).all() and np.isin(c[:,1], [0,1,2]).all() and
         np.all(c[:,8] >= 0), "invalid surface contacts")
    ix = c[:,0].astype(int)+89
    normal = np.bincount(ix, weights=abs(c[:,7])*c[:,8], minlength=8383)/.002
    need(np.allclose(normal,d["normal_N"],rtol=1e-6,atol=1e-8), "table reaction")
    for i,name in enumerate(("cart", "table_A", "table_B")):
        pair = "/Bench/"+name+"|/Item"
        touched = np.bincount(ix[c[:,1] == i], minlength=8383) > 0
        if touched.any() or pair in d["pairs"]:
            col = list(d["pairs"]).index(pair)
            need(np.array_equal(touched, d["touch"][:,col]), "surface contact bit mismatch")
    f,t,_ = rolling.wrench(np.c_[d["xyz"], d["quat"][:,[1,2,3,0]]],
                           np.c_[d["lin"], d["ang"]], normal,.002,lever)
    for name,pred in (("force",f),("torque",t)):
        need(not d[name][0].any() and np.allclose(d[name][1:],pred[:-1],rtol=1e-5,atol=1e-10), name)


def check_choice(folder, trial, k, d, i, row, seen):
    uid = row["request_id"]
    need(re.fullmatch("[a-f0-9]{24}",uid) and uid not in seen, "repeated request")
    seen.add(uid)
    state = state_digest(*(d[key][i] for key in
                           ("xyz","quat","lin","ang","q","v","target","rate","tactile_N")))
    need(row["tick"] == k and row["state"] == state and row["history"] == trial.lib.history, "decision state")
    cam = data(folder/"rgbd", k)
    msg = obs(trial.spec["object"], d["q"][i], d["v"][i], d["tactile_N"][i], trial.lib.history, cam, uid)
    raw = wire(msg)
    need((folder/(uid+".input")).read_bytes() == raw and sha(raw) == row["input_sha256"]
         and sha(cam[0]) == row["rgb_sha256"] and sha(cam[1]) == row["depth_sha256"], "unexpected input")
    packet = read(folder/(uid+".output"))
    reply = row["reply"]
    need(packet.get("response") == reply and packet.get("error") == row["error"] and
         0 < row["latency_ms"] < 270000 and 0 <= packet["wall_ms"] < 270000, "bad response")
    if row["error"]:
        need(reply is None, "response and error")
        trial.halt(k, "policy_error", "error")
    else:
        need(reply["request_id"] == uid and reply["action"] in ACTIONS
             and reply["evidence"]["input_sha256"] == sha(raw), "wrong reply identity")
        name = trial.spec["policy"]
        if name != "external":
            need(reply == baselines.answer(raw, name), "baseline response mismatch")
        problem = trial.lib.choose(reply["action"], k, cam, trial.guard)
        if problem:
            trial.halt(k, problem, "abort" if problem == "policy_abort" else "rejected")
    need(row["accepted"] == (trial.stop is None) and row["scheduled_end"] == trial.lib.stop
         and row["measurement"] == trial.lib.measurement, "command receipt")
    return dict(tick=k, action=reply["action"] if reply else "error",
                accepted=row["accepted"], id=uid, latency_ms=row["latency_ms"])


def review(folder):
    config = read(folder/"run.json")
    spec = config["trial"]
    expected = plan(config["object"], config["scene"], config["fault"], spec["policy"],
                    config["y_mm"], config["yaw_deg"])
    need(all(config[k] == v for k,v in expected.items()), "condition mismatch")
    need(config["sources"] == sources(), "capture code or assets changed")
    if spec["policy"] != "external":
        need(config["policy_sha256"] == digest(HERE/"baselines.py"), "baseline changed")
    meta = read(folder/"episode.json")
    need(meta["trial"] == spec and meta["case"] == spec["id"], "wrong trial")
    with np.load(folder/"physics.npz",allow_pickle=False) as archive:
        d = dict(archive)
    physical = verify.grade(d)
    check_plant(d, meta, read(folder/"backend.json"), config)
    rows = [json.loads(line) for line in (folder/"decision.jsonl").read_bytes().splitlines()]
    need(1 <= len(rows) <= 8 and len(rows) == meta["decisions"], "missing decisions")
    trial = driver.Trial(folder, spec)
    fault = plant.Disturbance(config)
    commands = []
    seen = set()
    for i,step in enumerate(d["tick"]):
        k = int(step)
        q,v = fault.step(k, trial)
        need(np.array_equal(d["demand"][i],np.asarray(fault.request)), f"unexpected demand {k}")
        need(np.array_equal(d["receiver_cap_N"][i],fault.cap(d["maxeff"][1,6:])), f"drive cap {k}")
        need(np.array_equal(q,d["target"][i]) and np.array_equal(v,d["rate"][i]), f"command {k}")
        if trial.stop is not None:
            continue
        issue = trial.guard.step(k,d["q"][i],d["v"][i],q,v,d["tactile_N"][i])
        if issue:
            trial.halt(k,issue,"interlock")
            continue
        if k == trial.lib.stop and k != 8293:
            need(len(commands)<len(rows), "decision record missing")
            commands.append(check_choice(folder, trial, k, d, i, rows[len(commands)], seen))
    need(len(commands)==len(rows)==len(list(folder.glob("*.input")))==len(list(folder.glob("*.output"))),
         "surplus or incomplete responses")
    trial.rows = rows
    need(all(meta[key] == value for key,value in trial.meta().items()), "interlock receipt")
    need(meta["fault_tick"] == fault.event, "inconsistent injection")
    success = bool(physical["success"] and not trial.reason and trial.stop is None)
    retried = trial.lib.retry_tick is not None
    if success and config["fault"] in ("miss","retry"):
        need(fault.event is not None and retried, "unverified recovery")
    cause = "delivered" if success else (trial.reason or next(iter(physical["violations"]),None)
            or next(("missing_"+k for k,v in physical["milestones"].items() if not v),"physical_failure"))
    return dict(schema=SCHEMA, valid=True, success=success, cause=cause,
                object=spec["object"], scene=spec["scene"], policy=spec["policy"],
                policy_recomputed=spec["policy"]!="external", status=trial.status,
                y_mm=config["y_mm"], yaw_deg=config["yaw_deg"], fault=config["fault"],
                settings=config["settings"], fault_tick=fault.event, retry_tick=trial.lib.retry_tick,
                recovery=bool(success and retried and fault.event is not None),
                end=meta["policy_end_tick"], events=trial.guard.events, prechecks=trial.prechecks,
                commands=commands, physical=physical, media=media(folder),
                physics_sha256=digest(folder/"physics.npz"))


def announce(score, pin):
    print("HANDOFF_SCORE", json.dumps({key:score[key] for key in
        ("valid","success","cause","policy","fault","fault_tick","retry_tick","recovery")}))
    print("RECEIPT_SHA256", pin)


def seal(folder):
    need(not (folder/"receipt.json").exists() and not (folder/"score.json").exists(),
         "already sealed or incomplete prior write; never replace an existing score")
    files = manifest(folder)
    score = review(folder)
    need(files == manifest(folder), "evidence changed during assessment")
    score_sha = write(folder/"score.json", score)
    pin = write(folder/"receipt.json", dict(schema=SCHEMA, files=files,
                score_sha256=score_sha, reviewer_sha256=digest(Path(__file__))))
    announce(score, pin)
    return score


def replay(folder, expected=None):
    path = folder/"receipt.json"
    pin = digest(path)
    if expected is not None:
        need(pin==expected.lower(), "receipt digest mismatch")
    proof = read(path)
    need(proof["schema"]==SCHEMA and proof["reviewer_sha256"]==digest(Path(__file__)), "reviewer changed")
    need(digest(folder/"score.json")==proof["score_sha256"], "score changed")
    need(manifest(folder)==proof["files"], "capture evidence changed")
    score = review(folder)
    need(score == read(folder/"score.json") and digest(path)==pin, "judgment mismatch")
    announce(score, pin)
    return score


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--seal", action="store_true", help="first assessment of a --capture-only trial")
    mode.add_argument("--expected-sha256", help="independently saved receipt digest")
    p.add_argument("--require-success", action="store_true", help="exit 2 on a valid failed trial")
    a = p.parse_args()
    folder = a.dir.resolve()
    scored = seal(folder) if a.seal else replay(folder, a.expected_sha256)
    if a.require_success and not scored["success"]:
        raise SystemExit(2)
