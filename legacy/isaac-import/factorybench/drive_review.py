"""CPU verification of saved PhysX drive targets and external rolling torques.

This checks the commands and the SI quantities that produced them. The tape
does not contain measured motor effort or solver substep velocities. Sampled
work uses the velocity available at command time, not the post-step velocity.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import DT
from .compile import build
from .reference import canonical_sha


def _check(condition, text):
    if not condition:
        raise ValueError(text)


def _same(actual, expected, text):
    if not np.array_equal(actual, expected):
        index = np.argwhere(actual != expected)[0].tolist()
        raise ValueError(f"{text} mismatch at index {index}")


def _drives(scene, u, drives):
    motors = sorted((j for b in scene["bodies"] for j in b["joints"]
                     if j["motor"] is not None), key=lambda j: j["motor"])
    width = len(motors)
    _check(u.shape[1] == width and all(
        j["q_index"] == j["motor"] == i and j["kp"] > 0 for i, j in enumerate(motors)),
        "invalid source actuator layout")
    lead = np.array([j["kd"] / j["kp"] for j in motors])
    line = scene["code"][0] in "CD"
    if line:
        _check(width == 20 and motors[19]["name"] == "belt_x", "invalid belt drive")
        lead[19] = 0.
    # Check every edge of the recurrence, anchored at the paired initial
    # pose. Both position and speed must agree exactly, including frame 0.
    pos = drives[:, 0, :width]
    previous = np.vstack((scene["qpos"][:width], pos[:-1]))
    speed = (u - previous) / (DT + lead)
    _same(pos, u - lead * speed, "drive position")
    if line:
        speed[:, 19] = 0.  # carrier has only a position command
    _same(drives[:, 1, :width], speed, "drive speed")
    _check(not drives[:, :, width:].any(), "command on a passive or unused channel")


def _support(scene, n, contacts, detail, payload, historical):
    # Read recorded geom identities exactly as classified in this batch.
    # Re-running the latest jaw attribution on older transcripts is invalid.
    pairs = [(b["id"], g) for b in scene["bodies"] for g in b["geoms"]]
    ids = contacts[:, :3]
    _check((ids == np.floor(ids)).all() and (ids >= 0).all()
           and (ids[:, 1:] < len(pairs)).all() and (ids[:, 0] < n).all()
           and (np.diff(ids[:, 0]) >= 0).all() and (contacts[:, 3] >= 0).all(),
           "invalid contact rows")
    step, a, b = ids.astype(np.intp).T
    owner = np.array([i for i, _ in pairs])
    _same(detail[:, 4], owner[a], "sensor body")
    _same(detail[:, 5], np.where(owner[b] == 0, -b-1, owner[b]), "filter body")
    _check((owner[a] != owner[b]).all() and (owner[a] > 0).all()
           and (np.abs(np.linalg.norm(detail[:, :3], axis=1) - 1.) < 1e-5).all(),
           "invalid contact owner or normal")
    if payload is None:
        return None, 0
    pid = payload["id"]
    other = np.where(owner[a] == pid, b, a)
    touches = (owner[a] == pid) | (owner[b] == pid)
    supports = np.array([g["name"] in ("cart", "tray", "table_A", "table_B")
                         for _, g in pairs])
    pads = np.array([g["name"].endswith("_pad") for _, g in pairs])
    vertical = np.abs(detail[:, 2])
    good = touches & supports[other] & (vertical > .94)
    load = np.bincount(step[good], weights=contacts[good, 3]*vertical[good],
                       minlength=n).astype(float)
    held = np.zeros(n, dtype=bool)
    held[step[touches & pads[other]]] = True
    overlap = int(np.count_nonzero(held & (load > 0.)))
    if not historical:
        load[held] = 0.
    return load, overlap


def _omega(q, v, omega):
    # PhysX exports world angular velocity and xyzw pose as float32. Our
    # archived free joint is wxyz with body-frame angular velocity. In the
    # Isaac 5.1 host the first cross product is float32, then scaled in f64.
    _same(omega, omega.astype(np.float32), "GPU angular velocity precision")
    _same(q, q.astype(np.float32), "GPU quaternion precision")
    _check((np.abs(np.linalg.norm(q, axis=1) - 1.) < 1e-5).all(),
           "invalid payload orientation")
    w, x, y, z = q.astype(np.float32).T
    a, b, c = omega.astype(np.float32).T
    f, g, h = 2. * np.array([y*c-z*b, z*a-x*c, x*b-y*a], dtype=np.float64)
    local = np.column_stack((a-w*f+y*h-z*g, b-w*g+z*f-x*h, c-w*h+x*g-y*f))
    _same(v, local, "body-frame angular velocity")


def _roll(payload, load, roll, q, v):
    if payload is None:
        _check(roll.shape == (0,), "unexpected rolling torque samples")
        return dict(roll_steps=0, torque_peak_Nm=0., sampled_work_J=0.)
    _check(roll.shape == (len(q), 7), "missing rolling torque samples")
    _check(len(payload["joints"]) == 1 and payload["joints"][0]["kind"] == "free"
           and payload["joints"][0]["q_index"] == q.shape[1] - 7, "payload free joint")
    _same(roll[:, 0], load, "support load")
    omega = roll[:, 4:]
    _omega(q[:, -4:], v[:, -3:], omega)
    torque = roll[:, 1:4]
    _check(not torque[0].any() and not torque[:, 2].any(), "initial or yaw torque")
    inertia = min(payload["inertia"])
    _check(inertia > 0., "invalid principal inertia")
    # Torque for interval k uses the state *after* interval k-1. A final
    # measured sample must not be wrapped around or applied to itself.
    previous = omega[:-1, :2]
    speed = np.linalg.norm(previous, axis=1)
    cap = .0025 * load[:-1]
    damping = .5 * inertia / DT
    gain = np.minimum(cap / np.maximum(speed, 1.e-12), damping)
    command = torque[1:, :2]
    _same(command, -previous * gain[:, None], "delayed rolling torque")
    norm = np.linalg.norm(command, axis=1)
    _check((norm <= np.minimum(cap, damping*speed) + 1e-15).all(),
           "rolling force or angular momentum bound")
    # The tape contains the host request. The actual CUDA command is rounded
    # to float32. Allow only that known cast error in the norm bound.
    sent = command.astype(np.float32).astype(float)
    sent_norm = np.linalg.norm(sent, axis=1)
    rounding = np.linalg.norm(sent - command, axis=1)
    _check((sent_norm <= np.minimum(cap, damping*speed) + rounding + 1e-15).all()
           and (sent * previous <= 0.).all(), "CUDA torque bound or direction")
    sampled = DT * (sent * previous).sum(axis=1)
    trap = .5 * DT * (sent * (previous + omega[1:, :2])).sum(axis=1)
    return dict(roll_steps=len(roll), torque_peak_Nm=float(sent_norm.max(initial=0.)),
                torque_nonzero_steps=int(np.count_nonzero(sent_norm)),
                max_support_N=float(load.max()), sampled_work_J=float(sampled.sum()),
                trapezoid_work_J=float(trap.sum()), positive_trapezoid_steps=int((trap > 0).sum()))


def verify(folder):
    """Verify one work-order folder. Return JSON-ready diagnostics or raise."""
    folder = Path(folder)
    backend = json.loads((folder.parent / "backend.json").read_bytes())
    info = json.loads((folder / "input.json").read_bytes())
    expert = json.loads((folder / "expert.json").read_bytes())
    end = json.loads((folder / "end.json").read_bytes())
    key = expert["code"], expert["layout"], expert["seed"]
    scene, _ = build(key)
    _check(scene["case_id"] == info["case_id"] == expert["case_id"]
           and scene["record_sha256"] == expert["record_sha256"]
           and canonical_sha(scene) == info["sha256"] and key[0] in backend["tasks"]
           and info["shape"] == backend["shape"] and backend["dt_s"] == expert["dt"] == DT,
           "scene, case or timestep mismatch")
    # Historical runs 03 and 04 predate step-start attribution. They enabled
    # the external torque only on 018, including simultaneous pad support.
    historical = "contacts_at" not in backend
    _check((historical and folder.parent.name in ("live03", "live04"))
           or backend.get("contacts_at") == "step_start", "unknown drive profile")
    bodies = scene["bodies"]
    payload = next((b for b in bodies if b["name"] == "payload"), None)
    mic = (payload is not None and .06199 < payload["mass"] < .06201
           and len(payload["geoms"]) == 14
           and sum(any(g["mask"]) for g in payload["geoms"]) == 13)
    if not mic and (historical or not (key[0][0] in "CD" or key[0] == "B02")):
        payload = None
    with np.load(folder / "physics.npz", allow_pickle=False) as z:
        q, v, u, drives, roll, contacts, detail = (
            z[k] for k in ("q", "v", "ctrl", "drives", "roll", "contacts", "detail"))
    n, nq = len(q), len(scene["qpos"])
    nv = nq - sum(j["kind"] == "free" for b in bodies for j in b["joints"])
    _check(all(a.dtype == np.dtype("<f8") and np.isfinite(a).all()
               for a in (q, v, u, drives, roll, contacts, detail)), "invalid tape array")
    _check(n == end["steps"] == expert["steps"] and n > 0 and q.shape == (n, nq)
           and v.shape == (n, nv) and u.ndim == 2 and len(u) == n
           and drives.shape == (n, 2, 24) and contacts.shape == (end["contacts"], 7)
           and len(contacts) == expert["points"] and detail.shape == (len(contacts), 6),
           "invalid tape shape or counts")
    _drives(scene, u, drives)
    load, overlap = _support(scene, n, contacts, detail, payload, historical)
    result = _roll(payload, load, roll, q, v)
    return dict(case_id=scene["case_id"], steps=n, drive_channels=u.shape[1],
                historical=historical, simultaneous_pad_support_steps=overlap, **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    for path in cli.parse_args().folders:
        cases = [path] if (path / "input.json").exists() else sorted(
            p.parent for p in path.glob("*/input.json"))
        _check(cases, f"no work orders in {path}")
        for case in cases:
            print(json.dumps(verify(case), allow_nan=False), flush=True)
