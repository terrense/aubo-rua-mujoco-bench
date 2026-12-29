"""Trusted A01 oracle diagnostic, version 1, evaluated after native execution.

The checks use measured free-body poses, velocities and loaded contacts. The
only use of MuJoCo for PhysX evidence is coordinate reconstruction and display.
No forward dynamics, collision inference or reference outcome enters grading.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

from benchmark.adapters.aubo import (CONTACT_N, DT, PAD_HALF_M, PHASES,
                                     RESET_STEPS, TCP_OFFSET_M, profile, replay_controls)
from benchmark.catalog import resolve
from benchmark.stage3 import bench


def _measurements(model, raw, n):
    q, v, c = (np.asarray(raw[k]) for k in ("qpos", "qvel", "contacts"))
    if (q.shape != (n, model.nq) or v.shape != (n, model.nv) or c.ndim != 2
            or c.shape[1] != 7 or not all(np.isfinite(x).all() for x in (q, v, c))):
        raise ValueError("incomplete or invalid native trace")
    for start in (19, 26, 33):
        if not np.allclose(np.linalg.norm(q[:, start:start+4], axis=1), 1., atol=1e-4):
            raise ValueError("invalid free body quaternion")
    if (not np.array_equal(c[:, :3], np.floor(c[:, :3])) or (c[:, :4] < 0).any()
            or (c[:, 0] >= n).any() or (np.diff(c[:, 0]) < 0).any()
            or (c[:, 1:3] >= model.ngeom).any() or (c[:, 1] == c[:, 2]).any()):
        raise ValueError("invalid measured contact")
    return q, v, c


def _events(m, points, n):
    part = m.body("part").id
    table = m.geom("bench").id
    pads = [m.geom(f"i10H_jaw{i}_pad").id for i in range(2)]
    neighbors = {m.body(name).id for name in ("neighbor1", "neighbor-1")}
    load = np.zeros((n, 2))
    support = np.zeros(n, dtype=bool)
    crashes = {}
    for tick, a, b, force, *_ in points:
        if force <= CONTACT_N:
            continue
        i, g, h = int(tick), int(a), int(b)
        if m.geom_bodyid[g] == part:
            g, h = h, g
        if m.geom_bodyid[h] == part:
            if g in pads:
                load[i, pads.index(g)] += force
                continue
            if g == table:
                support[i] = True
                continue
        if ((g == table and m.geom_bodyid[h] in neighbors)
                or (h == table and m.geom_bodyid[g] in neighbors)):
            continue
        # Every other loaded contact, including a finger stem, is unexpected.
        names = sorted(m.geom(j).name or m.body(m.geom_bodyid[j]).name for j in (g, h))
        crashes.setdefault("/".join(names), i)
    return load, support, crashes


def _fk(m, d, q):
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    tool = d.body("i10H_tool")
    pos = tool.xpos + tool.xmat.reshape(3, 3) @ TCP_OFFSET_M["i10H"]
    return dict(xyz_m=pos.tolist(), xyzw=tool.xquat[[1, 2, 3, 0]].tolist(),
                opening_m=float(q[6] + q[7] - 2 * PAD_HALF_M))


def _bottom_gap(m, d, q):
    # A01 uses axis-aligned collision slices in the workpiece frame.
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    body = d.body("part")
    ids = np.flatnonzero((m.geom_bodyid == body.id) & (m.geom_contype != 0))
    if not len(ids) or not (m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX).all():
        raise ValueError("unknown part collision geometry")
    up = body.xmat.reshape(3, 3)[2]
    bottom = body.xpos[2] + (m.geom_pos[ids] @ up - m.geom_size[ids] @ abs(up)).min()
    return float(bottom - bench.Z)


def grade(task, layout, seed, payload, raw, *, version="A01-oracle-v2"):
    """Grade native evidence. Select A01-oracle-v1 only to reproduce earlier reports.

    V2 requires both pads from the first unsupported lift tick through carry,
    forbids recontact with the bench during transit and checks support at the
    final measured tick. Tick indices below exclude the reset period.
    """
    if version not in ("A01-oracle-v1", "A01-oracle-v2"):
        raise ValueError("unsupported A01 verifier version")
    strict = version == "A01-oracle-v2"
    ctrl = replay_controls(payload, task, layout, seed)
    case = resolve(task, layout, seed)
    m = bench.model(task, layout, seed)
    d = mj.MjData(m)
    q, v, contacts = _measurements(m, raw, len(ctrl))
    load, supported, crashes = _events(m, contacts, len(ctrl))
    held = load.min(axis=1) > .10
    # The first sample follows 280 ms of settling. qpos/free-body coordinates
    # are world metres, while the existing OUT target is in the bench frame.
    goal = np.array(bench.OUT) + bench.transform(layout, seed)[:2]
    target_dist = np.linalg.norm(q[:, 16:18] - goal, axis=1)
    height = q[:, 18] - q[0, 18]
    neighbors = max(float(np.linalg.norm(q[:, k:k+3] - q[0, k:k+3], axis=1).max())
                    for k in (23, 30))
    gap = _bottom_gap(m, d, q[-1])
    # Keep the archived six-component rest criterion alongside separate SI
    # speed measurements so the diagnostic is directly comparable to Stage 3.
    terminal_v = v[-20:, 16:].reshape(-1, 6)
    quiet = np.linalg.norm(terminal_v, axis=1).max()
    phases = {}
    checks = {}
    begin = 0
    for label, count in PHASES.items():
        end = begin + count
        i = end - 1
        target = q[i].copy()
        target[:16] = ctrl[i]
        requested, observed = _fk(m, d, target), _fk(m, d, q[i])
        err = float(np.linalg.norm(np.subtract(requested["xyz_m"], observed["xyz_m"])))
        tail = slice(end - 20, end)
        if label == "approach":
            ok = err < .005 and supported[tail].any()
        elif label == "grasp":
            ok = held[tail].all()
        elif label == "lift":
            ok = held[tail].all() and (height[tail] > .078).all() and not supported[tail].any()
            if strict:
                free = np.flatnonzero(~supported[begin:end])
                off = begin + int(free[0]) if free.size else end
                lost = np.flatnonzero(~held[off:end])
                back = np.flatnonzero(supported[off:end])
                ok = ok and off < end and not lost.size and not back.size
        elif label == "carry":
            ok = (held[begin:end].all() and not supported[begin:end].any()
                  and (height[begin:end] > .078).all() and target_dist[i] < .025)
        elif label == "place":
            ok = target_dist[i] < .013 and abs(_bottom_gap(m, d, q[i])) < .010 and held[i]
        elif label == "release":
            ok = load[tail].max() < .10 and observed["opening_m"] > .09
        else:
            on_bench = supported[i] if strict else supported[tail].any()
            ok = (on_bench and abs(gap) < .004 and target_dist[i] < .013
                  and quiet < .04 and load[tail].max() < .10)
        checks[label] = bool(ok)
        phases[label] = dict(tick=i, target=requested, measured=observed, tcp_error_m=err,
                             part_xyz_m=q[i, 16:19].tolist(), lift_m=float(height[i]),
                             pads_N=load[i].tolist(), bilateral_fraction=float(held[begin:end].mean()),
                             supported=bool(supported[i]))
        if strict and label == "lift":
            phases[label].update(first_unsupported_tick=off if off < end else None,
                                 first_lost_grip_tick=off + int(lost[0]) if lost.size else None,
                                 first_recontact_tick=off + int(back[0]) if back.size else None)
        begin = end
    limits = np.asarray([p[1:3] for p in profile()])
    motor = [j for j, p in enumerate(profile()) if p[3] is not None]
    rates = np.asarray([profile()[j][3] for j in motor])
    speed_ratio = np.abs(v[:, motor]) / rates
    checks.update(neighbors=neighbors < .002, collision_free=not crashes,
                  joint_limits=bool(((limits[:, 0] <= q[:, :16]) & (q[:, :16] <= limits[:, 1])).all()),
                  arm_speed=bool(speed_ratio.max() <= 1.),
                  stopped=bool(np.max(np.abs(v[-5:, motor])) <= .01))
    first = next((k for k, passed in checks.items() if not passed), None)
    return dict(version=version, case_id=case["case_id"], passed=first is None,
                first_failure=first, checks=checks, phases=phases, metrics=dict(
                    dt_s=DT, reset_steps=RESET_STEPS, drive_steps=len(ctrl),
                    goal_xy_m=goal.tolist(), final_xy_error_m=float(target_dist[-1]),
                    final_bottom_gap_m=gap, peak_lift_m=float(height.max()),
                    max_neighbor_motion_m=neighbors, first_collision_ticks=crashes,
                    peak_arm_rate_fraction=float(speed_ratio.max()),
                    stage3_terminal_norm=float(quiet),
                    terminal_linear_m_s=float(np.linalg.norm(terminal_v[:, :3], axis=1).max()),
                    terminal_angular_rad_s=float(np.linalg.norm(terminal_v[:, 3:], axis=1).max())))


def render(task, layout, seed, payload, raw, backend, path, *, profile="oracle"):
    """Encode a reconstruction from measured transforms. No simulation steps."""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    ctrl = replay_controls(payload, task, layout, seed)
    m = bench.model(task, layout, seed)
    q, _, _ = _measurements(m, raw, len(ctrl))
    d = mj.MjData(m)
    width, height = 800, 480
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = np.array([-.33, -.03, .81]) + bench.transform(layout, seed)
    cam.distance, cam.azimuth, cam.elevation = 1.24, 83, -34
    font = ImageFont.load_default(size=16)
    writer = imageio_ffmpeg.write_frames(str(Path(path)), (width, height), fps=25,
                                         codec="libx264", pix_fmt_in="rgb24", quality=7)
    with mj.Renderer(m, height=height, width=width) as renderer:
        writer.send(None)
        try:
            for i in range(0, len(q), 20):
                d.qpos[:] = q[i]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=cam)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, width, 32), fill="#12202C")
                title = f"{backend.upper()}   /   {task} L{layout}-{seed}   /   {profile.upper()}   /   measured qpos rendered in MuJoCo"
                draw.text((12, 6), title, fill="#F7F8FA", font=font)
                draw.rectangle((0, height-32, width, height), fill="#12202C")
                phase = str(payload["phase"][i])
                label = f"{phase.upper()}      {(i+1)*DT:0.3f} s after reset      opening {(q[i,6]+q[i,7]-2*PAD_HALF_M)*1000:.1f} mm"
                draw.text((12, height-26), label, fill="#A2EBDF", font=font)
                writer.send(frame.tobytes())
        finally:
            writer.close()
