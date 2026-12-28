"""Private conveyor perturbations, downstream of the public skill dispatcher.

No policy selection, claim construction or grading lives here. Position and
speed are read back from PhysX, never integrated from the command.
"""
from math import isfinite
from unittest.mock import patch


def attach(s, fault, trigger, emit):
    if getattr(s, "code", None) not in ("D01", "D06"):
        return
    if fault not in ("normal", "short", "jam"):
        raise ValueError("unknown conveyor fault")
    if s.code != "D01" and fault != "normal":
        raise ValueError("historical D06 already has its own equipment schedule")
    if fault == "jam" and not (isfinite(trigger) and 0.05 <= trigger < .235):
        raise ValueError("jam displacement outside the monitored incoming lane")
    if hasattr(s, "_device_attached"):
        raise RuntimeError("duplicate device")
    s._device_attached = True
    original_tick, original_push = s.tick, s.push
    original_ray = s.camera_hits
    s.rim_visible = None
    s.rim_sample_tick = None

    def camera_hits(x):
        hit = original_ray(x)
        s.rim_sample_tick = s.ticks
        s.rim_visible = bool(hit)
        return hit

    s.camera_hits = camera_hits
    blocked = False
    stationary = 0
    peak = 0.
    active = None

    def frame():
        return dict(drive_enabled=bool(s.direction), travel_m=float(s.d.qpos[19]),
                    x_m=float(s.rack.TRAY + s.d.qpos[19]), v_m_s=float(s.d.qvel[19]),
                    target_m=float(s.d.ctrl[19]), rim_latched=bool(s.signal))

    emit(s.ticks, "conveyor_initial", frame())

    def tick():
        nonlocal blocked, stationary, peak
        before, rim = s.direction, s.signal
        if fault == "jam" and not blocked and before == 1 and (
                s.d.qpos[19] >= trigger - .0001 and abs(s.d.qvel[19]) < .004):
            # PhysX has already stopped at the physical travel limit. Keep
            # a small positive drive effort until a real stop-key transition.
            blocked = True
            emit(s.ticks, "feed_limited", frame())
        if blocked and before == 1:
            import mujoco as mj
            s.travel = trigger + .001
            s.d.ctrl[19] = s.travel
            mj.mj_step(s.m, s.d)  # replaced by Expert.step in the PhysX adapter
            s.ticks += 1
            s.sense()
        else:
            original_tick()
        if blocked and before and not s.direction:
            s.travel = float(s.d.qpos[19])
        if active is not None:
            peak = max(peak, float(s.d.qpos[20 + active]))
        if s.direction != before:
            emit(s.ticks, "drive_edge", dict(frame(), previous=int(before),
                 key=active, stroke_m=float(s.d.qpos[20+active]) if active is not None else None))
        if s.signal and not rim:
            emit(s.ticks, "optical_edge", frame())
        stationary = stationary + 1 if s.direction and abs(s.d.qvel[19]) < .004 else 0
        if stationary == 170:
            emit(s.ticks, "powered_stall", dict(frame(), duration_ticks=stationary))

    def push(index, short=False):
        nonlocal active, peak
        if short:
            raise ValueError("controller cannot select a hidden stroke")
        active, peak = index, 0.
        attempt = s.attempt[index] + 1
        emit(s.ticks, "press_attempt", dict(key=index, ordinal=attempt, **frame()))
        move = s.move

        def limited(i, pose, *args, **kwargs):
            x, y, z = s.spec["switches_xyz_m"][0]
            if (i == 0 and pose[0] == x and pose[1] == y and pose[2] < z):
                # Limit this actuator stroke, including the corresponding IK.
                # The finger extends below the TCP. Measure travel at the cap.
                pose = [x, y, z + .0024, *pose[3:]]
                emit(s.ticks, "stroke_limited", dict(key=index, tcp_z_m=pose[2]))
            return move(i, pose, *args, **kwargs)

        try:
            if fault == "short" and index == 0 and attempt == 1:
                with patch.object(s, "move", limited):
                    return original_push(index)
            return original_push(index)
        finally:
            emit(s.ticks, "press_end", dict(key=index, ordinal=attempt,
                 peak_m=peak, effective_count=int(s.presses[index]), **frame()))
            active = None

    s.tick, s.push = tick, push
