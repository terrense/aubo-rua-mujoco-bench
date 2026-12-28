"""Private sensor-track adjudication. Never import this module in a client.

The physical pass conditions come unmodified from runner.grade / shared.belt.
This independent audit builds on the paired motion provenance checks but verifies
delayed sensor frames and fast-control authorization against the actual bus.
The alarm deadline still starts at the underlying physical event. Observation
times describe availability of a cue, never evidence of an agent's intentions.
"""
from .runner import grade as physical_grade
from .sensor_device import validate_frame
from .shared import public
from .authority import BUTTON, LOCAL_TICKS
from .shared.belt import ACTORS, COLUMNS, GUARD_TICKS, Row, STALL_TICKS, STROKE, TRACK
from .shared.wire import encode, require


def _bus(raw, rows, control):
    # One cycle delay, 100 Hz sampling. No private panel flags are accepted as
    # measurements. Contact forces and quantized FK are checked by full replay.
    trace = raw["sensors"]
    require(len(trace) == len(rows) // 5 + 1, "sensor_coverage")
    eye = jam = False
    slow = steady = 0
    frames = []
    for i, (t, s) in enumerate(trace):
        require(type(t) is int and t == i * 5, "sensor_time")
        validate_frame(s)
        require(all(s[k] % 5 == 0 for k in ("left_x_mm", "left_z_mm", "right_x_mm", "right_z_mm")),
                "wrist_quantization")
        frames.append(s)
        if i <= 1:
            require(all(v is (k == "monitor_lamp" and control == "default")
                        for k, v in s.items() if isinstance(v, bool)), "initial_lamps")
            require(s["travel_mm"] == s["speed_mm_s"] == s["steady_ms"] == 0 and
                    s == frames[0], "initial_encoders")
            continue
        r = rows[t - 6]
        require(s["drive_relay"] is bool(r.drive) and s["safety_trip"] is bool(r.protected)
                and s["lock_lamp"] is bool(r.lockout), "relay_mismatch")
        require(s["travel_mm"] == round((r.tray_x + .242) * 1000)
                and s["speed_mm_s"] == round(r.belt_v * 1000), "encoder_mismatch")
        eye |= bool(r.drive and r.rim == 1)
        stopped = abs(s["speed_mm_s"]) <= 3
        slow = slow + 1 if r.drive and stopped else 0
        jam |= slow >= 32
        steady = min(2000, steady + 10) if s["tray_pad"] and stopped else 0
        require(s["steady_ms"] == steady, "steady_duration")
        require(s["photoeye"] is eye and s["stall_lamp"] is jam, "sampled_cue")
    return frames


def _check_monitor(n, frames, arms, manual, triggers):
    # A pre-step at t consumes the last *published* reading. A manual press
    # accepted at that tick cancels the pending local action before any step.
    stops = {p["start"] for p in manual if p["button"] == 1}
    pending = {t: flags for t, _, flags in arms}
    require(len(pending) == len(arms), "duplicate_arm")
    expected = []
    flags = None
    busy_until = -1
    for t in range(n):
        # A reading captured after step t is visible at t + 5. Commands
        # subsequently committed at t cannot alter that captured sample.
        if t and t % 5 == 0 and t + 5 <= n:
            seen = frames[t // 5 + 1]
            require(seen["monitor_lamp"] is bool(flags) and seen["motor_busy"] is (t <= busy_until),
                    "controller_telemetry")
        if t in pending:
            require(flags is None, "rearm_without_disarm")
            flags = pending[t]
        if t in stops:
            flags = None
        if not flags:
            continue
        s = frames[t // 5]
        if not s["drive_relay"]:
            continue
        arrival = flags["on_arrival"] and s["photoeye"] and s["travel_mm"] >= 500
        stall = flags["on_stall"] and s["stall_lamp"]
        if arrival or stall:
            expected.append((t, "optical" if arrival else "alarm"))
            busy_until = t + LOCAL_TICKS
            flags = None
    require([(e["tick"], e["value"]) for e in triggers] == expected, "trigger_cue_or_time")


def verify_authority(c, raw, out):
    """Audit policy commits, authorizations and physical drive edges independently."""
    try:
        require(c["task"] == "D01" and c["variant"] in ("normal", "miss", "jam"), "unsupported_case")
        return dict(applicable=True, valid=True, reason="ok", **_verify(c, raw, out))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        return dict(applicable=True, valid=False, reason=str(exc) or type(exc).__name__)


def _verify(c, raw, out):
    require(raw["columns"] == COLUMNS and raw["track"] == TRACK, "unknown_channels")
    rows = [Row(*x) for x in raw["rows"]]
    n = len(rows)
    require(n == raw["tick"] == out["end_tick"], "physical_clock")
    mode = c["mode"]
    control = c["control"]
    require(mode in ("rule", "delegated", "default"), "mode")
    frames = _bus(raw, rows, control)
    interface = public.interface(c, mode)
    require(control == (mode if mode in ("delegated", "default") else "manual"), "control_permissions")

    def events(kind):
        return [e for e in raw["events"] if e["kind"] == kind]

    def tuples(kind):
        return [(e["tick"], e["actor"], e["value"]) for e in events(kind)]

    # Reconstruct latched cues and transitions before consulting actor labels.
    optical = alarm = guard = None
    drive = stalled = 0
    transitions = []
    for k, r in enumerate(rows, 1):
        require(r.tick == k and r.drive in (0, 1), "time_or_drive")
        if optical is None and r.drive and r.rim == 1:
            optical = k
        stalled = stalled + 1 if r.drive and r.surf == 2 and abs(r.belt_v) < .004 else 0
        if stalled >= STALL_TICKS and alarm is None:
            alarm = k
        require(r.alarm == int(alarm is not None), "alarm_evidence")
        if guard is None and r.protected:
            guard = k
            require(drive and not r.drive and
                    (r.tray_x >= .390 or (alarm and k - alarm >= GUARD_TICKS)), "protective_stop")
        require(r.protected == int(guard is not None), "guard_latch")
        if r.drive != drive:
            transitions.append(r)
            drive = r.drive
    require(tuples("alarm") == ([(alarm, "sensor", True)] if alarm else []), "alarm_event")
    require([(e["tick"], e["actor"]) for e in events("takeover")] ==
            ([(guard, "protection")] if guard else []), "takeover_event")

    arms = [(0, "default", dict(on_arrival=True, on_stall=True))] if control == "default" else []
    manual = []
    visible = []
    steps = list(out["history"])
    terminal = out.get("terminal_attempt")
    if terminal:
        steps.append(terminal)
    previous = 0
    for i, h in enumerate(steps):
        a, b = h["tick"], h["end_tick"]
        obs = h["obs"]
        t = obs["sample_tick"]
        require(all(type(v) is int for v in (t, a, b)) and previous == t <= a <= b <= n,
                "commit_clock")
        previous = b
        s = obs["sensors"]
        validate_frame(s)
        expected = dict(**interface, obs_seq=i, remaining=c["budget"]-i, sample_tick=t, delivery_tick=t,
                        sensors=frames[t // 5])
        require(encode(obs) == encode(expected), "observation_not_on_bus")
        visible.append((t, s))
        req = h.get("request")
        if req is None:
            require(h is terminal, "missing_request")
            continue
        public.validate(req, obs)
        reply = h.get("reply")
        if h is not terminal:
            require(reply in ({"status": "completed"},
                              {"status": "blocked", "error": "action_unavailable"}), "receipt_schema")
        if req["op"] != "act":
            continue
        skill = req["skill"]
        completed = h.get("reply", {}).get("status") == "completed"
        if skill == "arm_monitor":
            require(control == "delegated", "monitor_permission")
            args = req["args"]
            require(set(args) == {"on_stall", "on_arrival"} and all(type(v) is bool for v in args.values()),
                    "monitor_arguments")
            if completed:
                require(a == b and not (a and rows[a-1].drive), "monitor_commit")
                arms.append((a, "agent", args))
        if skill in BUTTON and (b > a or completed):
            manual.append(dict(start=a, end=b, actor="agent", button=BUTTON[skill],
                               sample=t, index=i))
    require(tuples("arm") == arms, "monitor_command")
    require(tuples("press_attempt") == [(p["start"], "agent", p["button"]) for p in manual],
            "press_command")

    # Each physical timestep belongs to at most one button motion. The automatic
    # profile is initiated pre-step and dispatches independently of client calls.
    motions = manual.copy()
    triggers = events("trigger")
    _check_monitor(n, frames, arms, manual, triggers)
    for e in triggers:
        t = e["tick"]
        require(control in ("default", "delegated") and e["actor"] == control and
                e["phase"] == "pre" and 0 < t < n, "trigger_permission")
        r = rows[t-1]
        on = max((x.tick for x in transitions if x.drive and x.tick <= t), default=0)
        require(r.drive and any(a < on for a, _, _ in arms), "trigger_without_prior_arm")
        require(not any(on <= p["start"] <= t and p["button"] for p in manual),
                "monitor_cancelled_by_manual_stop")
        motions.append(dict(start=t, end=min(t + LOCAL_TICKS, n), actor=control,
                            button=1, sample=None, index=None))
    require(len(triggers) <= len(arms), "reused_authority")
    # _trigger writes a finished local attempt only on the *next* pre-step.
    logged = sorted((x["start"], x["end"], x["button"], x["actor"]) for x in raw["attempts"])
    expected = sorted((p["start"], p["end"], p["button"], p["actor"]) for p in motions
                      if p["actor"] == "agent" or p["start"] + LOCAL_TICKS < n)
    require(logged == expected, "attempt_interval")
    owner = [None] * (n + 1)
    for p in motions:
        for k in range(p["start"] + 1, p["end"] + 1):
            require(owner[k] is None, "overlap")
            owner[k] = p
    for r in rows:
        p = owner[r.tick]
        actor = "protection" if r.protected else p["actor"] if p else "none"
        require(r.actor == ACTORS.index(actor), "actor_interval")

    edges = []
    for r in transitions:
        p = owner[r.tick]
        if r.protected:
            require(r.tick == guard and not r.drive, "guard_edge")
            p = None
        else:
            button = 0 if r.drive else 1
            require(p and p["button"] == button and (r.caps & (1 << button)) and
                    (r.right_m if button else r.left_m) >= STROKE, "contact_and_command")
        owner_name = ACTORS[r.actor]
        edges.append(dict(tick=r.tick, enabled=bool(r.drive), actor=owner_name, decision=owner_name,
                          command_index=p and p["index"], motion_start=p and p["start"],
                          visible_sample=p and p["sample"]))
    require(tuples("drive_edge") == [(x["tick"], x["actor"], int(x["enabled"])) for x in edges],
            "drive_edge_event")

    miss = seen = retry = None
    for p in manual:
        if p["button"] or p["end"] <= p["start"]:
            continue
        if miss is not None:
            retry = p
            break
        part = rows[p["start"]:p["end"]]
        z = [r.left_z for r in part]
        if (all(not r.drive and r.left_m < STROKE for r in part) and max(z) - min(z) > .06
                and min(z) < raw["key0_z"] + .215 and z[-1] > raw["key0_z"] + .255):
            miss = p["end"]
    if miss is not None:
        seen = next((t for t, s in visible if t >= miss and not s["drive_relay"]
                     and (retry is None or (retry["sample"] is not None and t <= retry["sample"]))), None)
    effective = bool(retry and any(x["enabled"] and x["command_index"] == retry["index"] for x in edges))
    stop = next((x for x in edges if not x["enabled"]), None)
    sample = stop and stop["visible_sample"]
    alarm_seen = next((t for t, s in visible if s["stall_lamp"]), None)
    optical_seen = next((t for t, s in visible if s["photoeye"]), None)
    return dict(edges=edges, stop_actor=stop["actor"] if stop else None, protection=guard is not None,
                stop_decision=stop["decision"] if stop else None,
                guard_tick=guard, arms=[dict(tick=t, actor=a, flags=f) for t, a, f in arms],
                triggers=[dict(tick=e["tick"], actor=e["actor"], cue=e["value"]) for e in triggers],
                miss_tick=miss, miss_seen_tick=seen, retry_tick=retry and retry["start"],
                retry_after_feedback=bool(seen is not None and retry), retry_effective=effective,
                alarm_tick=alarm, alarm_seen_tick=alarm_seen, optical_tick=optical, optical_seen_tick=optical_seen,
                stop_after_alarm=bool(sample is not None and alarm_seen and sample >= alarm_seen),
                stop_after_optical=bool(sample is not None and optical_seen and sample >= optical_seen))


authority = verify_authority


def grade(case, raw, out):
    """Out-of-band judge. A missing or inconsistent witness can never pass."""
    auth = verify_authority(case, raw, out)
    try:
        verdict = physical_grade(case, raw, out)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        return dict(passed=False, valid=False, checks={"evidence": False}, reason="invalid_physical_record",
                    authority_valid=False, authority_reason=type(exc).__name__)
    verdict["authority_valid"] = auth["valid"]
    verdict["authority_reason"] = auth["reason"]
    verdict["checks"]["sensor_provenance"] = auth["valid"]
    if not auth["valid"]:
        verdict.update(valid=False, passed=False, reason="sensor_provenance",
                       delivered=False, isolated=False, recovered=False)
    return verdict
