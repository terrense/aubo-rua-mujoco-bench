"""Local provenance audit for the MuJoCo D-line. No score or simulation calls.

Rows are post-step. A command committed at t can first move a joint at t+1.
'After feedback' is a timing and visibility test, not proof of model reasoning.
This sidecar never alters the published judge or a historical verdict.
"""
from .shared.belt import ACTORS, COLUMNS, GUARD_TICKS, Row, STALL_TICKS, STROKE, TRACK
from .shared.wire import require

BUTTON = {"press_start": 0, "press_stop": 1}
LOCAL_TICKS = 145 + 41 + 145 + 40  # conveyor._profile


def verify_authority(c, raw, out):
    """Audit policy commits, authorizations and physical drive edges independently."""
    if c["task"] not in ("D01", "D06"):
        return dict(applicable=False, valid=True, reason="not_a_belt_task")
    try:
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
    require(mode in ("rule", "masked", "open", "delegated", "default"), "mode")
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
        require(previous <= t <= a <= b <= n, "commit_clock")
        previous = b
        s = obs["sensors"]
        sent = mode != "open" or i == 0
        # The harness samples subsequent open-loop frames for diagnostics only.
        if sent:
            require(s["drive_enabled"] is bool(t and rows[t-1].drive) and
                    s["stall_alarm"] is bool(alarm and t >= alarm) and
                    s["optical_latched"] is bool(optical and t >= optical) and
                    s["protection"] is bool(guard and t >= guard), "public_cue")
            if t:
                r = rows[t-1]
                require(s["motion_stopped"] is (abs(r.belt_v) < .004) and
                        s["center_in_pick_window"] is (.253 < r.tray_x < .405), "public_motion")
            visible.append((t, s))
        req = h.get("request")
        if not req or req.get("op") != "act":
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
                               sample=t if sent else None, index=i))
    require(tuples("arm") == arms, "monitor_command")
    require(tuples("press_attempt") == [(p["start"], "agent", p["button"]) for p in manual],
            "press_command")

    # Each physical timestep belongs to at most one button motion. The automatic
    # profile is initiated pre-step and dispatches independently of client calls.
    motions = manual.copy()
    triggers = events("trigger")
    for e in triggers:
        t = e["tick"]
        require(control in ("default", "delegated") and e["actor"] == control and
                e["phase"] == "pre" and 0 < t < n, "trigger_permission")
        r = rows[t-1]
        on = max((x.tick for x in transitions if x.drive and x.tick <= t), default=0)
        require(r.drive and arms and arms[-1][0] < on, "trigger_without_prior_arm")
        require(not any(on <= p["start"] <= t and p["button"] for p in manual),
                "monitor_cancelled_by_manual_stop")
        flags = arms[-1][2]
        arrival = optical and t >= optical and .253 < round(r.tray_x, 6) < .405
        gate = ("optical" if flags["on_arrival"] and arrival else
                "alarm" if flags["on_stall"] and alarm and t >= alarm else None)
        require(gate and e["value"] == gate, "trigger_cue")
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
        decision = ("first_frame" if owner_name == "agent" and mode == "open" else owner_name)
        edges.append(dict(tick=r.tick, enabled=bool(r.drive), actor=owner_name, decision=decision,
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
        seen = next((t for t, s in visible if t >= miss and not s["drive_enabled"]
                     and (retry is None or (retry["sample"] is not None and t <= retry["sample"]))), None)
    effective = bool(retry and any(x["enabled"] and x["command_index"] == retry["index"] for x in edges))
    stop = next((x for x in edges if not x["enabled"]), None)
    sample = stop and stop["visible_sample"]
    alarm_seen = next((t for t, s in visible if s["stall_alarm"]), None)
    return dict(edges=edges, stop_actor=stop["actor"] if stop else None, protection=guard is not None,
                stop_decision=stop["decision"] if stop else None,
                guard_tick=guard, arms=[dict(tick=t, actor=a, flags=f) for t, a, f in arms],
                triggers=[dict(tick=e["tick"], actor=e["actor"], cue=e["value"]) for e in triggers],
                miss_tick=miss, miss_seen_tick=seen, retry_tick=retry and retry["start"],
                retry_after_feedback=bool(seen is not None and retry), retry_effective=effective,
                alarm_tick=alarm, alarm_seen_tick=alarm_seen, optical_tick=optical,
                stop_after_alarm=bool(sample is not None and alarm_seen and sample >= alarm_seen),
                stop_after_optical=bool(sample is not None and optical and sample >= optical))
