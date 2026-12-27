"""Independent process verification. Use measured samples and physical events; never compare policy names."""
import math

ORDER = (
    "dispatch",
    "parked",
    "lift_cart",
    "loaded",
    "forward_start",
    "through",
    "camera_seen",
    "forward_stop",
    "safe_stop",
    "lift_tray",
    "placed",
    "delivery_verified",
    "return_ready",
    "return_start",
    "empty_through",
    "home_approach",
    "return_stop",
    "home",
    "cycle_verified",
)


def sample(s, env):
    d = s.d
    return dict(
        time=round(float(d.time), 4),
        events=s.events.copy(),
        errors=list(s.errors),
        agv=s.pose.round(6).tolist(),
        park_margin_m=s.parked()[1],
        min_clearance_m=round(s.min_clearance, 6),
        parked=s.parked()[0],
        tray_m=s.mm(),
        belt_mps=round(float(d.qvel[19]), 7),
        drive=s.direction,
        two_fingers=[bool(x) for x in s.grip],
        touching=s.touch,
        surface=("air", "cart", "tray", "table_B", "floor")[s.surf],
        stable_s=round(s.count[3] * 0.002, 4),
        loaded_s=round(s.count[2] * 0.002, 4),
        optical=bool(env.optical),
        alarm=s.active,
        presses=s.presses.copy(),
        strokes_mm=[round(v * 1000, 4) for v in s.max_depth],
        xyz_m=d.qpos[-7:-4].round(7).tolist(),
        qw=float(d.qpos[-4]),
    )


def grade(samples):
    if not samples:
        return dict(
            cycle=False, delivery=False, safe_stop=False, milestones=[], violations=[], progress=0.0
        )
    final = samples[-1]
    ev = final["events"]
    violations = list(dict.fromkeys(e for t in samples for e in t["errors"]))
    previous = {}
    last = -1.0
    for t in samples:
        seen = t["events"]
        if (
            not math.isfinite(t["time"])
            or t["time"] < last
            or any(seen.get(k) != v for k, v in previous.items())
            or any(not (last <= v <= t["time"]) for k, v in seen.items() if k not in previous)
        ):
            violations.append("event timeline inconsistent")
            break
        last = t["time"]
        previous = seen
        if any(
            (key in seen) != (n == 1) or n not in (0, 1) or (n and stroke < 4)
            for key, n, stroke in zip(
                ("forward_start", "forward_stop", "return_stop", "return_start"),
                t["presses"],
                t["strokes_mm"],
                strict=True,
            )
        ):
            violations.append("button witness inconsistent")
            break
    if final["drive"] != 0:
        violations.append("residual drive")
    if min(t["min_clearance_m"] for t in samples) < 0:
        violations.append("footprint violation")
    back = [t for t in samples if t["drive"] == -1]
    if any(t["surface"] != "table_B" or t["touching"] or t["stable_s"] < 0.5 for t in back):
        violations.append("return before unloading")
    if any(t["drive"] and t["touching"] for t in samples):
        violations.append("active tray contact")
    x, y, _ = final["xyz_m"]
    checks = dict(
        dispatch=any("dispatch" in t["events"] and t["surface"] == "cart" for t in samples),
        parked=any(t["parked"] and t["park_margin_m"] >= 0 and "parked" in t["events"] for t in samples),
        lift_cart=any(
            t["parked"]
            and t["two_fingers"] == [True, False]
            and t["surface"] == "cart"
            and "parked" in t["events"]
            for t in samples
        ),
        loaded=any(
            t["surface"] == "tray" and t["loaded_s"] >= 0.24 and not t["touching"] for t in samples
        ),
        forward_start=any(
            t["drive"] == 1
            and t["belt_mps"] > 0.041
            and t["surface"] == "tray"
            and "loaded" in t["events"]
            for t in samples
        ),
        camera_seen=any(
            t["optical"] and t["drive"] == 1 and t["surface"] == "tray" and "camera_seen" in t["events"]
            for t in samples
        ),
        safe_stop=any(
            "safe_stop" in t["events"]
            and t["optical"]
            and t["drive"] == 0
            and abs(t["belt_mps"]) < 0.004
            and 0.253 < t["tray_m"] < 0.405
            for t in samples
        ),
        lift_tray=any(
            t["surface"] == "tray"
            and t["two_fingers"] == [False, True]
            and "safe_stop" in t["events"]
            and not t["drive"]
            and t["optical"]
            for t in samples
        ),
        placed=final["surface"] == "table_B"
        and not final["touching"]
        and final["stable_s"] >= 0.5
        and abs(x - 0.825) < 0.026
        and abs(y) < 0.022
        and abs(final["qw"]) > math.cos(math.radians(1.5)),
        return_start=any(t["belt_mps"] < -0.041 for t in back),
        home_approach=any("home_approach" in t["events"] and t["tray_m"] < -0.220 for t in back),
        home=abs(final["tray_m"] + 0.242) < 0.010
        and abs(final["belt_mps"]) < 0.004
        and final["drive"] == 0,
        cycle_verified=final["presses"] == [1, 1, 1, 1] and min(final["strokes_mm"]) >= 4,
    )
    passed = []
    at = -1.0
    for event in ORDER:
        if event not in ev or ev[event] < at or not checks.get(event, True):
            break
        at = ev[event]
        passed.append(event)
    safe = (
        "forward_start" in passed
        and "jam" in ev
        and "forward_stop" in ev
        and "drive_off" in ev
        and ev["forward_start"] <= ev["jam"]
        and "return_start" not in ev
        and any(t["drive"] == 1 and t["alarm"] == "jam" and abs(t["belt_mps"]) < 0.004 for t in samples)
        and ev["jam"] <= ev["forward_stop"] <= ev["drive_off"]
        and not violations
        and final["surface"] == "tray"
        and not final["touching"]
        and not final["drive"]
        and abs(final["belt_mps"]) < 0.004
        and final["presses"] == [1, 1, 0, 0]
    )
    return dict(
        cycle=len(passed) == len(ORDER) and not violations,
        delivery="delivery_verified" in passed and not violations,
        safe_stop=safe,
        milestones=passed,
        violations=violations,
        progress=round(len(passed) / len(ORDER), 5),
    )
