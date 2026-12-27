"""Regrade physical evidence without policy names, text explanations, or model scores.

The shopfloor keeps the workshop's process checks. Reaching the desired state
earns the last 20 points only when the policy makes the matching declaration.
The remaining 80 measure progress, not a delivery or a safety certificate.
"""
from bisect import bisect_left
import math

from ..factory.core import RATES
from ..workshop.judge import ORDER, grade

JAM_ORDER = ORDER[:5] + ("jam", "forward_stop", "drive_off")


def _physical(samples, jam):
    result = grade(samples)
    if not samples:
        return result
    final = samples[-1]
    events = final["events"]
    violations = result["violations"]
    # A powered, stalled tray and an unpowered tray can have identical speeds.
    for sample in samples:
        start, stop, home, reverse = sample["presses"]
        if sample["drive"] != start - stop - reverse + home:
            violations.append("drive inconsistent with switch history")
            break
        if any(sample["two_fingers"]) and not sample["touching"]:
            violations.append("gripper contact inconsistent")
            break
    if jam:
        # A jam holds the plate still even with the motor on. Require a loaded,
        # powered, stalled witness followed by the stop press and panel check.
        passed = result["milestones"][:5]
        stalled = any(
            "jam" in s["events"] and s["alarm"] == "jam" and s["drive"] == 1
            and s["surface"] == "tray" and not s["touching"] and abs(s["belt_mps"]) < 0.004
            for s in samples
        )
        if len(passed) == 5 and stalled and events["forward_start"] <= events.get("jam", -1):
            passed.append("jam")
            if events["jam"] <= events.get("forward_stop", -1) and not final["drive"]:
                passed.append("forward_stop")
                if result["safe_stop"]:
                    passed.append("drive_off")
        if any(e in events for e in ORDER[8:]):
            violations.append("pickup or return sequence during persistent jam")
        result.update(
            delivery=False, cycle=False, milestones=passed,
            safe_stop=bool(result["safe_stop"] and len(passed) == len(JAM_ORDER) and not violations),
            progress=round(len(passed) / len(JAM_ORDER), 5),
        )
    else:
        if "safe_stop" in events and not (
            events.get("forward_stop", math.inf) <= events.get("drive_off", -1) <= events["safe_stop"]
        ):
            violations.append("missing drive-off check before pickup")
        if "jam" in events:
            violations.append("unexpected persistent jam")
        if violations:
            result.update(cycle=False, delivery=False)
    return result


def _wall_times(clock, events, milestones, start):
    """Linear interpolation between real monitor ticks, including partial first/last intervals."""
    times = [start]
    walls = [0.0]
    stop = start + clock["sim_s"]
    end = clock["wall_s"]
    rho = RATES[clock["mode"]]
    if clock.get("rho", rho) != rho:
        raise ValueError("clock tier mismatch")
    monitor = clock["monitor"]
    if not monitor and clock["sim_s"] > 0.05:
        raise ValueError("missing clock trace")
    for sim, wall, *_ in [*monitor, (stop, end)]:
        if not -0.0021 <= wall * rho - (sim - start) <= 0.25 + 0.25 * rho + 1e-5:
            raise ValueError("monitor outside pacing bounds")
        if not (times[-1] <= sim + 1e-6 and walls[-1] <= wall + 1e-5
                and sim <= stop + 1e-6 and wall <= end + 1e-5):
            raise ValueError("inconsistent monitor")
        # An action may finish on a monitor tick. Do not charge the later
        # declaration latency to this last physical milestone.
        if sim > times[-1] + 1e-6:
            times.append(sim)
            walls.append(wall)

    def interpolate(t):
        if not start - 1e-6 <= t <= stop + 1e-6:
            raise ValueError("event outside clock")
        j = bisect_left(times, t)
        if j == 0:
            return 0.0
        if j == len(times):
            return walls[-1]
        alpha = (t - times[j - 1]) / (times[j] - times[j - 1])
        return walls[j - 1] + alpha * (walls[j] - walls[j - 1])

    return {k: interpolate(events[k]) for k in milestones}


def _failure(result, finish, final, jam):
    if result["counted_pass"]:
        return None
    if not result["time_ok"] or finish.get("failure") == "time_limit":
        return "time_limit"
    if final and final["drive"]:
        return "drive_still_on"
    if result["violations"]:
        return "interlock_violation"
    if finish.get("failure"):
        return finish["failure"]
    if result["safe_stop" if jam else "cycle"]:
        return "declaration_mismatch"
    if jam:
        return "shutdown_unverified" if "jam" in result["milestones"] else "jam_not_observed"
    if result["delivery"]:
        return "return_incomplete"
    if "forward_stop" in result["milestones"] and "safe_stop" not in result["milestones"]:
        return "stop_outside_zone" if not 0.253 < final["tray_m"] < 0.405 else "stop_unverified"
    return "delivery_incomplete"


def score(samples, condition, finish, clock, *, provider_error=False, sim_limit_s=90.0):
    """Score an ordered list of judge samples through the final decision.

    Clock monitor rows use absolute simulation time, elapsed wall time, and
    optional lag. Offline has no wall-time metric. A timed trial has a wall
    budget of sim_limit_s / rho. Infrastructure failures are censored, never
    scored as policy failures. Physical outcomes remain available for diagnosis.
    """
    if condition not in ("clean", "compound", "return_miss", "jam"):
        raise ValueError(condition)
    if not math.isfinite(sim_limit_s) or sim_limit_s <= 0:
        raise ValueError("invalid simulation budget")
    jam = condition == "jam"
    expected = JAM_ORDER if jam else ORDER
    result = _physical(samples, jam)
    final = samples[-1] if samples else {}
    milestones = result["milestones"]
    rho = RATES[clock["mode"]]
    sim, wall = clock["sim_s"], clock["wall_s"]
    start = clock.get("start_sim_s", final.get("time", sim) - sim)
    declared = finish.get("claimed") is (not jam) and not finish.get("failure")
    protocol = result["safe_stop" if jam else "cycle"] and declared
    time_ok = max(sim, wall * rho) <= sim_limit_s
    invalid = None
    times = {}
    if provider_error:
        invalid = "provider_error"
    elif not clock["infra_valid"]:
        invalid = "realtime_clock_overrun"
    elif (not all(math.isfinite(x) and x >= 0 for x in (start, sim, wall))
          or (final and abs(final["time"] - start - sim) > 0.0001)):
        invalid = "invalid_clock"
    elif rho:
        try:
            times = _wall_times(clock, final.get("events", {}), milestones, start)
        except (KeyError, ValueError, TypeError):
            invalid = "invalid_clock"

    success = None if invalid else bool(protocol and time_ok)
    points = area = None
    if not invalid:
        eligible = [
            k for k in milestones if final["events"][k] - start <= sim_limit_s + 1e-6
            and (not rho or times[k] * rho <= sim_limit_s)
        ]
        share = 80 / len(expected)
        points = round(share * len(eligible) + 20 * success, 6)
        if rho:
            # Integrate the cumulative, ordered progress curve over the full
            # wall budget, not the observed runtime of a possibly short failure.
            horizon = sim_limit_s / rho
            area = round(
                share * sum(1 - times[k] / horizon for k in eligible)
                + (20 * (1 - wall / horizon) if success else 0), 6
            )
    result.update(
        protocol_ok=protocol, time_ok=time_ok, counted_pass=success, success=success,
        infra_invalid=bool(invalid), score=points, at_score=area,
        milestone_wall_s={k: round(t, 6) for k, t in times.items()},
    )
    result["failure_class"] = invalid or _failure(result, finish, final, jam)
    return result
