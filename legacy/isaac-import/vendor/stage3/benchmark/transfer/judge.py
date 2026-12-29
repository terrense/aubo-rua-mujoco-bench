"""Grade ownership from contiguous contact intervals, without importing MuJoCo or a policy."""
from dataclasses import dataclass, asdict

TASKS = ("forward", "reverse", "orientation", "grip_zone", "regrasp", "joint_carry", "conditional")


@dataclass(frozen=True)
class Frame:
    # giver/receiver mean simultaneous contact of BOTH pads on the named arm.
    giver: bool = False
    receiver: bool = False
    giver_touch: bool = False
    receiver_touch: bool = False
    surface: str = "air"
    high: bool = False
    stable: bool = False
    in_goal: bool = False
    valid_grip: bool = True
    second_grip: bool = False
    over_goal: bool = False


def intervals(log, f, count=1):
    """Lossless run-length compression on a fixed 2 ms clock."""
    if log and log[-1][1] == f:
        log[-1][0] += count
    else:
        log.append([count, f])


def witnesses(log):
    return [dict(ticks=n, **asdict(f)) for n, f in log]


def grade(task, segments, errors=()):
    if task not in TASKS:
        raise ValueError(task)
    carry = task == "joint_carry"
    seq = (
        ["lift_together", "cross_together", "placed"]
        if carry
        else ["giver", "cohold", "receiver"]
        + (["stage", "regrip"] if task == "regrasp" else [])
        + ["placed"]
    )
    thresholds = {
        "giver": 50,
        "cohold": 40,
        "receiver": 50,
        "placed": 250,
        "stage": 120,
        "regrip": 50,
        "lift_together": 50,
        "cross_together": 50,
    }
    target = {"reverse": "cart", "joint_carry": "table_A"}.get(task, "table_B")
    counts = {k: 0 for k in thresholds}
    reached = {}
    violations = list(errors)

    def fail(msg):
        if msg not in violations:
            violations.append(msg)

    ticks = 0
    for row in segments:
        n = row["ticks"]
        if type(n) != int or n < 1:
            raise ValueError("bad witness duration")
        f = Frame(**{k: v for k, v in row.items() if k != "ticks"})
        any_touch = f.giver_touch or f.receiver_touch or f.giver or f.receiver
        air = f.high and f.surface == "air"
        solo = f.receiver and not (f.giver or f.giver_touch)
        co = f.giver and f.receiver and air
        tests = {
            "giver": air and f.giver and not (f.receiver_touch or f.receiver),
            "cohold": co,
            "receiver": air and solo,
            "stage": not any_touch and f.stable and f.surface == "table_A",
            "regrip": solo and air and f.second_grip,
            "placed": f.stable and f.in_goal and not any_touch and f.surface == target,
            "lift_together": co and not f.over_goal,
            "cross_together": co and f.over_goal,
        }
        if task == "grip_zone" and not f.valid_grip:
            fail("forbidden_contact")
        if carry:
            if air and not co:
                fail("unsupported_joint_lift")
        elif "giver" in reached:
            if "cohold" not in reached and not f.giver:
                fail("released_before_overlap")
            if "receiver" not in reached:
                if f.surface != "air":
                    fail("intermediate_support")
                if not any_touch:
                    fail("free_flight")
            elif f.surface not in {"air", target}:
                if task != "regrasp" or f.surface != "table_A" or "regrip" in reached:
                    fail("unexpected_support")
            if "receiver" in reached and f.giver_touch:
                fail("giver_recontact")
            if "receiver" in reached and air and not any_touch:
                fail("dropped_after_transfer")
        prior = counts.copy()
        counts = {k: (prior[k] + n if tests[k] else 0) for k in thresholds}
        # One segment may satisfy more than one milestone (e.g. simultaneous lift).
        while len(reached) < len(seq):
            name = seq[len(reached)]
            if counts[name] < thresholds[name]:
                break
            when = max(ticks + max(0, thresholds[name] - prior[name]), max(reached.values(), default=0))
            reached[name] = when
        ticks += n
    if counts["placed"] < thresholds["placed"]:
        reached.pop("placed", None)
    weights = (
        [30, 40, 30] if carry else [15, 15, 15, 15, 10, 30] if task == "regrasp" else [20, 20, 30, 30]
    )
    return dict(
        success=(len(reached) == len(seq) and not violations),
        points=min(70 if violations else 100, sum(weights[: len(reached)])),
        elapsed_s=round(ticks * 0.002, 3),
        milestones_s={k: round(v * 0.002, 3) for k, v in reached.items()},
        violations=violations,
        missing=[k for k in seq if k not in reached],
    )


def synthetic_cases():
    """Counterexamples for the grader only. Never count these as simulator episodes."""
    giver = Frame(giver=True, giver_touch=True, high=True)
    held = Frame(giver=True, receiver=True, giver_touch=True, receiver_touch=True, high=True)
    receiver = Frame(receiver=True, receiver_touch=True, high=True)
    table = Frame(surface="table_A", stable=True)
    good = Frame(surface="table_B", stable=True, in_goal=True)
    wrong = Frame(surface="table_B", stable=True, in_goal=False)
    logs = {
        "normal": [(300, giver), (100, held), (300, receiver), (320, good)],
        "one_arm": [(700, giver), (320, good)],
        "on_table": [(300, giver), (200, table), (300, receiver), (320, good)],
        "early_release": [(300, giver), (20, held), (300, receiver), (320, good)],
        "wrong_target": [(300, giver), (100, held), (300, receiver), (320, wrong)],
    }
    return {
        k: dict(
            source="synthetic_judge_test", segments=witnesses(v), score=grade("forward", witnesses(v))
        )
        for k, v in logs.items()
    }
