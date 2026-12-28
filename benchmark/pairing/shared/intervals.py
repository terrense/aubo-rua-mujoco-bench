"""rfb-paired-v1. Continuous dwell checks on 2 ms physical ticks [i,i+1).

All input rows are JSON. Local tick zero is the first retained interval,
not an inferred timestamp. Never interpolate, re-order or bridge missing data.
B01 is the direct route. D03 is the scan subcriterion only. Use the original
D03 carrier and interlock checks in addition to this subcriterion.
"""
from decimal import Decimal
import math

TICK_MS = 2
COLUMNS = ("i10H_grip", "i5H_grip", "i10H_touch", "i5H_touch", "support",
           "high", "stable", "in_goal", "collision", "dropped")


def _intervals(mask):
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        if not on and start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, i + 1


def _longest(mask):
    return max((b - a for a, b in _intervals(mask)), default=0)


def _out(checks, events=None, **details):
    reason = next((k for k, v in checks.items() if not v), None)
    return dict(passed=reason is None, checks=checks, reason=reason,
                events=events or {}, **details)


def _number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("not a finite measurement")
    return x


def _flag(x):
    if type(x) not in (bool, int) or x not in (0, 1):
        raise ValueError("not a binary reading")
    return bool(x)


def _press(task, data, rows):
    a04 = task == "A04"
    need = 175 if a04 else 170
    target = None if a04 else _number(data["target_m"])
    if not a04 and target <= .005:
        raise ValueError("invalid span")
    for r in rows:
        for key in ("travel_m", "contacts"):
            if not isinstance(r[key], list) or len(r[key]) != 2:
                raise ValueError(key)
    travel = [[_number(r["travel_m"][j]) for r in rows] for j in (0, 1)]
    hits = [[_flag(r["contacts"][j]) for r in rows] for j in (0, 1)]
    if a04:
        sides = legacy = [[v > .010 for v in s] for s in travel]
    else:
        legacy = [[abs(v - target) < .005 for v in s] for s in travel]
        # Decimal comparison preserves a strict 5 mm boundary for JSON decimals.
        goal = Decimal(str(target))
        sides = [[abs(Decimal(str(v)) - goal) < Decimal(".005") for v in s]
                 for s in travel]
    def total(masks):
        return sum(a and b for a, b in zip(*masks))
    def first(side):
        return next((i for i, on in enumerate(side) if on), 0)
    skew = abs(first(legacy[0]) - first(legacy[1]))
    touched = all(any(h) for h in hits)
    zero = all(abs(s[-1]) < .002 for s in travel)
    apart = not any(h[-1] for h in hits)
    old = dict(both_contacts=touched, position_reset=zero, summed_hold=total(legacy) >= need)
    if a04:
        old["first_skew"] = skew <= 20
    v1 = _out(old, summed_ticks=total(legacy), first_skew_ticks=skew if a04 else None)
    # Intersect whole side runs. Neither onset may be borrowed from an
    # earlier push, even if the other side has remained down throughout.
    left, right = [list(_intervals(side)) for side in sides]
    i = j = 0
    choices = []
    while i < len(left) and j < len(right):
        x, u = left[i]
        y, v = right[j]
        a, b = max(x, y), min(u, v)
        if a < b:
            reject = []
            if a04 and abs(x-y) > 20:
                reject.append("skew")
            if b-a < need:
                reject.append("dwell")
            # Require both physical touches in this dwell itself. The
            # uninterrupted quantity is displacement, not a contact bit.
            instant = next((k for k in range(a, b) if hits[0][k] and hits[1][k]), None)
            if instant is None:
                reject.append("unwitnessed")
            if b == len(rows) or not zero or not apart:
                reject.append("no_release")
            choices.append(dict(start=a, end=b, left_onset=x, right_onset=y,
                                duration_ticks=b-a, margin_ticks=b-a-need,
                                touch_tick=instant, skew_ticks=abs(x-y),
                                skew_margin_ticks=20-abs(x-y) if a04 else None,
                                rejected_by=reject))
        i += int(u <= v)
        j += int(v <= u)
    match = next((c for c in choices if not c["rejected_by"]), None)
    longest = max((c["duration_ticks"] for c in choices), default=0)
    def allows(*reasons):
        return any(not set(c["rejected_by"]).intersection(reasons) for c in choices)
    checks = dict(both_contacts=touched, overlap=bool(choices), continuous=longest >= need)
    if a04:
        checks["same_attempt_skew"] = allows("dwell", "skew")
    checks.update(touch_during_hold=allows("dwell", "skew", "unwitnessed"),
                  terminal_release=apart, position_reset=zero, matched_attempt=match is not None)
    events = {} if not match else dict(start=match["start"], touch=match["touch_tick"],
                                        qualified=match["start"]+need,
                                        end=match["end"], reset=len(rows))
    return _out(checks, events, v1=v1, candidates=choices, valid_total_ticks=total(sides),
                longest_valid_run=longest, margin_ticks=longest-need)


def _scan(data, rows):
    pause = data["pause_ticks"]
    if type(pause) is not int or pause < len(rows):
        raise ValueError("invalid stop-to-restart interval")
    old, valid = [], []
    for r in rows:
        hit = _flag(r["beam_hit"])
        stopped = not _flag(r["drive_enabled"])
        slow = abs(_number(r["speed_m_s"])) < .004
        carried = _flag(r["supported"])
        x = _number(r["x_m"])
        old.append(hit and stopped and slow and carried)
        valid.append(old[-1] and abs(Decimal(str(x))+Decimal(".116")) < Decimal(".025"))
    final = abs(x+.116) < .025 and stopped and slow
    v1 = _out(dict(cumulative=sum(old) >= 250, terminal_stop=final, paused=pause > 250),
              reads=sum(old))
    spans = [dict(start=a, end=b, duration_ticks=b-a, rejected_by=[] if b-a >= 250 else ["dwell"])
             for a,b in _intervals(valid)]
    a = next((c["start"] for c in spans if not c["rejected_by"]), None)
    longest = _longest(valid)
    return _out(dict(continuous=longest >= 250, terminal_stop=final, paused=pause > 250),
                {} if a is None else dict(start=a, qualified=a+250),
                candidates=spans, valid_total_ticks=sum(valid), longest_valid_run=longest,
                margin_ticks=longest-250, scope="scan_only", v1=v1)


def _direct(rows):
    # Port of duopilot.judge.grade("direct", ...) to integer ticks.
    n = len(rows)
    masks = {name:[] for name in ("giver", "cohold", "receiver", "placed")}
    left, right, lt, rt, surfaces = [], [], [], [], []
    collision, dropped, airborne, released = [], [], [], []
    for row in rows:
        s = row["signal"]
        if not isinstance(s, list) or len(s) != 10 or type(s[4]) is not int or s[4] not in range(5):
            raise ValueError("B01.signal")
        g, r, l, t, support, high, still, target, bad, drop = [
            x if i == 4 else _flag(x) for i,x in enumerate(s)]
        l, t = l or g, t or r
        raised = support == 0 and high
        free = not (l or t)
        left.append(g)
        right.append(r)
        lt.append(l)
        rt.append(t)
        surfaces.append(support)
        collision.append(bad)
        dropped.append(drop)
        airborne.append(raised)
        released.append(free)
        masks["giver"].append(raised and g and not t)
        masks["cohold"].append(raised and g and r)
        masks["receiver"].append(raised and r and not l)
        masks["placed"].append(support == 3 and still and target and free)
    events = {}
    cursor = 0
    for key, need in (("giver", 50), ("cohold", 40), ("receiver", 50), ("placed", 250)):
        start = next((a for a,b in _intervals(masks[key][cursor:])
                      if b-a >= need and (key != "placed" or b+cursor == n)), None)
        if start is None:
            break
        cursor += start+need
        events[key] = cursor
    lift, overlap, receive = [events.get(k,n) for k in ("giver","cohold","receiver")]
    def loss(mask, threshold=2):
        # 4 ms sensor chatter allowance ONLY for loss of control, not dwell.
        return _longest(mask) > threshold
    checks = dict(no_collision=not any(collision), no_drop=not any(dropped),
                  expected_support=4 not in surfaces, cart_start=1 in surfaces[:lift],
                  no_return=1 not in surfaces[lift:], no_early_delivery=3 not in surfaces[:receive],
                  no_free_flight=not loss(h and f for h,f in zip(airborne,released)),
                  no_lost_grip=not loss(h and not (l or r) for h,l,r in zip(airborne,left,right)),
                  controlled_release=not loss((surfaces[k]==0 and released[k] for k in range(lift,n)),20),
                  no_giver_recontact=not any(lt[receive:]), no_table_A=2 not in surfaces,
                  no_early_receiver=not any(rt[:lift]),
                  held_to_overlap=not loss(not g for g in left[lift:overlap]))
    if "cohold" in events:
        last = max(b for a,b in _intervals(masks["cohold"][:receive]) if b-a >= 40)
        checks["unbroken_transfer"] = not (loss(not g for g in left[lift:last]) or
                                            loss(not r for r in right[last:receive]))
    checks.update({k:k in events for k in masks})
    longest = {k:_longest(mask) for k,mask in masks.items()}
    longest["placed"] = next((b-a for a,b in _intervals(masks["placed"]) if b==n),0)
    return _out(checks, events, v1=_out(checks.copy(),events.copy()),
                longest_ticks=longest, longest_valid_run=longest["cohold"],
                margin_ticks=longest["cohold"]-40)


def evaluate(task, data):
    """Never sign old scalar summaries, missing or malformed sample streams."""
    if task not in ("A04", "H06", "B01", "D03"):
        raise ValueError("unsupported interval task")
    try:
        rows = data["rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("missing rows")
        for i,r in enumerate(rows):
            if type(r["tick"]) is not int or r["tick"] != i:
                raise ValueError("nonconsecutive tick")
        if task == "B01":
            return _direct(rows)
        if task == "D03":
            return _scan(data,rows)
        return _press(task,data,rows)
    except (KeyError, TypeError, ValueError, OverflowError):
        return _out(dict(insufficient_evidence=False), v1=None)


def vectors():
    """Portable fixture list, including manually specified expected verdicts."""
    from .interval_vectors import fixtures
    return fixtures()
