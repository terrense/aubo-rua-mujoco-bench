"""Measure transfer from physical samples only, without a task plan or simulator."""
import math
import numpy as np


COLUMNS = (
    "i10H_grip",
    "i5H_grip",
    "i10H_touch",
    "i5H_touch",
    "support",
    "high",
    "stable",
    "in_goal",
    "collision",
    "dropped",
)


def _runs(mask):
    """Half-open sample ranges for every unbroken true interval."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges[::2], edges[1::2]


def _longest(mask):
    first, stop = _runs(mask)
    return int((stop - first).max(initial=0))


def grade(route, signals, dt=0.002):
    """Require ordered hand ownership or a completely released table relay.

    Each row describes the preceding dt seconds. Grip means both pads carry
    positive load, touch means at least one pad touches the payload. Support
    codes are air 0, cart 1, table A 2, table B 3 and unexpected support 4.
    A raised object clears the table by at least 70 mm at its center.
    """
    if route not in ("direct", "relay"):
        raise ValueError("unknown transfer route")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("invalid sample period")
    samples = np.asarray(signals)
    if samples.ndim != 2 or samples.shape[1] != len(COLUMNS):
        raise ValueError("expected N by 10 samples")
    valid = np.isin(samples, (0, 1))
    valid[:, 4] = np.isin(samples[:, 4], (0, 1, 2, 3, 4))
    if not valid.all():
        raise ValueError("invalid binary signal or support code")

    g, r, gt, rt, _, high, still, target, collision, drop = samples.astype(bool).T
    gt |= g
    rt |= r
    support = samples[:, 4]
    air, cart, a, b, other = (support == i for i in range(5))
    raised = air & high
    released = ~(gt | rt)
    solo_g = raised & g & ~rt
    solo_r = raised & r & ~gt
    both = raised & g & r
    staged = a & still & released
    placed = b & still & target & released
    direct = route == "direct"
    middle = ("cohold", both, 0.080) if direct else ("stage", staged, 0.300)
    sequence = (
        ("giver", solo_g, 0.100),
        middle,
        ("receiver", solo_r, 0.100),
        ("placed", placed, 0.500),
    )

    def seconds(ticks):
        return round(int(ticks) * float(dt), 8)

    # Never fill or sum gaps to qualify a scored dwell. Only the final
    # uninterrupted B interval can demonstrate that the object stayed put.
    n = len(samples)
    events = {}
    cursor = 0
    for key, mask, minimum in sequence:
        starts, stops = _runs(mask[cursor:])
        required = max(1, math.ceil(minimum / dt - 1e-10))
        ok = stops - starts >= required
        if key == "placed":
            ok &= stops + cursor == n
        if not ok.any():
            break
        cursor += int(starts[ok][0]) + required
        events[key] = cursor

    violations = []

    def reject(reason, condition):
        if condition:
            violations.append(reason)

    # Ignore <=4 ms load sensor chatter solely for loss-of-control checks.
    # A release near a table may settle over a short gap, never an air throw.
    def lost(mask, allowance=0.004):
        return _longest(mask) * dt > allowance + 1e-10

    lift = events.get("giver", n)
    change = events.get(middle[0], n)
    receive = events.get("receiver", n)
    reject("collision", collision.any())
    reject("dropped", drop.any())
    reject("unexpected_support", other.any())
    reject("no_cart_start", not cart[:lift].any())
    reject("returned_to_cart", cart[lift:].any())
    reject("early_delivery", b[:receive].any())
    reject("free_flight", lost(raised & released))
    reject("lost_grip", lost(raised & ~(g | r)))
    reject("uncontrolled_release", lost((air & released)[lift:], 0.040))
    reject("giver_recontact", gt[receive:].any())
    if direct:
        reject("intermediate_support", a.any())
        reject("early_receiver", rt[:lift].any())
        reject("released_before_overlap", lost(~g[lift:change]))
        # An old overlap followed by a real break in the receiver grip
        # cannot legitimise a later hand-off with insufficient overlap.
        if "cohold" in events:
            starts, stops = _runs(both[:receive])
            qualifying = stops - starts >= math.ceil(0.080 / dt - 1e-10)
            last = int(stops[qualifying][-1])
            reject("broken_transfer", lost(~g[lift:last]) or lost(~r[last:receive]))
    else:
        reject("common_hold", (air & g & r).any())
        reject("early_receiver", rt[:change].any())
        reject("early_stage", a[:lift].any())
        reject("returned_to_stage", a[receive:].any())
        reject("giver_after_stage", gt[change:].any())

    terminal = int(np.flatnonzero(~placed)[-1] + 1) if (~placed).any() else 0
    missing = [name for name, _, _ in sequence if name not in events]
    return dict(
        passed=not violations and not missing,
        events={key: seconds(tick) for key, tick in events.items()},
        violations=violations,
        missing=missing,
        elapsed_s=seconds(n),
        cohold_s=seconds(_longest(both)),
        stage_s=seconds(_longest(staged)),
        placed_s=seconds(n - terminal),
    )
