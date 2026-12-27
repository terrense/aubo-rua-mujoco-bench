"""Offline score from measured 500 Hz channels. No action, mode or shift labels."""
import numpy as np


def grade(samples):
    a = np.asarray(samples)
    if a.ndim != 2 or a.shape[1] != 19 or not len(a) or not np.all(np.isfinite(a)):
        raise ValueError("invalid press data")
    if not np.allclose(a[:, 0], np.arange(1, len(a) + 1) * 0.002, rtol=0, atol=1e-8):
        raise ValueError("invalid time grid")
    for j in (1, 2, 3, 4, 5, 6, 15, 18):
        if not np.isin(a[:, j], [0, 1]).all():
            raise ValueError("invalid contact flag")
    if np.any(a[:, 13:15] < 0):
        raise ValueError("invalid contact load")
    x, y, depth, angle, v, spin, peg_n, seat_n = a[:, 7:15].T
    gl, gr, tl, tr, src, rim = a[:, 1:7].astype(bool).T
    errors = []
    if a[:, 15].any() or a[:, 18].any():
        errors.append("unexpected_contact")
    if np.any((gl & ~tl) | (gr & ~tr) | ((peg_n + seat_n > 0) & ~rim)):
        errors.append("inconsistent_evidence")
    peak = float(np.max(peg_n + seat_n))
    if peak > 10:
        errors.append("overload")
    air = ~rim & ~src & (depth < -0.025)
    aligned = (np.abs(x) < 0.0015) & (np.abs(y) < 0.0015) & (angle < np.deg2rad(1.5))
    steady = (
        aligned
        & rim
        & ~tl
        & ~tr
        & (np.abs(depth - 0.028) < 0.0005)
        & (seat_n > 0.30)
        & (v < 0.015)
        & (spin < 0.13)
    )
    phases = [
        ("grasp", gl & ~tr & src, 50),
        ("carry", gl & ~tr & air, 50),
        ("cohold", gl & gr & air, 40),
        ("receive", gr & ~tl & air, 50),
    ]
    hits = np.flatnonzero((peg_n >= 1.8) & (depth < 0.002))
    if len(hits):
        t = int(hits[0])
        phases += [
            ("obstruction", gr & ~tl & (peg_n >= 1.8) & (depth < 0.002), 1),
            ("retracted", gr & ~tl & ~rim & (depth < -0.008), 40),
        ]
        if not np.all(gr[t : int(hits[-1]) + 1]):
            errors.append("lost_on_retry")
    phases += [("insert", gr & ~tl & aligned & (depth >= 0.023), 50), ("seated", steady, 250)]
    events = {}
    cursor = 0
    for name, mask, need in phases:
        # First contiguous interval long enough after the previous milestone.
        streak = np.diff(np.r_[0, mask[cursor:].astype(np.int8), 0])
        start = np.flatnonzero(streak == 1)
        end = np.flatnonzero(streak == -1)
        ok = start[end - start >= need]
        if not len(ok):
            errors.append("missing_" + name)
            break
        cursor += int(ok[0]) + need
        events[name] = round(cursor * 0.002, 4)
    if not steady[-250:].all() or len(a) < 250:
        errors.append("unstable_end")
    if "insert" in events and "receive" in events:
        i = round(events["receive"] / 0.002) - 1
        j = round(events["insert"] / 0.002)
        if not np.all(gr[i:j]) or tl[i:j].any():
            errors.append("ownership_lost")
    if "grasp" in events and "receive" in events:
        i = round(events["grasp"] / 0.002) - 1
        j = round(events["receive"] / 0.002)
        if not np.all((gl | gr)[i:j]) or rim[i:j].any():
            errors.append("handoff_lost")
    if "carry" in events and src[round(events["carry"] / 0.002) - 1 :].any():
        errors.append("returned_to_source")
    return dict(
        success=not errors,
        events_s=events,
        errors=errors,
        peak_N=round(peak, 4),
        final_depth_mm=round(float(depth[-1]) * 1000, 4),
        final_lateral_mm=round(float(y[-1]) * 1000, 4),
        duration_s=round(len(a) * 0.002, 4),
    )
