"""Exactly one conversion between RFB WXYZ and Core XYZW."""
import math


def _unit(q):
    if len(q) != 4 or not all(math.isfinite(x) for x in q) or not math.isclose(
            sum(x*x for x in q), 1., abs_tol=1e-6):
        raise ValueError("expected a unit quaternion")
    return tuple(q)


def to_core(wxyz):
    w, x, y, z = _unit(wxyz)
    return x, y, z, w


def to_rfb(xyzw):
    x, y, z, w = _unit(xyzw)
    return w, x, y, z
