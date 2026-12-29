"""Attribute each measured jaw contact to one of the two original boxes.

All coordinates are in the jaw's frame at the beginning of the physics step.
Normals on sensor A point towards A from filter B. Some convex pairs report
a point on B, while box pairs can report a midpoint. Keep the raw point for
the transcript. A positive separation permits a second surface test on A.
"""
from math import isfinite

CONTACT_OFFSET = .0005  # per shape in the USD scene, metres


def _gap(point, box):
    """Signed distance to the box boundary in the original max-axis metric."""
    center, half = box
    return max(abs(point[0] - center[0]) - half[0],
               abs(point[1] - center[1]) - half[1],
               abs(point[2] - center[2]) - half[2])


class JawMapper:
    def __init__(self, tip, stem):
        self.pad_id, self.stem_id = tip["id"], stem["id"]
        self.pad = tip["xyz"], tip["size"]
        self.stem = stem["xyz"], stem["size"]

    def __call__(self, point):
        # Only a uniquely closer pad surface is positive finger evidence.
        tip = abs(_gap(point, self.pad))
        if tip <= CONTACT_OFFSET and tip < _gap(point, self.stem):
            return self.pad_id
        return self.stem_id

    def sensor(self, point, normal, separation):
        """Map the A side. Never extrapolate past the measured contact gap."""
        direct = self(point)
        if direct == self.pad_id or not 0. < separation <= 2 * CONTACT_OFFSET:
            return direct
        if _gap(point, self.pad) <= CONTACT_OFFSET or _gap(point, self.stem) <= CONTACT_OFFSET:
            return self.stem_id
        if not abs(sum(x*x for x in normal) - 1.) < 1e-4:
            return self.stem_id
        projected = tuple(p + separation * n for p, n in zip(point, normal, strict=True))
        if _gap(projected, self.stem) <= CONTACT_OFFSET:
            return self.stem_id
        return self(projected)


def jaw_mapper(geoms):
    """Check the collision shape assumptions before constructing a mapper."""
    if len(geoms) != 2 or geoms[0]["id"] == geoms[1]["id"]:
        raise ValueError("expected two distinct jaw colliders")
    for g in geoms:
        if (g["kind"] != "box" or tuple(g["quat"]) != (1., 0., 0., 0.)
                or len(g["xyz"]) != 3 or len(g["size"]) != 3
                or not all(isfinite(x) for x in g["xyz"])
                or not all(isfinite(x) and x > 0. for x in g["size"])):
            raise ValueError("expected axis-aligned jaw boxes")
    pads = [g for g in geoms if g["name"].endswith("_pad")]
    if len(pads) != 1:
        raise ValueError("expected exactly one pad per jaw")
    return JawMapper(pads[0], next(g for g in geoms if g is not pads[0]))
