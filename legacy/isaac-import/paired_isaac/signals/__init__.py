"""Independent PhysX signal checks for the development archive."""
import json
from .core import Tape, Result
from .transfer import transfer, jaw_geometry


def evaluate(t):
    out = Result(t)
    if t.flags["legacy_step_end"] or t.flags["legacy_point"] or t.code in ("B01","B02","E02","F01","F02"):
        if t.flags["legacy_step_end"] and t.code in ("B01","B02"):
            old = Result(t)
            transfer(t, old)
            out.metrics["archived_labels"] = dict(checks=old.checks, violations=old.metrics["violations"])
        jaw_geometry(t, out)
    if t.code in ("B01", "B02"):
        transfer(t, out)
    elif t.code.startswith("B"):
        from .transfer import camera_visibility
        camera_visibility(t, out)
    elif t.code in ("A04","H06","H04"):
        from .bench import buttons
        buttons(t, out)
    elif t.code in ("F01","F02"):
        from .packaging import hinge
        hinge(t,out)
    elif t.code.startswith("F"):
        from .packaging import multi
        multi(t,out)
    elif t.code == "H02":
        from .bench import scales
        scales(t, out)
    elif t.code[0] in "AH":
        from .bench import workpieces
        workpieces(t,out)
    elif t.code[0] in "EG":
        from .fixtures import fixtures
        fixtures(t, out)
    elif t.code[0] in "CD":
        from .logistics import line
        line(t, out)
    return out.finish()


def check(folder):
    try:
        return evaluate(Tape(folder))
    except (KeyError, FileNotFoundError, ValueError, IndexError, TypeError, OSError) as exc:
        absent = isinstance(exc, (KeyError,FileNotFoundError))
        return dict(status="insufficient_evidence" if absent else "invalid", passed=None,
                    reasons=[f"{type(exc).__name__}: {exc}"], checks={}, provenance={},
                    metrics={}, events=[], flags={})
