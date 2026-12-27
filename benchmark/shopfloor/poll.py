"""Unranked wall-time schedulability check with RUA's public poll interval switch."""
from functools import partial
import argparse
from pathlib import Path

from .run import _bind, play, one, dump
from bridge import ClosedLoop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--ms", type=float, default=1.0)
    a = p.parse_args()
    if not 0.5 <= a.ms <= 100:
        p.error("poll period out of range")
    # Identical controller, physics, receipt checks, deadlines and cases.
    # Only the wall-time polling period is changed. Never pooled with primary trials.
    loop = partial(ClosedLoop, wait_poll_s=a.ms / 1000)
    diagnostic = _bind(one, play=_bind(play, ClosedLoop=loop))
    out = a.root / f"poll-{a.ms:g}ms"
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "settings.json", {"role": "diagnostic", "baseline_ms": 20, "wait_poll_ms": a.ms})
    diagnostic(out, "rule", "realtime", "compound")


if __name__ == "__main__":
    main()
