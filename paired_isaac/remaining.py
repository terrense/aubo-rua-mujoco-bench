"""Emit unattempted development conditions only. Never resubmit an invalid acquisition."""
import argparse
from pathlib import Path
from .plans import digest, matrix, read, validate, write
from .rollup import read_views, desired, index


def missing(grid, rows):
    cases = matrix(grid)
    targets = validate(cases)
    plan = {desired(s): (s, c) for s, c in zip(targets, cases, strict=True)}
    if len(plan) != len(cases):
        raise ValueError("non-unique plan")
    seen = set()
    for r in rows:
        if r["status"] == "unrun":
            continue
        k = index(r)
        if k not in plan:
            continue
        spec, _ = plan[k]
        # Station offsets were blocked in the laboratory. Track hardware
        # configuration separately, but never accept a different permission set.
        if (r["case_id"] != spec["case_id"] or r["permissions"]["profile"] != spec["profile"]
            or any(r["configuration"][f] != spec[f] for f in
                   ("compliant", "gentle", "lever_m", "shape", "soft_tip"))):
            raise ValueError("different configuration for existing slot")
        if k in seen:
            raise ValueError("two acquisitions for one slot")
        seen.add(k)
    return [c for k, (_, c) in plan.items() if k not in seen]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = read_views(a.views)
    recovery = missing("recovery", rows)
    timing = missing("timing", rows)
    ids = {digest(c) for c in recovery}
    if not ids.issubset({digest(c) for c in timing}):
        raise ValueError("non-nested grids")
    extra = [c for c in timing if digest(c) not in ids]
    pieces = {"recovery": recovery, "paused-extra": [c for c in extra if not c["rho"]],
              "clock-extra": [c for c in extra if c["rho"]]}
    a.out.mkdir(exist_ok=False, parents=True)
    summary = {"sources": {v.name: read(v/"complete.json") for v in a.views},
               "conditions_only": True, "authorizes_acquisition": False, "disjoint": {}}
    for name, cases in pieces.items():
        write(a.out/(name+".json"), {"conditions": cases})
        summary["disjoint"][name] = {"n": len(cases), "sha256": digest(cases)}
        print(name, len(cases))
    write(a.out/"index.json", summary)


if __name__ == "__main__":
    main()
