"""Alternate transfer protocols. A model must be trained separately for each protocol."""
import argparse
import json
from pathlib import Path
from .episodes import generate, manifest, sha
from .score import stats, require

HELD_ITEMS = {"038_milk-box", "079_remotecontrol", "095_glue"}
HELD_EQUIPMENT = {"portal", "nest", "slow_line"}
HELD_RECIPES = {"compound", "blind_pair", "entry_pair", "stall_pair"}
PROTOCOLS = {
    "seed": None,
    "object": lambda e: e.item in HELD_ITEMS,
    "equipment": lambda e: e.scene in HELD_EQUIPMENT,
    "composition": lambda e: e.condition in HELD_RECIPES,
}


def subset(cases, name, split):
    check = PROTOCOLS[name]
    # For composition, remove recipes containing a held-out combination from
    # train/dev, including read gaps and the two nested visual failures.
    for e in cases:
        if e.split != split:
            continue
        if (
            name == "composition"
            and split != "test"
            and e.condition in {"read_gap", "moving_blind", "permanent_blind"}
        ):
            continue
        if check is None or check(e) == (split == "test"):
            yield e


def describe(release):
    base = list(generate())
    results = release / "results.jsonl"
    rows = {r["id"]: r for r in (json.loads(l) for l in results.read_bytes().splitlines())}
    require(set(rows) == set(e.id for e in base), "transfer tables require all scheduled cases")
    table = {}
    for name in PROTOCOLS:
        protocol = {}
        sets = []
        for split in ("train", "dev", "test"):
            cases = list(subset(base, name, split))
            seeds = {e.seed for e in cases}
            require(not any(seeds & x for x in sets), "seed leakage")
            sets.append(seeds)
            r = stats([rows[e.id] for e in cases])
            protocol[split] = dict(
                cases=len(cases),
                seeds=sorted(seeds),
                manifest_sha256=sha(manifest(cases)),
                objects=sorted({e.item for e in cases}),
                scenes=sorted({e.scene for e in cases}),
                conditions=sorted({e.condition for e in cases}),
                reference_deliveries=r["successes"],
                reference_protocol_pass=r["protocol_pass"],
            )
        table[name] = protocol
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=list(PROTOCOLS), default="seed")
    p.add_argument("--split", choices=["train", "dev", "test"], default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report-from", type=Path)
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.report_from:
        data = (json.dumps(describe(a.report_from), indent=2, ensure_ascii=False) + "\n").encode("utf8")
    else:
        data = manifest(subset(generate(), a.protocol, a.split))
    with a.out.open("xb") as f:
        f.write(data)
    print(a.out, len(data.splitlines()), sha(data))
