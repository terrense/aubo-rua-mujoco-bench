"""Offline B01 interval diagnostic on the two producers' recorded 500 Hz signals.

Read the ten predetermined expert pilot starts only. Never load peer Python,
interpolate a gap, or use producer verdicts as inputs. A missing start or a
malformed archive stops publication of the entire review.
"""
import argparse
import gzip
from hashlib import sha256
from itertools import groupby, zip_longest
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalog import resolve
from paired_isaac.plans import SEEDS, condition, digest, manifest, read


PEER = "fb62884ec3b365946e3bff3488eea254a16d69b0"
COLUMNS = ("i10H_grip", "i5H_grip", "i10H_touch", "i5H_touch", "support",
           "high", "stable", "in_goal", "collision", "dropped")
DWELL = {"giver": 50, "cohold": 40, "receiver": 50, "placed": 250}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def expand(samples, ticks):
    """Each row stores a strictly positive run length and ten physical readings."""
    require(type(ticks) is int and 0 < ticks <= 30000, "pilot tick count")
    require(isinstance(samples, list) and samples, "missing RLE")
    rows = []
    for block in samples:
        require(isinstance(block, list) and len(block) == 11, "RLE width")
        count, *signal = block
        require(type(count) is int and 0 < count <= ticks - len(rows), "RLE count")
        for i, value in enumerate(signal):
            ok = (type(value) is int and 0 <= value <= 4 if i == 4 else
                  type(value) in (int, bool) and value in (0, 1))
            require(ok, "invalid " + COLUMNS[i])
        rows.extend([tuple(signal)] * count)
    require(len(rows) == ticks, "incomplete RLE")
    return rows


def spans(mask):
    start = 0
    for on, group in groupby(mask):
        stop = start + sum(1 for _ in group)
        if on:
            yield start, stop
        start = stop


def loss(mask, limit=2):
    return any(stop - start > limit for start, stop in spans(mask))


def judge(rows):
    """Independent B01 direct-route checks. Events are exclusive tick boundaries."""
    g, r, lt, rt, support, high, stable, goal, collision, drop = zip(*rows)
    n = len(rows)
    left = [a or b for a, b in zip(lt, g)]
    right = [a or b for a, b in zip(rt, r)]
    released = [not (a or b) for a, b in zip(left, right)]
    raised = [s == 0 and h for s, h in zip(support, high)]
    masks = {
        "giver": [raised[k] and g[k] and not right[k] for k in range(n)],
        "cohold": [raised[k] and g[k] and r[k] for k in range(n)],
        "receiver": [raised[k] and r[k] and not left[k] for k in range(n)],
        "placed": [support[k] == 3 and stable[k] and goal[k] and released[k] for k in range(n)],
    }
    events, longest = {}, {}
    cursor = 0
    for stage, need in DWELL.items():
        runs = [(a, b) for a, b in spans(masks[stage]) if stage != "placed" or b == n]
        longest[stage] = max((b-a for a, b in runs), default=0)
        first = next((max(cursor, a) for a, b in runs if b-max(cursor, a) >= need), None)
        if first is None:
            cursor = n
        else:
            cursor = events[stage] = first + need

    # Loss tolerance only applies to control continuity. Scored runs never bridge gaps.
    lift, overlap, take = (events.get(stage, n) for stage in ("giver", "cohold", "receiver"))
    checks = {
        "no_collision": not any(collision),
        "no_drop": not any(drop),
        "expected_support": 4 not in support,
        "cart_start": 1 in support[:lift],
        "no_return": 1 not in support[lift:],
        "no_early_delivery": 3 not in support[:take],
        "no_free_flight": not loss(raised[k] and released[k] for k in range(n)),
        "no_lost_grip": not loss(raised[k] and not (g[k] or r[k]) for k in range(n)),
        "controlled_release": not loss((support[k] == 0 and released[k] for k in range(lift, n)), 20),
        "no_giver_recontact": not any(left[take:]),
        "no_table_A": 2 not in support,
        "no_early_receiver": not any(right[:lift]),
        "held_to_overlap": not loss(not x for x in g[lift:overlap]),
    }
    if "cohold" in events:
        end = max(b for a, b in spans(masks["cohold"][:take]) if b-a >= DWELL["cohold"])
        checks["unbroken_transfer"] = not (loss(not x for x in g[lift:end]) or
                                            loss(not x for x in r[end:take]))
    checks.update({key: key in events for key in DWELL})
    failed = [key for key, ok in checks.items() if not ok]
    return dict(ticks=n, passed=not failed, failed=failed, events=events,
                longest_ticks=longest, cart_first_tick=next((k for k, s in enumerate(support) if s == 1), None))


def first_difference(mujoco, isaac):
    for tick, (m, i) in enumerate(zip_longest(mujoco, isaac)):
        if m is None or i is None:
            return dict(tick=tick, ended="mujoco" if m is None else "isaac")
        if m != i:
            return dict(tick=tick, changes={key: [a, b] for key, a, b in zip(COLUMNS, m, i) if a != b})
    return None


def signals(record, isaac):
    evidence = record["evidence"]
    elapsed = evidence["elapsed_s"]
    require(type(elapsed) in (int, float) and math.isfinite(elapsed), "elapsed_s")
    ticks = round(elapsed * 500)
    require(elapsed == ticks / 500 and record["t0"] == .002, "500 Hz origin")
    # MuJoCo duration is last time minus t0. Isaac stores the entire tick count.
    duration = record["duration_s"]
    require(type(duration) in (float, int) and
            abs(duration - (ticks if isaac else ticks-1) / 500) < 1e-12, "duration")
    if isaac:
        require(record["steps"] == ticks == record["terminal_tick"] and
                record["controller_t0"] == 0, "Isaac terminal boundary")
    return expand(evidence["samples"], ticks)


def sealed(folder, filename):
    root = folder.parents[2]
    seal = read(root / "seals" / (folder.parent.name + ".json"))
    path = folder / filename
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    require(folder.name in seal["ids"] and seal["hashes"][path.relative_to(root).as_posix()] == checksum,
            "seal mismatch " + folder.name + "/" + filename)
    return json.loads(raw), checksum


def pilots(roots):
    matches = {}
    for root in roots:
        for folder in root.glob("batches/*/B01-*"):
            spec, _ = sealed(folder, "spec.json")
            if spec["purpose"] == "pilot" and spec["policy"] == "expert":
                key = spec["source_case_id"]
                require(key not in matches, "duplicate pilot " + key)
                matches[key] = folder, spec
    return matches


def review_case(records, matches, layout, seed):
    case = resolve("B01", layout, seed)
    key = case["case_id"]
    mj = json.loads(gzip.decompress((records / (key + ".json.gz")).read_bytes()))
    require(digest(mj) == case["record_sha256"] and mj["solver"] == "rule", "source " + key)
    require(key in matches, "missing pilot " + key)
    folder, spec = matches[key]
    expected = manifest(condition("B01", layout, seed, offset=spec["offset"]))
    require(spec == expected and folder.name == expected["episode_id"], "pilot condition " + key)
    sim, checksum = sealed(folder, "expert.json")
    require(sim["case_id"] == key, "source key " + key)
    for field in ("code", "layout", "seed", "assets", "initial", "layout_spec"):
        require(mj[field] == case[field] == sim[field], "identity " + key + " " + field)
    m, i = signals(mj, False), signals(sim, True)
    a, b = judge(m), judge(i)
    delta = {k: b["events"][k] - a["events"][k] if k in a["events"] and k in b["events"] else None
             for k in DWELL}
    return dict(source_case_id=key, episode_id=folder.name, mujoco_record_sha256=case["record_sha256"],
                isaac_expert_sha256=checksum, first_difference=first_difference(m, i),
                mujoco=a, isaac=b, event_delta_ticks=delta)


def review(records, roots):
    matches = pilots(roots)
    cases = [review_case(records, matches, layout, seed) for layout, seed in SEEDS]
    return dict(scope="B01 archived signal diagnostic", formal_pair=False,
                peer_reference=PEER + ":benchmark/pairing/shared/intervals.py",
                inputs="Stage 3 rule and Isaac pilot expert, evidence.samples RLE",
                limits=["No paired READY or shared action trace. Controllers and contact extraction can differ.",
                        "No reintegration or raw contact reconstruction. No physics attribution or score.",
                        "A04/H06/D03 peer archives lack complete per-tick signals."],
                clock="500 Hz, zero-based [tick,tick+1), events exclusive. No time shifts.",
                changes="[MuJoCo, Isaac], support 0=air, 1=cart, 2=A, 3=B, 4=other",
                event_delta_ticks="Isaac minus MuJoCo", dwell_ticks=DWELL, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="MuJoCo benchmark_release/stage3/records")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="sealed Isaac pilot roots")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = review(args.records, args.runs)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
