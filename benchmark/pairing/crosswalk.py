"""Offline, full-outer comparison of immutable rfb-paired-v1 runs.

Run python -B -m benchmark.pairing.crosswalk --mu DIR ... [--isaac DIR ...].
Checksums establish file integrity, not physical replay. Engineering thresholds
only annotate differences. They never change an engine's original verdict.
"""
import argparse
import csv
import math
import random
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

from .shared import wire as w

ROOT = Path(__file__).resolve().parents[2]
KEYS = w.KEYS + ("prompt_hash",)
COARSE = ("task", "layout", "seed", "variant", "replicate")
CELLS = ("both", "mujoco_only", "isaac_only", "neither", "unpaired", "invalid")
# Fixed before any peer data. Max absolute component error, except rotation.
TOL = dict(mass=.001, com=.001, com_world=.001, position=.005, pos=.005,
           inertia=1e-6, wxyz=.025, inertia_q=.025, friction=.01, size=.001,
           axis=.001, limits=.001, qpos=.001, qvel=.001, t0=.002, dt=1e-12,
           event_ticks=1)
CORE = ("implementation_hash", "controller_hash", "physics_hash", "asset_id",
        "physical_variant_id", "checks", "end_tick", "reason")
OUTCOMES = CORE + ("passed", "delivered", "isolated", "drive_enabled",
                   "alarm_tick", "off_tick", "alarm_to_off_ms", "stable_ticks",
                   "choice", "measured", "unit", "count", "protection", "triggered", "recovered",
                   "lift_tick", "dock_tick", "return_lift_tick", "kept_delta_m",
                   "longest_ticks", "events", "longest_valid_run", "margin_ticks",
                   "stop_actor", "terminated_safely", "termination", "claim")


def inputs(paths, engine, sources):
    indexed = {}
    for path in map(Path, paths):
        cfg, rows, digest = w.checked_run(path)
        w.require(cfg["engine"] == engine and rows, "wrong engine or empty run")
        plan = w.read(path / "plan.json")
        plan_hash = w.identity(plan)
        w.require(cfg.get("plan_hash", plan_hash) == plan_hash, "plan digest")
        planned = w.index(plan)
        ids = set()
        for row in rows:
            key = w.key(row)
            spec = planned[key]
            prompt = row.get("prompt_hash")
            w.require(isinstance(prompt, str) and prompt and spec.get("prompt_hash") == prompt,
                      "missing/inconsistent prompt_hash")
            eid = row.get("episode_id")
            w.require(isinstance(eid, str) and re.fullmatch(r"[\w-][\w.-]*", eid)
                      and not eid.endswith(".") and eid.casefold() not in ids
                      and spec.get("episode_id") == eid, "episode_id")
            ids.add(eid.casefold())
            pair = key + (prompt,)
            w.require(pair not in indexed, "duplicate pair key across runs")
            indexed[pair] = (row, path / "episodes" / eid, digest)
        sources.append(dict(engine=engine, path=str(path.resolve()), digest=digest,
                            plan_sha256=plan_hash, episodes=len(rows),
                            config={k: cfg.get(k) for k in ("contract_sha256", "version",
                                    "source_commit", "cpu", "configuration", "run_id")}))
    return indexed


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _check_initial(x):
    w.require(isinstance(x, dict) and x.get("world") == "RH/Z+" and
              _number(x.get("dt")) and abs(x["dt"]-.002) <= TOL["dt"] and
              _number(x.get("t0")), "initial world/dt/t0")
    w.require(type(x.get("neq")) is int and isinstance(x.get("supports"), list),
              "initial neq/supports")

    def vector(obj, k, n=None):
        v = obj.get(k)
        w.require(isinstance(v, list) and v and (n is None or len(v) == n)
                  and all(map(_number, v)), "initial " + k)
        if k in ("wxyz", "inertia_q"):
            w.require(abs(math.hypot(*v)-1) < 1e-5, "nonunit initial "+k)

    vector(x, "qpos")
    vector(x, "qvel")
    for key in ("robot_joints", "bodies"):
        items = x.get(key)
        w.require(isinstance(items, list) and items, "initial "+key)
        for item in items:
            w.require(isinstance(item, dict) and isinstance(item.get("name"), str),
                      "initial "+key+".name")
            if key == "robot_joints":
                w.require(item.get("type") is not None, "initial joint type")
                vector(item, "axis", 3)
                vector(item, "pos", 3)
                vector(item, "limits", 2)
                continue
            w.require(_number(item.get("mass")) and item["mass"] > 0, "initial mass")
            for k in ("com", "com_world", "inertia", "position"):
                vector(item, k, 3)
            vector(item, "wxyz", 4)
            vector(item, "inertia_q", 4)
            w.require(isinstance(item.get("collision"), list), "initial collision")
            for g in item["collision"]:
                w.require(g.get("type") is not None and "mesh" in g, "collision type/mesh")
                for k in ("size", "position", "friction"):
                    vector(g, k, 3)
                vector(g, "wxyz", 4)


def physical(a, b):
    """Match bodies by name. Joint order and geometry order are reported too."""
    diffs = []

    def walk(x, y, path, k):
        if w.encode(x) == w.encode(y):
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for name in sorted(set(x) | set(y)):
                p = path + "." + name
                if name not in x or name not in y:
                    diffs.append(dict(field=p, status="missing_mujoco" if name not in x
                                      else "missing_isaac"))
                else:
                    walk(x[name], y[name], p, name)
            return
        if isinstance(x, list) and isinstance(y, list):
            if k in ("bodies", "robot_joints"):
                for group in (x, y):
                    names = [z["name"] for z in group]
                    if not all(names) or len(set(names)) != len(names):
                        diffs.append(dict(field=path, status="ambiguous_names_by_index"))
                        break
                else:
                    if [z["name"] for z in x] != [z["name"] for z in y]:
                        diffs.append(dict(field=path, status="order_or_membership_differs"))
                    walk({z["name"]: z for z in x}, {z["name"]: z for z in y}, path, "")
                    return
            if k in ("wxyz", "inertia_q"):
                dot = abs(sum(i*j for i, j in zip(x, y)) / math.hypot(*x) / math.hypot(*y))
                error = 2 * math.acos(min(1., dot))
            elif k in TOL and len(x) == len(y) and all(map(_number, x+y)):
                error = max(abs(i-j) for i, j in zip(x, y))
            elif len(x) == len(y):
                for i, (u, v) in enumerate(zip(x, y)):
                    walk(u, v, f"{path}[{i}]", "")
                return
            else:
                diffs.append(dict(field=path, status="length_differs", lengths=[len(x), len(y)]))
                return
        elif k in TOL and _number(x) and _number(y):
            error = abs(x-y)
        else:
            diffs.append(dict(field=path, status="different", mujoco=x, isaac=y))
            return
        if error > 1e-12:
            diffs.append(dict(field=path, error=error, tolerance=TOL[k], mujoco=x, isaac=y,
                              status="outside" if error > TOL[k]+1e-12 else "within"))

    walk(a, b, "initial", "")
    return dict(first=next(iter(diffs), None), differences=diffs,
                first_outside=next((d for d in diffs if d["status"] != "within"), None))


def evidence(row, folder):
    for k in CORE:
        w.require(k in row and (k == "reason" or row[k] is not None), "missing "+k)
    w.require(isinstance(row["checks"], dict) and row["checks"] and
              all(type(v) is bool for v in row["checks"].values()), "checks")
    w.require(type(row["end_tick"]) is int and 0 <= row["end_tick"] <= row["limit_ticks"],
              "end_tick")
    init = w.read(folder / "initial.json")
    w.require(w.identity(init) == row["physics_hash"], "physics_hash")
    _check_initial(init)
    ev = w.records(folder / "events.jsonl")
    prev = 0
    for i, e in enumerate(ev):
        for f in w.FIELDS:
            w.require(f in e, f"event[{i}] missing {f}")
        w.require(e["episode_id"] == row["episode_id"] and type(e["tick"]) is int and
                  prev <= e["tick"] <= row["end_tick"] and e["phase"] in ("pre", "post")
                  and all(isinstance(e[f], str) and e[f] for f in
                          ("kind", "actor", "source", "unit", "raw_ref")), f"event[{i}] schema")
        prev = e["tick"]
    w.require(ev and ev[0]["tick"] == 0 and ev[0]["kind"] == "plan" and
              ev[-1]["kind"] == "terminate" and prev == row["end_tick"], "event coverage")
    w.identity(ev)  # reject non-finite JSON
    return init, ev


def semantic(e):
    value = e["value"]
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k != "request_id"}
    if e["kind"] == "retransmission":
        value = None
    return dict(kind=e["kind"], phase=e["phase"], actor=e["actor"], unit=e["unit"], value=value)


def timeline(a, b):
    """Compare per-index event semantics, stopping timing alignment at the first edit."""
    first = late = timing = None
    peak = 0
    for i, (x, y) in enumerate(zip_longest(a, b)):
        if not x or not y or w.encode(semantic(x)) != w.encode(semantic(y)):
            first = dict(index=i, mujoco=x, isaac=y)
            break
        dt = y["tick"]-x["tick"]
        peak = max(peak, abs(dt))
        if dt:
            d = dict(index=i, kind=x["kind"], ticks=[x["tick"], y["tick"]], delta_ms=2*dt)
            timing = timing or d
            if abs(dt) > TOL["event_ticks"]:
                late = late or d
    return dict(counts=[len(a), len(b)], first_semantic=first, first_timing=timing,
                first_outside_timing=late, peak_common_prefix_ms=2*peak)


def diagnose(r, left, right):
    x, y = left[0], right[0]
    r["differences"] = [k for k in OUTCOMES if (k in x or k in y)
                        and (k not in x or k not in y or x[k] != y[k])]
    r["missing_fields"] = {side: [k for k in OUTCOMES if k not in row]
                           for side, row in (("mujoco", x), ("isaac", y))}
    if not (x["valid"] and y["valid"]):
        r.update(cell="invalid", reason="insufficient_evidence_or_infra")
        return
    sides = []
    for side, (row, folder, _) in (("mujoco", left), ("isaac", right)):
        try:
            sides.append(evidence(row, folder))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            r.update(cell="invalid", reason="insufficient_evidence", error=f"{side}: {exc}")
            return
    (a, ev_a), (b, ev_b) = sides
    r["initial"] = physical(a, b)
    r["events"] = timeline(ev_a, ev_b)
    r["delta_ms"] = {k: scale*(y[k]-x[k]) if _number(x.get(k)) and _number(y.get(k)) else None
                     for k, scale in (("end_tick", 2), ("stable_ticks", 2), ("alarm_tick", 2),
                                      ("off_tick", 2), ("alarm_to_off_ms", 1),
                                      ("lift_tick", 2), ("dock_tick", 2), ("return_lift_tick", 2),
                                      ("longest_valid_run", 2), ("margin_ticks", 2))}
    for key in ("longest_ticks", "events"):
        u, v = x.get(key), y.get(key)
        if isinstance(u, dict) and isinstance(v, dict):
            for metric in sorted(set(u) | set(v)):
                r["delta_ms"][key+"."+metric] = (2*(v[metric]-u[metric])
                    if _number(u.get(metric)) and _number(v.get(metric)) else None)
    ca, cb = x["checks"], y["checks"]
    r["changed_checks"] = [k for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)]
    cell = ("both" if y["passed"] else "mujoco_only") if x["passed"] else (
        "isaac_only" if y["passed"] else "neither")
    r.update(cell=cell, reason=next(iter(r["changed_checks"]), None))


def intervals(rows):
    strata = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["cell"] in CELLS[:4]:
            k = tuple(r[f] for f in ("contract_sha256", "task", "policy_hash", "permissions",
                                     "prompt_hash", "budget", "clock", "limit_ticks"))
            strata[k][r["group_id"]].append(int(r["cell"] == "isaac_only") -
                                             int(r["cell"] == "mujoco_only"))
    result = []
    rng = random.Random(752)
    for k, groups in sorted(strata.items()):
        means = [sum(v)/len(v) for v in groups.values()]
        n = len(means)
        out = dict(zip(("contract_sha256", "task", "policy_hash", "permissions", "prompt_hash",
                        "budget", "clock", "limit_ticks"), k), groups=n,
                   pairs=sum(map(len, groups.values())), status="diagnostic_only")
        if n >= 10:
            draws = sorted(sum(rng.choices(means, k=n))/n for _ in range(2000))
            out.update(status="descriptive", difference=sum(means)/n, ci95=[draws[49], draws[1949]])
        result.append(out)
    return result


def compare(mu, isaac=()):
    sources = []
    a, b = inputs(mu, "mujoco", sources), inputs(isaac, "isaac", sources)
    w.require(a, "empty MuJoCo side")
    rows = []
    for key in sorted(set(a) | set(b)):
        left, right = a.get(key), b.get(key)
        r = dict(zip(KEYS, key))
        for side, item in (("mujoco", left), ("isaac", right)):
            r[side] = item and dict(source=item[2], **{k: item[0][k]
                                for k in ("episode_id", "valid", "mode", *OUTCOMES) if k in item[0]})
        if not (left and right):
            other = b if left else a
            near = [[f for f in KEYS if row[f] != r[f]]
                    for row, _, _ in other.values() if all(row[k] == r[k] for k in COARSE)]
            diff = min(near, key=lambda v: (len(v), v), default=[])
            reason = "missing_isaac" if left else "missing_mujoco"
            r.update(cell="unpaired", differences=diff, reason="different:"+",".join(diff)
                     if near else reason)
        else:
            diagnose(r, left, right)
        rows.append(r)
    cells = Counter(r["cell"] for r in rows)
    by_config = defaultdict(Counter)
    strata = ("task", "variant", "policy_hash", "permissions", "prompt_hash", "budget",
              "limit_ticks", "clock", "contract_sha256")
    for row in rows:
        by_config[tuple(row[f] for f in strata)][row["cell"]] += 1
    table = [dict(zip(strata, k), cells={c: counts[c] for c in CELLS})
             for k, counts in sorted(by_config.items())]
    valid = sum(cells[c] for c in CELLS[:4])
    return dict(protocol=w.PROTOCOL, units=w.UNITS, sources=sources,
                status="pending_isaac" if not b else "compared" if valid else "no_valid_pairs",
                cells={k: cells[k] for k in CELLS}, valid_pairs=valid, outer=len(rows),
                reasons=dict(Counter(r["reason"] for r in rows if r["cell"] in CELLS[4:])),
                tolerance=TOL, delta="Isaac minus MuJoCo, 2 ms per tick",
                limitations="Controller, geometry, contact and timing can all differ. No solver attribution.",
                uncertainty="Equally weighted group means of available valid pairs. Bootstrap 2000, seed 752, n>=10.",
                by_config=table, clustered=intervals(rows), rows=rows)


def publish(report, root):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    folder = Path(root) / ("crosswalk-"+stamp+"-"+uuid.uuid4().hex[:10])
    folder.mkdir(parents=True)
    w.write(folder / "report.json", {k: v for k, v in report.items() if k != "rows"})
    w.lines(folder / "rows.jsonl", report["rows"])
    fields = (*KEYS, "cell", "reason", "mujoco", "isaac", "differences", "initial",
              "first_semantic", "first_timing", "delta_ms", "error")
    with (folder / "differences.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(fields)
        for row in report["rows"]:
            flat = dict(row, initial=row.get("initial", {}).get("first_outside"),
                        **row.get("events", {}))
            out.writerow([w.encode(v).decode().strip() if isinstance(v, (dict, list)) else v
                          for v in (flat.get(k) for k in fields)])
    (folder / "SHA256SUMS").write_bytes(w.sums(folder))
    digest = w.verify(folder, ready=False)
    (folder / "READY").write_text(digest+"\n", encoding="ascii")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", nargs="+", required=True, type=Path)
    ap.add_argument("--isaac", nargs="+", default=[], type=Path)
    args = ap.parse_args()
    report = compare(args.mu, args.isaac)
    print(publish(report, ROOT / "runs"), report["status"], report["cells"])


if __name__ == "__main__":
    main()
