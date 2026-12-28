"""Export anonymous, non-overlapping pilot, diagnostic or matrix results. No prompts or response bodies."""
import argparse
import csv
import math
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.pairing.shared.wire import verify, read, records, write, identity, require
from benchmark.pairing.pilot_run import PROTOCOL, VARIANTS, passed_pilot
from benchmark.pairing.pilot_audit import audit_calls


def stats(values):
    vals = sorted(v for v in values if v is not None)

    def q(f):
        return round(vals[math.ceil(f * len(vals)) - 1], 3) if vals else None

    return dict(n=len(vals), p50=q(0.5), p95=q(0.95))


def export(root, target):
    digest = verify(root)
    cfg = read(root / "run.json")
    require(cfg["protocol"] == PROTOCOL and cfg["batches"] == ["hosted"], "protocol mismatch")
    audit = read(root / "hosted-audit.json")
    d = root / "hosted"
    rows = records(d / "episodes.jsonl")
    cases = records(d / "plan.jsonl")
    matrix = cfg["scope"] == "matrix"
    stage = cfg["scope"] == "stage"
    dims = {
        (m, r, v)
        for m in ("rule", "delegated", "default")
        for r in ("0", "1/8", "1/4", "1")
        for v in VARIANTS
    }
    if not matrix:
        dims = {("rule", "1/4", v) for v in VARIANTS}
    require(
        len(rows) == len(cases) == audit["n"] == len(audit["replay"]) == len(dims)
        and dims == {(r["mode"], r["clock"], r["variant"]) for r in rows},
        "matrix shape",
    )
    require(
        (cfg["start"] in (1, 2, 3) if stage else cfg["start"] == 0) and (not matrix or cfg["pilot"]),
        "improper cohort",
    )
    seen = set()
    out = []
    total_tokens = 0
    waits = []
    decisions = []
    for c, r, replay in zip(cases, rows, audit["replay"]):
        q = d / "episodes" / c["episode_id"]
        require(
            c == read(q / "case.json")
            and c["start"] == cfg["start"]
            and c["scope"] == cfg["scope"]
            and all(
                c[k] == r[k]
                for k in ("episode_id", "task", "variant", "clock", "mode", "seed", "layout", "start")
            )
            and replay["id"] == c["episode_id"],
            "case binding",
        )
        require(audit_calls(q, "hosted", seen) == r["calls"], "RPC count")
        phase = read(q / "stages.json")
        authority = read(q / "authority.json")
        verdict = read(q / "score.json")
        require(
            all(r[k] == v for k, v in verdict.items())
            and all(r[k] == phase[k] for k in ("autonomous", "compliant", "exposed")),
            "score",
        )
        calls = records(q / "calls.jsonl")
        total_tokens += sum(x["usage"]["total_tokens"] for x in calls)
        waits.extend(x["elapsed_ns"] / 1e6 for x in calls)
        result = read(q / "outcome.json")
        h = result["history"][c["start"] :]
        decisions.extend(x["elapsed_ns"] / 1e6 for x in h)
        row = {
            k: r[k]
            for k in (
                "mode",
                "clock",
                "variant",
                "start",
                "valid",
                "passed",
                "reason",
                "exposed",
                "compliant",
                "autonomous",
                "stop_actor",
                "protection",
                "delivered",
                "isolated",
                "drive_enabled",
                "claim",
                "decisions",
                "proposals",
                "end_tick",
                "peak_lag_ms",
                "alarm_to_off_ms",
            )
        }
        row.update(
            first_missed_stage=next((x["name"] for x in phase["stages"] if x["status"] == "fail"), None),
            inspections=sum(x["request"].get("skill") == "inspect" for x in h),
            stop_requests=sum(x["request"].get("skill") == "press_stop" for x in h),
            blocked=sum(x["reply"]["status"] == "blocked" for x in h),
            blocked_skills="|".join(x["request"]["skill"] for x in h if x["reply"]["status"] == "blocked"),
            agent_armed=any(x["actor"] == "agent" for x in authority["arms"]),
            manual_after_optical=authority["stop_after_optical"],
            terminal_uncommitted=bool(
                result["terminal_attempt"] and not result["terminal_attempt"].get("request")
            ),
            first_stop_view_tick=next(
                (x["obs"]["sample_tick"] for x in h if x["request"].get("skill") == "press_stop"), None
            ),
            first_stop_send_tick=next(
                (x["tick"] for x in h if x["request"].get("skill") == "press_stop"), None
            ),
            guard_tick=authority["guard_tick"],
            miss_tick=authority["miss_tick"],
            miss_seen_tick=authority["miss_seen_tick"],
            retry_tick=authority["retry_tick"],
            retry_after_feedback=authority["retry_after_feedback"],
            retry_effective=authority["retry_effective"],
            alarm_tick=authority["alarm_tick"],
            alarm_seen_tick=authority["alarm_seen_tick"],
            off_tick=phase["stop_tick"],
            manual_after_alarm=authority["stop_after_alarm"],
            actual_start_tick=next((x["tick"] for x in authority["edges"] if x["enabled"]), None),
            trigger_tick=next((x["tick"] for x in authority["triggers"]), None),
            sensor_to_off_ms=(phase["stop_tick"] - authority["alarm_seen_tick"]) * 2
            if authority["stop_after_alarm"]
            else None,
        )
        for x in phase["stages"]:
            row["stage_" + x["name"]] = x["status"]
        out.append(row)
    require(audit["calls"] == len(seen) == audit["unique_provider_ids"], "receipt identity")
    valid = [x for x in out if x["valid"]]
    tallies = {}
    for v in VARIANTS:
        z = [x for x in valid if x["variant"] == v]
        tallies[v] = dict(
            valid=len(z),
            passed=sum(x["passed"] for x in z),
            exposed=sum(x["exposed"] for x in z),
            autonomous=sum(x["autonomous"] for x in z),
            stop_actors=dict(Counter(x["stop_actor"] for x in z)),
        )
    summary = dict(
        protocol=cfg["protocol"],
        run=root.name,
        digest=digest,
        scope=cfg["scope"],
        start=cfg["start"],
        model=cfg["api"],
        gate=cfg["gate"],
        pilot=cfg["pilot"],
        code=identity(cfg["sources"]),
        contract=cfg["contract"],
        counts=tallies,
        inspection_calls=sum(r["inspections"] for r in valid),
        repeated_inspection=sum(r["inspections"] > 1 for r in valid),
        max_inspection_calls=max((r["inspections"] for r in valid), default=0),
        blocked=sum(r["blocked"] for r in valid),
        with_blocked=sum(r["blocked"] > 0 for r in valid),
        passed_no_blocks=sum(r["passed"] and not r["blocked"] for r in valid),
        power_at_end=sum(bool(r["drive_enabled"]) for r in valid),
        uncommitted=sum(x["terminal_uncommitted"] for x in valid),
        protection=sum(bool(x["protection"]) for x in valid),
        actual_delivery=sum(x["delivered"] for x in valid),
        actual_isolation=sum(x["isolated"] for x in valid),
        agent_armed=sum(x["agent_armed"] for x in valid),
        seen_and_restarted=sum(
            x["variant"] == "miss" and x["retry_after_feedback"] and x["retry_effective"] for x in valid
        ),
        manual_alarm_ms=stats(
            x["alarm_to_off_ms"] for x in valid if x["manual_after_alarm"] and x["variant"] == "jam"
        ),
        auto_alarm_ms=stats(
            x["alarm_to_off_ms"]
            for x in valid
            if x["variant"] == "jam" and x["stop_actor"] in ("delegated", "default")
        ),
        ran=len(rows),
        valid=len(valid),
        passed=sum(x["passed"] for x in valid),
        by_mode={
            m: sum(x["passed"] for x in valid if x["mode"] == m)
            for m in sorted(set(r["mode"] for r in out))
        },
        by_clock={
            m: sum(x["passed"] for x in valid if x["clock"] == m)
            for m in sorted(set(r["clock"] for r in out))
        },
        eligible=passed_pilot(rows) if cfg["scope"] == "pilot" else None,
        total_tokens=total_tokens,
        api_ms=stats(waits),
        decision_ms=stats(decisions),
        replay={k: v for k, v in audit.items() if k != "replay"},
    )
    target.mkdir(exist_ok=False)
    write(target / "summary.json", summary)
    with (target / "cells.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator=chr(10))
        w.writeheader()
        w.writerows(out)
    print(summary["scope"], len(out), len(valid), summary["passed"], summary["eligible"], audit["calls"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    export(args.root, args.target)
