"""Read-only diagnostics of captured public channels in one or more regrade views.

python -B -m paired_isaac.diagnose runs/grades1 runs/grades2

Writes JSON to stdout. This is a trace comparison, not a new physical grade.
Physical findings come from the independent regrade, never from a receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

WEIGHTS = {"C04": ("m045", "m075"), "H02": ("left_light", "right_light")}
FAULTS = ("normal", "short", "jam")
CONTROLS = ("open_loop", "masked", "category")
ROUTES = {"m045": ("pick", "reloaded"), "m075": ("retain", "retained"),
          "left_light": ("pick_left", "rejected_left"), "right_light": ("pick_right", "rejected_right")}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def first(a, b, path=""):
    """Return the first unequal leaf, preserving JSON types and key presence."""
    if type(a) is type(b):
        if isinstance(a, (dict, list)):
            if isinstance(a, list):
                keys = range(max(len(a), len(b)))
                left, right = dict(enumerate(a)), dict(enumerate(b))
            else:
                keys = sorted(set(a) | set(b))
                left, right = a, b
            for k in keys:
                where = f"{path}.{k}".strip(".")
                if k not in left or k not in right:
                    return dict(field=where, missing="left" if k not in left else "right",
                                left=left.get(k), right=right.get(k))
                diff = first(left[k], right[k], where)
                if diff:
                    return diff
            return None
        if a == b:
            return None
    return dict(field=path, left=a, right=b)


def difference(a, b, part=None):
    for i in range(max(len(a), len(b))):
        pair = [s[i] if i < len(s) else None for s in (a, b)]
        lhs, rhs = [p.get(part) if p and part else p for p in pair]
        diff = first(lhs, rhs, part or "")
        if diff:
            return dict(seq=i, sampled_ticks=[p["obs"]["sampled_tick"] if p else None for p in pair],
                        **diff)
    return None


def trace(messages, actions, events):
    """Check nonce binding before normalizing just the two transport fields."""
    frames, audit, errors = [], [], []
    requests = {}
    receipts = {a["request_id"]: a for a in actions}
    if len(receipts) != len(actions):
        errors.append("duplicate receipt")
    previous = None
    for m in messages:
        r, obs = m["request"], m["obs"]
        rid = r["request_id"]
        if rid in requests:
            if requests[rid] != r:
                errors.append("conflicting retransmission")
            continue
        i = len(requests)
        requests[rid] = r
        a = receipts.get(rid)
        label = r.get("skill", r["op"])
        sample = obs["sampled_tick"]
        if (obs["receipt"] != previous or obs["obs_seq"] != i or r["obs_seq"] != i or
                (a is not None and (a["action"] != label or a["start_tick"] != m["submit_tick"]))):
            errors.append(f"receipt binding at {i}")
        if (obs["tick"] != sample or obs["delivered_tick"] != sample or
                sample + m["wait_ticks"] != m["submit_tick"] or m["age_ticks"] != m["wait_ticks"] or
                not m["request_ns"] <= m["returned_ns"] <= m["submit_ns"]):
            errors.append(f"clock at {i}")
        frame = dict(obs=dict(obs), request=dict(r))
        frame["request"].pop("request_id")
        if obs["receipt"] is not None:
            frame["obs"]["receipt"] = dict(obs["receipt"])
            frame["obs"]["receipt"].pop("request_id", None)
        frames.append(frame)
        audit.append(dict(seq=i, action=label, sampled_tick=sample, delivered_tick=obs["delivered_tick"],
                          latency_ms=(m["returned_ns"]-m["request_ns"])/1e6,
                          age_ticks=m["age_ticks"], submit_tick=m["submit_tick"],
                          start_tick=a["start_tick"] if a else None, end_tick=a["end_tick"] if a else None,
                          status=a["status"] if a else "no_receipt", error=a.get("error") if a else None))
        previous = a
    if [e["value"] for e in events if e["kind"] == "request"] != list(requests.values()):
        errors.append("request events")
    if [e["value"] for e in events if e["kind"] == "receipt"] != actions:
        errors.append("receipt events")
    interrupted = bool(events and any(e["kind"] == "takeover" for e in events))
    if list(receipts) != list(requests) and not (interrupted and list(receipts) == list(requests)[:-1]):
        errors.append("missing or extra receipt")
    return dict(frames=frames, audit=audit, errors=errors, events=events)


def load(folder, row):
    eid = row["episode_id"]
    if not eid or Path(eid).name != eid or eid in (".", ".."):
        raise ValueError("invalid episode path")
    d = folder/"evidence"/eid
    if canonical(read(d/"episode.json")) != canonical(row):
        raise ValueError("episode table mismatch " + eid)
    spec = read(d/"spec.json")
    if any(spec[k] != row[k] for k in ("episode_id", "variant", "fault", "group_id", "policy", "replicate")):
        raise ValueError("spec mismatch " + eid)
    data = dict(row=row, trigger_m=spec.get("trigger"), source=folder.name,
                offset_m=row.get("physics", {}).get("offset_m"), frames=[], audit=[], events=[], errors=[])
    if row["executed"]:
        def lines(name):
            return [json.loads(x) for x in (d/name).read_bytes().splitlines()]
        events=lines("events.jsonl")
        report=read(d/"expert.json")
        actions=report.get("public_actions")
        if actions is None and report.get("status")=="protocol_error":
            actions=[e["value"] for e in events if e["kind"]=="receipt"]
        data.update(trace(lines("public.jsonl"),actions,events))
        if report.get("status")=="protocol_error":
            data["errors"].append("execution interrupted before a complete public transcript")
        if not data["frames"]:
            data["errors"].append("empty public channel")
    else:
        data["errors"].append("no execution")
    return data


def common(data):
    r = data["row"]
    return dict(episode_id=r["episode_id"], source=data["source"], offset_m=data["offset_m"],
                status=r["status"], passed=r["passed"], reasons=r["reasons"], signal_passed=r.get("signal_passed"),
                claim=r.get("metrics", {}).get("claim"), trace_errors=data["errors"], actions=data["audit"])


def scale_boundary(data):
    """First observation containing a successful weigh receipt, even if the scale is masked."""
    return next((i for i, f in enumerate(data["frames"])
                 if (f["obs"]["receipt"] or {}).get("action") == "weigh"
                 and f["obs"]["receipt"]["status"] == "completed"), None)


def scale_prefix(data, cross=False):
    # Include all public clocks and receipts on the decision frame itself.
    # Exclude the choice made after seeing that frame.
    n = scale_boundary(data)
    if n is None:
        return None
    prefix = []
    for i, f in enumerate(data["frames"][:n+1]):
        obs = dict(f["obs"])
        sensors = obs["sensors"] = dict(obs["sensors"])
        if i == n or (cross and sensors.get("scale_g") is None):
            sensors.pop("scale_g", None)
        prefix.append(dict(obs=obs) if i == n else dict(obs=obs, request=f["request"]))
    return prefix


def weight(data):
    r, frames = data["row"], data["frames"]
    m = r.get("metrics", {})
    seq = scale_boundary(data)
    masked = r["policy"] in ("masked", "category")
    scales = [f["obs"]["sensors"].get("scale_g") for f in frames]
    hidden = all("scale_g" not in f["obs"]["sensors"] for f in frames)
    early = any(v is not None for v in scales[:seq])
    value = scales[seq] if seq is not None else None
    channel = (hidden if masked else value is not None) and not early and seq is not None
    choice = data["audit"][seq]["action"] if seq is not None else None
    target, claim = ROUTES[r["variant"]]
    checks = r.get("checks", {})
    physical = ("weight_routing", "weight_accuracy", "weigh_after_settle") if r["task"] == "C04" else (
        "heavy_retained", "light_removed", "weight_order", "scale_window")
    return dict(**common(data), reveal_seq=seq, scale_g=value, scale_masked=masked,
                scale_channel_ok=channel, early_scale=early, choice=choice, expected_choice=target,
                correct_choice=choice == target, expected_claim=claim, correct_claim=m.get("claim") == claim,
                measured={k:m[k] for k in ("force_N", "scale_g", "observed_light", "retained_shift_m",
                                          "mass_g", "mass_kg", "final_xyz_m") if k in m},
                outcome={k:checks.get(k) for k in physical})


def weight_pair(a, b, cross=False):
    left, right = weight(a), weight(b)
    pre = [scale_prefix(d, cross) for d in (a,b)]
    full = [d["frames"] for d in (a,b)]
    available = None not in pre
    diff = difference(*pre) if available else None
    clean = available and all(not d["trace_errors"] and d["scale_channel_ok"] for d in (left,right))
    return dict(same_station=a["offset_m"] == b["offset_m"],
                prefix_sha256=[digest(p) if p is not None else None for p in pre],
                no_early_cue=(diff is None and clean) if available else None,
                first_prefix_difference=diff, first_public_difference=difference(*full, part="obs"),
                first_changed_request=difference(*full, part="request"),
                changes_choice=left["choice"] != right["choice"] if available else None)


def recovery(data):
    r, actions, events = data["row"], data["audit"], data["events"]
    m = r.get("metrics", {})
    fault = r["fault"]

    def event(name, enabled=None):
        return next((e["tick"] for e in events if e["kind"] == name and
                     (enabled is None or e["value"]["drive_enabled"] is enabled)), None)

    def post(name):
        # A zero-based physical sample k completes at public time k+1.
        value = m.get(name)
        return value + 1 if value is not None else None

    requested = [a for a in actions if a["action"] == "start"]
    stop = next((a for a in actions if a["action"] == "stop"), None)
    retry = requested[1] if len(requested) >= 2 else None
    decision = retry if fault == "short" else stop
    enable, disable = post("first_start_tick"), post("stop_tick")
    applied = enable if fault == "short" else disable
    key = {"short":"miss_observed_tick", "normal":"arrival_observed_tick", "jam":"stall_observed_tick"}[fault]
    observed = m.get(key)
    takeover = event("takeover")
    target = "start" if fault == "short" else "stop"
    role = "open_loop" if r["policy"] == "open_loop" else "feedback"
    actor = None
    if applied is not None:
        if takeover is not None and takeover < applied:
            actor = "protection"
        elif (decision and decision["status"] == "completed" and
              decision["start_tick"] < applied <= decision["end_tick"]):
            actor = role
        else:
            actor = "unattributed"
    trigger = event("stroke_limited" if fault == "short" else "feed_limited") if fault != "normal" else None
    first_still = next((f["obs"]["sampled_tick"] for f in data["frames"]
                        if f["obs"]["sensors"]["drive_enabled"] and f["obs"]["sensors"]["motion_stopped"]
                        and trigger is not None and f["obs"]["sampled_tick"] >= trigger), None)
    edges = [event("drive_edge", True), event("drive_edge", False)]
    return dict(**common(data), scheduled=fault, target_m=data["trigger_m"] if fault == "jam" else None,
                triggered=m.get("triggered"), not_triggered_reason=m.get("not_triggered_reason"),
                intervention_tick=trigger, event_physics_edges_agree=edges == [enable, disable],
                first_press_mm=None if m.get("first_travel_m") is None else m["first_travel_m"]*1000,
                short_contact_tick=post("short_start_tick"), short_contact_end_tick=m.get("short_end_tick"),
                stall_tick=post("stall_tick"), first_stationary_powered_observation_tick=first_still,
                stall_confirmed_tick=event("powered_stall"), optical_edge_tick=event("optical_edge"),
                drive_on_tick=enable, drive_off_tick=disable, observation_kind=key,
                observed_tick=observed, decision_for=target, decision=decision, effect_actor=actor,
                observed_to_effect_ms=(2*(applied-observed) if observed is not None and applied is not None else None),
                takeover_tick=takeover, takeover_end_tick=event("takeover_end"),
                recheck_tick=m.get("stop_observed_tick"), final_tick=r.get("steps"),
                outcome={k:m.get(k) for k in ("delivered", "isolated", "autonomous_recovery",
                       "system_stopped", "residual_drive", "takeover_confirmed", "termination")})


def branch(a, b):
    """Left is normal. Compare all observable messages before injection, not just sensors."""
    trigger = recovery(b)["intervention_tick"]
    streams = [d["frames"] for d in (a,b)]
    first_sensor = None
    for i, (l, r) in enumerate(zip(*streams)):
        diff = first(l["obs"]["sensors"], r["obs"]["sensors"], "obs.sensors")
        if diff:
            first_sensor = dict(seq=i, sampled_ticks=[l["obs"]["sampled_tick"],r["obs"]["sampled_tick"]], **diff)
            break
    prior = [[f for f in frames if f["obs"]["sampled_tick"] < trigger]
             for frames in streams] if trigger is not None else None
    change = difference(*streams, part="request")
    # A missing request after protection is not a policy branch decision.
    chosen = None
    if change and change["seq"] < min(map(len,streams)):
        chosen = b["audit"][change["seq"]]
    return dict(same_station=a["offset_m"] == b["offset_m"],
                before_trigger_equal=(difference(*prior) is None and all(prior)
                                      and not a["errors"] and not b["errors"]) if prior else None,
                first_public_difference=difference(*streams, part="obs"),
                first_sensor_difference=first_sensor, first_changed_request=change,
                first_changed_decision=chosen)


def analyze_group(identity, by_policy):
    is_weight = identity["purpose"] == "weights"
    required = WEIGHTS[identity["task"]] if is_weight else FAULTS
    policies = {}
    for policy, streams in sorted(by_policy.items()):
        details = {k:(weight(d) if is_weight else recovery(d)) for k,d in streams.items()}
        missing = [k for k in required if k not in streams]
        group = policies[policy] = dict(episodes=details, missing=missing)
        valid = not missing and all(d["status"] in ("valid","timeout") and not d["trace_errors"]
                                    for d in details.values())
        group.update(valid_complete=valid,
                     both_or_all_passed=all(d["passed"] is True for d in details.values()) if valid else None)
        if is_weight and not missing:
            group["prefix"] = weight_pair(*(streams[k] for k in required))
            group["both_claims_correct"] = all(d["correct_claim"] for d in details.values()) if valid else None
            group["correct_choice_flip"] = all(d["correct_choice"] for d in details.values()) if valid else None
        elif not is_weight and "normal" in streams:
            group["prefix"] = {k:branch(streams["normal"], streams[k]) for k in FAULTS[1:] if k in streams}
    controls = CONTROLS if is_weight else ("open_loop",)
    versus = {}
    for mode in controls:
        if mode not in policies or "feedback" not in policies:
            continue
        rows = {}
        for key in required:
            if key not in by_policy["feedback"] or key not in by_policy[mode]:
                continue
            a,b = by_policy["feedback"][key],by_policy[mode][key]
            rows[key] = (weight_pair(a,b,cross=True) if is_weight else
                         dict(first_changed_request=difference(a["frames"],b["frames"],"request")))
            left, right = policies["feedback"]["episodes"][key], policies[mode]["episodes"][key]
            for field in ("passed", "signal_passed", "claim", "choice" if is_weight else "effect_actor"):
                rows[key][field] = [left[field],right[field]]
        versus[mode] = rows
    return dict(identity=identity, policies=policies, vs_feedback=versus,
                missing_policies=[k for k in ("feedback", *controls) if k not in policies])


def diagnose(paths):
    groups, sources, seen = {}, [], set()
    for folder in map(Path, paths):
        raw = (folder/"episodes.jsonl").read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if read(folder/"complete.json")["rows"] != sha:
            raise ValueError(f"bad episodes checksum {folder}")
        meta = read(folder/"metadata.json")
        sources.append(dict(view=folder.name, rows_sha256=sha, judge_sha256=meta["judge_sha256"],
                            contract_status=meta["contract_status"]))
        for line in raw.splitlines():
            r = json.loads(line)
            purpose = r["purpose"]
            if purpose not in ("weights","recovery"):
                continue
            if r["episode_id"] in seen:
                raise ValueError("duplicate episode " + r["episode_id"])
            seen.add(r["episode_id"])
            data = load(folder,r)
            scale = purpose == "weights"
            if r["clock"]["dt_s"] != .002 or (not scale and r["task"] != "D01"):
                raise ValueError("incompatible task or time step")
            key = r["variant" if scale else "fault"]
            if key not in (WEIGHTS[r["task"]] if scale else FAULTS):
                raise ValueError("unknown condition " + key)
            identity = {k:r[k] for k in ("purpose","task","layout","seed","group_id","replicate",
                        "budget","clock","controller_sha256","implementation_sha256","prompt_sha256")}
            permissions = dict(r["permissions"])
            allowed = r["policy"] not in ("masked","category")
            if permissions.pop("scale") is not allowed:
                raise ValueError("scale permission does not match the requested control")
            identity.update(permissions=permissions, contract_status=meta["contract_status"],
                            variant=None if scale else r["variant"], trigger_m=data["trigger_m"])
            _, by_policy = groups.setdefault(digest(identity), (identity,defaultdict(dict)))
            bucket = by_policy[r["policy"]]
            if key in bucket:
                raise ValueError("ambiguous pair condition " + r["episode_id"])
            if any(d["row"]["policy_hash"] != r["policy_hash"] for d in bucket.values()):
                raise ValueError("mixed policy versions")
            bucket[key] = data
    result = [analyze_group(*groups[k]) for k in sorted(groups)]
    metrics = defaultdict(lambda: defaultdict(int))
    for group in result:
        for mode,p in group["policies"].items():
            counts = metrics[group["identity"]["task"]+"/"+mode]
            counts["groups"] += 1
            counts["valid_complete"] += int(p["valid_complete"])
            counts["all_passed"] += int(p["both_or_all_passed"] is True)
            if "prefix" in p:
                field = "no_early_cue" if group["identity"]["purpose"] == "weights" else "before_trigger_equal"
                pairs = [p["prefix"]] if field == "no_early_cue" else p["prefix"].values()
                for pair in pairs:
                    counts["prefix_" + {True:"equal",False:"flagged",None:"unknown"}[pair[field]]] += 1
            for label in ("both_claims_correct","correct_choice_flip"):
                if label in p:
                    counts[label] += int(p[label] is True)
    return dict(sources=sources, episodes=len(seen), counts=metrics, groups=result,
                scope="Read-only diagnostics. No physics replay. Check judge versions in sources.",
                convention="Post-step ticks of 2 ms. Wall latency is private. Paired values are normal vs fault, "
                           "m045 vs m075 or left_light vs right_light. vs_feedback lists feedback first. "
                           "Only nonce fields normalized. Weigh prefixes retain the reveal receipt and clock, "
                           "omit that scale reading and action. Cross-policy prefixes also align absent/null scale. "
                           "Equal public prefixes apply to these recorded messages only.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grades", nargs="+", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(diagnose(args.grades), ensure_ascii=True, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
