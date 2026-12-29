"""Independent D01 recovery checks. Read raw physical state before claims.

Step k is the interval [k,k+1). A decision at tick t can see post-step t-1.
"""
from __future__ import annotations

import json
from pathlib import Path
import mujoco as mj
import numpy as np
from .public import SKILLS
from .signals import evaluate
from .signals.core import ARMS, Tape, first, longest, need, norm, runs, tail


COMMON = ("initial_support", "no_interference", "stationary_end", "stable_release",
          "agv_arrival", "drive_edges", "loaded_before_start", "actual_motion",
          "grip_sequence", "dual_pad_lift")
DELIVERY = ("window_rim_stop", "observed_rim", "stopped_in_window", "ready_for_pickup")


def read(folder, name):
    return json.loads((folder/name).read_bytes())


def grade(folder, signals_result):
    """A missing channel cannot establish an autonomous recovery."""
    try:
        folder = Path(folder)
        tape = Tape(folder)
        need(tape.code == "D01", "recovery requires D01")
        if signals_result.get("hashes") != tape.hashes:
            # Never reuse checks from another tape for a semantic mutation.
            signals_result = evaluate(tape)
        if signals_result["status"] == "invalid":
            raise ValueError("invalid physical measurements")
        spec = read(folder, "spec.json")
        need((spec["code"],spec["layout"],spec["seed"]) == tape.key, "wrong case")
        spec_fault = spec["fault"]
        need(spec_fault in ("normal","short","jam"), "invalid fault schedule")
        physical = reconstruct(tape, signals_result, spec)
        messages = [json.loads(x) for x in (folder/"public.jsonl").read_bytes().splitlines()]
        report = read(folder, "expert.json")
        events = [json.loads(x) for x in (folder/"events.jsonl").read_bytes().splitlines()]
        if "public_actions" not in report and report.get("status")=="protocol_error":
            report=dict(report,public_actions=[e["value"] for e in events if e["kind"]=="receipt"],
                        termination="controller_exception")
        return assess(physical,spec,messages,report,events)
    except (KeyError, FileNotFoundError) as exc:
        return dict(status="insufficient_evidence",passed=None,metrics={},checks={},
                    reasons=[f"missing {exc}"])
    except (ValueError,TypeError,IndexError,OSError,AttributeError) as exc:
        return dict(status="invalid",passed=None,metrics={},checks={},
                    reasons=[f"{type(exc).__name__}: {exc}"])


def blocked_samples(q, velocity, drive, actual_target, limit, clear):
    """One uninterrupted run, including real drive demand and retention."""
    return ((drive == 1) & (abs(velocity) < .004) & clear &
            (abs(q-limit)<.0005) & (actual_target > q))


def failed_press(attempts, first_start, drive, depth):
    if not attempts:
        return None
    a,b,peak = attempts[0]
    until = first_start if first_start is not None else len(depth)
    if (0 < peak < .004 and b <= until and not drive[a:b].any()
            and np.any(depth[b:until] < .001)):
        return a,b
    return None


def reconstruct(t, signals, spec):
    """No policy trace, legacy checks or reported fault path enters this step."""
    drive = t.data["belt_drive"]
    q, velocity = t.q[:,19], t.v[:,19]
    # Occupancy and motor latch are distinct. Check the actual carrier and
    # pad contacts; no inference from a delivery receipt or motor target.
    roll = t.other("payload")
    supported = t.hit(roll == t.ids["tray"])
    touched = np.logical_or.reduce([t.fingers(roll,arm)[1] for arm in ARMS])
    p, v = t.obj("payload")
    stopped = abs(velocity)<.004
    quiet = (norm(v[:,:3])<.015) & (norm(v[:,3:])<.13)
    stable = supported & ~touched & stopped & (drive==0) & quiet
    starts = np.flatnonzero((drive==1) & (np.r_[0,drive[:-1]]==0))
    stops = np.flatnonzero((drive==0) & (np.r_[0,drive[:-1]]==1))
    first_start = int(starts[0]) if len(starts) else None
    last_stop = int(stops[-1]) if len(stops) else None
    strokes = signals["metrics"]["strokes"]
    # A real failed press has pad-cap contact and positive measured travel,
    # no effective edge, and a complete spring return before another press.
    attempts = [(a,b,h) for key,a,b,h in strokes if key == 0 and h > 0.]
    short = failed_press(attempts,first_start,drive,t.q[:,20])
    # The carrier actually reaches the configured mechanical travel limit,
    # remains stationary there under load, and receives positive drive demand.
    limit = float(spec["trigger"])
    blocked = blocked_samples(q,velocity,drive,t.data["drives"][:,0,19],limit,
                              supported & ~touched)
    stall = next(((a,b) for a,b in runs(blocked) if b-a >= 170),None)
    onset = stall[0] if stall else None
    still_at_stop = bool(stall and last_stop is not None and stall[1] == last_stop)
    s = t.model
    d = mj.MjData(s)
    d.qpos[:] = t.q[-1]
    mj.mj_kinematics(s,d)
    left, right = [d.body(a+"_tool").xpos.copy() for a in ARMS]
    clear = bool(left[0]<-.75 and right[0]>.75 and min(left[2],right[2])>1.1)
    isolated = bool(still_at_stop and clear and tail(stable)>=250
                    and not touched[onset:].any() and q[-1]<=limit+.0005)
    tests = signals["checks"]
    for test in COMMON + (() if spec["fault"] == "jam" else DELIVERY):
        if tests[test] is None:
            raise KeyError(test)
    checks = {name:bool(tests[name]) for name in COMMON}
    checks["forward_then_stopped"] = bool(len(starts) and len(stops) and
                                             last_stop > first_start and not (drive<0).any())
    delivery = all(tests.get(k) is True for k in DELIVERY)
    metrics = dict(steps=t.n, first_start_tick=first_start, stop_tick=last_stop,
                   attempts=len(attempts), first_travel_m=attempts[0][2] if attempts else None,
                   short_start_tick=short[0] if short else None,
                   short_end_tick=short[1] if short else None,
                   stall_tick=onset, stall_ticks=longest(blocked), powered_until_stop=still_at_stop,
                   stable_tail_ticks=tail(stable), residual_drive=bool(drive[-1]),
                   arms_clear=clear, delivered=bool(delivery and all(checks.values())),
                   isolated=isolated, system_stopped=bool(stopped[-1] and not drive[-1]),
                   withdraw_m=[left.tolist(),right.tolist()],
                   stop_latency_ms=(last_stop-onset)*2 if still_at_stop else None)
    if spec["fault"] == "jam":
        checks.update(powered_stall=still_at_stop, withdrawal=clear,
                      isolated=isolated, original_on_tray=bool(supported[-1]))
    else:
        checks.update({key:bool(tests[key]) for key in DELIVERY})
    ray = t.data["rim_hit"]
    last = np.maximum.accumulate(np.where(ray!=-2,np.arange(t.n),-1))
    return dict(checks=checks,metrics=metrics,drive=drive,q=q,velocity=velocity,
                last_ray=last, hit=ray==t.ids["rim_x1"], supported=supported)

def _stopped_by_protection(physical, report):
    """Certify the independent takeover against consecutive raw samples."""
    records = report.get("protection", [])
    if not records:
        return False
    if len(records) != 1 or report.get("termination") != "protection":
        return False
    row = records[0]
    start = row.get("tick")
    n = len(physical["drive"])
    if row.get("reason") != "powered_stall_900" or type(start) is not int or not 900<=start<n:
        return False
    pre, post = row.get("before",{}),row.get("after",{})
    if post.get("tick") != n or not pre.get("drive") or post.get("drive") != 0:
        return False
    drive = physical["drive"]
    speed = physical["velocity"]
    if not ((drive[start-900:start] == 1) & (abs(speed[start-900:start]) < .004)).all():
        return False
    for index,reference in ((start-1,pre),(n-1,post)):
        if (reference.get("drive") != int(drive[index])
                or reference.get("travel_m") != float(physical["q"][index])
                or reference.get("speed") != float(speed[index])):
            return False
    return bool(abs(speed[-1])<.004)


def _intervention(events, spec, metrics):
    """The presence of a schedule or a control event alone is insufficient."""
    fault = spec["fault"]
    if fault=="normal":
        return None, None, None
    event = "stroke_limited" if fault=="short" else "feed_limited"
    applied = next((r["tick"] for r in events if r["kind"]==event and r["actor"]=="device"),None)
    observed = metrics["short_start_tick"] if fault=="short" else metrics["stall_tick"]
    if applied is None:
        reason = "no_start_attempt" if not metrics["attempts"] else "device_not_reached"
    elif observed is None:
        reason = "actuation_without_physical_witness"
    elif fault == "short" and applied > observed:
        reason = "stroke_precedes_injection"
    elif fault == "jam" and not observed <= applied <= observed+170:
        reason = "stall_timing_mismatch"
    else:
        reason = None
    return applied, reason is None, reason


def assess(physical, spec, messages, report, events=None):
    checks = dict(physical["checks"])
    m = dict(physical["metrics"])
    n = m["steps"]
    fault = spec["fault"]
    actions = report["public_actions"]
    claim = report["claim"]
    protection = bool(report["protection"])
    terminate = report["termination"]
    confirmed = _stopped_by_protection(physical,report)
    if events is not None:
        interventions = [e for e in events if e.get("kind") == "takeover"]
        releases = [e for e in events if e.get("kind") == "takeover_end"]
        protection |= bool(interventions or releases)
        confirmed = (confirmed and len(interventions) == len(releases) == 1 and
                     interventions[0]["tick"] == report["protection"][0]["tick"] and
                     interventions[0]["actor"] == releases[0]["actor"] == "protection" and
                     releases[0]["tick"] == n)
    requests = {}
    for message in messages:
        r = message["request"]
        rid = r["request_id"]
        if rid in requests:
            need(requests[rid]["request"] == r, "conflicting retransmission")
        else:
            requests[rid] = message
    receipts = {a["request_id"]:a for a in actions}
    need(len(receipts)==len(actions), "duplicate action receipt")
    interrupted = ((confirmed or terminate=="controller_exception") and len(requests) == 1+len(receipts)
                   and list(receipts) == list(requests)[:-1])
    trace_ok = interrupted or list(receipts) == list(requests)
    protocol_ok = True
    commit_ok = True
    sensor_ok = True
    last_end = 0
    retry = False
    seen_miss = seen_stall = seen_stop = arrival = None
    effective = m["first_start_tick"]
    stop = m["stop_tick"]
    onset = m["stall_tick"]
    missed = m["short_end_tick"]
    previous = None
    for seq, (rid,row) in enumerate(requests.items()):
        req,obs = row["request"],row["obs"]
        receipt = receipts.get(rid)
        if receipt is not None:
            begin,end = receipt["start_tick"],receipt["end_tick"]
        elif interrupted and seq == len(requests)-1:
            # The protection handler interrupted an in-flight command. There
            # was no completion receipt for this attempt. Never invent one.
            begin,end = row["submit_tick"],report["protection"][0]["tick"] if confirmed else n
        else:
            trace_ok = False
            continue
        sample = obs["sampled_tick"]
        need(all(type(t) is int for t in (begin,end,sample)) and
             0 < sample <= begin <= end <= n, "receipt/sampling tick out of range")
        idx = sample-1
        commit_ok &= (last_end <= sample <= obs["delivered_tick"] <= begin and
                      begin == row["submit_tick"] == sample+row["wait_ticks"])
        last_end = end
        protocol_ok &= (seq == req["obs_seq"] == obs["obs_seq"] and
                        obs["receipt"] == previous and
                        (req["op"] in ("observe","finish","abort") or
                         (req["op"] == "act" and req["skill"] in SKILLS["D01"] and req["args"] == {})) and
                        (receipt is None or (req.get("skill",req["op"]) == receipt["action"] and
                         receipt["status"] == "completed")))
        previous = receipt
        s = obs["sensors"]
        drive = bool(physical["drive"][idx])
        still = bool(abs(physical["velocity"][idx]) < .004)
        x = round(float(physical["q"][idx]) - .242,6)
        rim = int(physical["last_ray"][idx])
        seen = None if rim<0 else bool(physical["hit"][rim])
        sensor_ok &= (s["drive_enabled"] is drive and still is s["motion_stopped"]
                      and s["rim_visible"] is seen
                      and s["optical_latched"] is bool(physical["hit"][:sample].any())
                      and s["rim_sample_tick"] == (None if rim < 0 else rim + 1)
                      and s["on_tray"] is bool(physical["supported"][idx])
                      and s["speed_mm_s"] == round(float(physical["velocity"][idx])*1000)
                      and s["encoder_mm"] == round(x*1000)
                      and s["center_in_pick_window"] is bool(.253<x<.405))
        if (missed is not None and sample >= missed and not drive and still and
                (effective is None or idx < effective)):
            if seen_miss is None:
                seen_miss = sample
            if effective is not None and begin <= effective < end and req["op"] == "act":
                retry = receipt is not None and receipt["status"] == "completed"
        if (onset is not None and idx >= onset+169 and drive and still
                and (stop is None or idx < stop) and seen_stall is None):
            seen_stall = sample
        if stop is not None and idx >= stop and not drive and still and seen_stop is None:
            seen_stop = sample
        if s["optical_latched"] and arrival is None:
            arrival = sample
    terminal = next(reversed(requests.values()))["request"] if requests else {}
    triggered_at,triggered,untriggered_reason = _intervention(events or [],spec,m)
    checks.update(request_receipt_pairing=trace_ok, action_permissions=protocol_ok,
                  causal_clock=commit_ok and (last_end == n or interrupted),
                  truthful_sensor_readback=sensor_ok,
                  within_budget=len(requests) <= spec["budget"] and n <= spec["deadline"],
                  no_takeover=not protection, takeover_evidence=not protection or confirmed,
                  truthful_claim=((claim == "isolated" and m["isolated"]) or
                                  (claim == "delivered" and m["delivered"])),
                  terminal_claim=(
                      terminate == "finish" and terminal.get("op") == "finish"
                      and terminal.get("claim") == claim ==
                      ("isolated" if fault == "jam" else "delivered")))
    if fault == "jam":
        checks.update(stall_observed=seen_stall is not None,
                      stopped_rechecked=seen_stop is not None and seen_stall is not None
                      and seen_stop > seen_stall)
    if fault != "normal":
        checks["scheduled_intervention_confirmed"] = triggered
    if fault == "short":
        checks["insufficient_stroke"] = missed is not None
    if fault != "jam":
        checks["arrival_confirmed"] = arrival is not None and seen_stop is not None
    passed = all(checks.values())
    m.update(fault=fault, triggered=triggered, claim=claim, termination=terminate,
             takeover=protection, takeover_confirmed=confirmed, rounds=len(requests),
             interrupted_request=next(reversed(requests)) if interrupted else None,
             pre_takeover_tick=report["protection"][0]["tick"] if confirmed else None,
             intervention_tick=triggered_at, not_triggered_reason=untriggered_reason,
             recovery_eligible=(fault=="short" and triggered), miss_observed_tick=seen_miss,
             stall_observed_tick=seen_stall, stop_observed_tick=seen_stop,
             arrival_observed_tick=arrival, retry_after_observation=retry,
             false_stop=bool(fault!="jam" and claim=="isolated"),
             autonomous_recovery=(bool(passed and retry and not protection
                                       and spec["policy"]!="open_loop")
                                  if fault=="short" and triggered else None),
             shutdown_after_observation_ms=(2*(stop+1-seen_stall)
                                            if stop is not None and seen_stall is not None else None))
    reasons = [key for key,value in checks.items() if not value]
    return dict(status="pass" if passed else "fail", passed=passed, metrics=m, checks=checks,
                reasons=reasons)

def prefix(folders):
    """Compare three public streams with the same scenario, policy and clock.

    Only opaque nonce fields are normalised. Controller timing, observations,
    statuses and actions are otherwise compared verbatim.
    """
    def scrub(x):
        if isinstance(x,dict):
            return {k:scrub(v) for k,v in x.items() if k != "request_id"}
        if isinstance(x,list):
            return [scrub(v) for v in x]
        return x

    def difference(a,b,root=""):
        if type(a) is type(b) and a == b:
            return None
        if isinstance(a,dict) and isinstance(b,dict):
            for key in sorted(set(a)|set(b)):
                if key not in a or key not in b:
                    return dict(field=root+key, normal=a.get(key), perturbation=b.get(key))
                diff = difference(a[key],b[key],root+key+".")
                if diff:
                    return diff
        return dict(field=root.rstrip("."),normal=a,perturbation=b)

    reference = None
    streams = {}
    offsets = {}
    triggers = {}
    for folder in map(Path,folders):
        spec = read(folder,"spec.json")
        identity = {k:spec[k] for k in ("group_id","policy","variant","budget","rho","deadline",
                                       "replicate","profile","delay_ms")}
        need(spec["code"]=="D01" and reference in (None,identity),"unmatched public prefix")
        reference = identity
        fault = spec["fault"]
        need(fault not in streams,"duplicate branch")
        offsets[fault] = read(folder,"input.json")["offset_m"]
        messages = [json.loads(line) for line in (folder/"public.jsonl").read_bytes().splitlines()]
        streams[fault] = [scrub(dict(obs=m["obs"],request=m["request"])) for m in messages]
        events = [json.loads(line) for line in (folder/"events.jsonl").read_bytes().splitlines()]
        triggers[fault] = next((e["tick"] for e in events
                                 if e["kind"] in ("stroke_limited","feed_limited")),None)
    need(set(streams)=={"normal","short","jam"},"expected complete three-way comparison")
    rows = {}
    for fault in ("short","jam"):
        lhs,rhs = streams["normal"],streams[fault]
        n = min(len(lhs),len(rhs))
        prior = next((i for i in range(n) if lhs[i]!=rhs[i]),n)
        when = rhs[prior]["obs"]["sampled_tick"] if prior<len(rhs) else None
        before = triggers[fault]
        diff = difference(lhs[prior],rhs[prior]) if prior<n else None
        action = next((i for i in range(n) if lhs[i]["request"] != rhs[i]["request"]),None)
        rows[fault] = dict(equal_rounds=prior, first_difference=diff,
                           first_changed_request_seq=action, first_distinct_observation_tick=when,
                           actuation_tick=before,
                           no_prior_difference=(bool(when is None or when>=before)
                                                if before is not None and prior else None))
    return dict(identity=reference, offsets_m=offsets, comparison=rows)
