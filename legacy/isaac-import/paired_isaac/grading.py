"""Evidence first, then authority, public claim, replay and historical columns."""
from __future__ import annotations
import math
import numpy as np
from .plans import read,digest,canonical,WEIGHTS
from . import signals, recovery
from .public import INSTRUCTION,SKILLS
from .exchange import hashfile
from .channel import Ledger, StopEpisode

def _integer(v):
    return type(v) is int and 0<=v<2**63


def _duration(v):
    return type(v) in (float,int) and 0<=v<2**63 and math.isfinite(v)


def _timings(m,rho,start,commit,wait):
    """Check actual step boundaries in integer monotonic nanoseconds, without slack."""
    ticks=m["tick_timing_ns"]
    if not isinstance(ticks,list) or len(ticks)!=wait or (not rho and wait):
        return False
    prev=start
    for i,pair in enumerate(ticks,1):
        if not isinstance(pair,(tuple,list)) or len(pair)!=2:
            return False
        a,b=pair
        if not (_integer(a) and _integer(b) and prev<=a<=b<=commit
                and a>=start+i*int(2_000_000/rho)):
            return False
        prev=b
    return True


def valid_clock(rows,r,limits,*,version=None):
    """Recompute submission lag separately from the request-to-return decision latency."""
    errors=[]
    previous_ns=previous_tick=0
    rho=r.get("rho")
    lag=limits.get("max_tracking_error_ms")
    age=limits.get("max_observation_age_ticks")
    delay=r.get("delay_ms",0.)
    if not (_duration(rho) and rho in (0,.125,.25,1.) and _duration(lag) and _integer(age)
            and _duration(delay) and version in (None,"wall-v2")):
        return [("invalid_clock_configuration",0)]
    if not rows:
        return [("missing_clock_rows",0)]
    interval=int(2_000_000/rho) if rho else None
    expected=None
    for i,m in enumerate(rows):
        try:
            fmt=m.get("clock_version","legacy")
            if expected is None:
                expected=version or fmt
            if (fmt!=expected or fmt not in ("legacy","wall-v2") or
                    (fmt=="legacy" and ("tick_timing_ns" in m or "clock_version" in m))):
                errors.append(("clock_version",i))
            a,b,c=(m[k] for k in ("request_ns","returned_ns","submit_ns"))
            wait,observed,submit=(m[k] for k in ("wait_ticks","age_ticks","submit_tick"))
            obs=m["obs"]
            tick,delivered=obs["sampled_tick"],obs["delivered_tick"]
            counters=(a,b,c,wait,observed,submit,tick,delivered,obs.get("tick",tick))
            if not all(_integer(v) for v in counters) or not (
                    _duration(m["latency_ms"]) and _duration(m["tracking_error_ms"])):
                errors.append(("invalid_clock_field",i))
                continue
            if not (previous_ns<=a<=b<=c and previous_tick<=tick==obs.get("tick",tick)==delivered):
                errors.append(("nonmonotonic",i))
            previous_ns,previous_tick=c,submit
            due=(b-a)//interval if rho else 0
            latency=(b-a)/1e6
            drift=abs((c-a)*rho/1e6-wait*2)
            if abs(m["latency_ms"]-latency)>1e-6 or latency<delay:
                errors.append(("latency",i))
            if (submit!=tick+wait or wait!=observed or wait!=due or
                    abs(m["tracking_error_ms"]-drift)>1e-6 or drift>lag):
                errors.append(("tracking",i))
            if observed>age:
                errors.append(("stale",i))
            if fmt=="wall-v2" and not _timings(m,rho,a,c,wait):
                errors.append(("tick_timing",i))
        except (TypeError,KeyError,AttributeError,IndexError,OverflowError):
            errors.append(("invalid_clock_field",i))
    return errors


def audit_clock(rows,events,r,env,report):
    """Correlate fresh public decisions with private commits and any unsubmitted final wait."""
    interrupted=[e for e in events if e.get("kind")=="decision_interrupted"]
    errors=valid_clock(rows,r,env["clock_limits"],version=env.get("clock_version"))
    if not rows and interrupted and errors==[("missing_clock_rows",0)]:
        errors=[]
    if errors and any(name in ("invalid_clock_field","invalid_clock_configuration") for name,_ in errors):
        return errors
    try:
        stop=report["steps"]
        if not _integer(stop) or stop>r["deadline"] or report.get("terminal_tick",stop)!=stop:
            return [("invalid_terminal_tick",0)]
        commits=[e for e in events if e.get("kind")=="request"]
        receipts=[e for e in events if e.get("kind")=="receipt"]
        ids={}
        last=0
        for i,m in enumerate(rows):
            o,req=m["obs"],m["request"]
            n=len(ids)
            if (not all(_integer(o[k]) for k in ("tick","obs_seq","remaining_ticks","remaining_rounds"))
                    or o["obs_seq"]!=n or o["remaining_ticks"]!=r["deadline"]-o["tick"]
                    or o["remaining_rounds"]!=r["budget"]-n or o["tick"]<last
                    or m["submit_tick"]>stop):
                errors.append(("clock_budget",i))
            rid=req["request_id"]
            if rid in ids:
                if canonical(ids[rid])!=canonical(req):
                    errors.append(("duplicate_request",i))
                continue
            ids[rid]=req
            commit=commits[n]
            if (commit["episode_id"]!=r["episode_id"] or not _integer(commit["tick"])
                    or commit["tick"]!=m["submit_tick"] or canonical(commit["value"])!=canonical(req)):
                errors.append(("commit_mismatch",i))
            last=commit["tick"]
            if n<len(receipts):
                event=receipts[n]
                receipt=event["value"]
                if (receipt["request_id"]!=rid or event["episode_id"]!=r["episode_id"]
                        or not all(_integer(v) for v in (receipt["start_tick"],receipt["end_tick"],event["tick"]))
                        or not (last==receipt["start_tick"]<=receipt["end_tick"]==event["tick"]<=stop)):
                    errors.append(("receipt_mismatch",i))
                last=receipt["end_tick"]
        if len(commits)!=len(ids) or len(receipts)>len(ids):
            errors.append(("commit_count",len(rows)))
        if (not interrupted and env.get("clock_version")=="wall-v2" and len(receipts)==len(ids)
                and last<stop and report.get("termination") in ("protection","physical_timeout")):
            errors.append(("unrecorded_interruption",len(rows)))
        if interrupted:
            e=interrupted[0]
            value=e["value"]
            sample=value["sampled_tick"]
            advanced=value["advanced_ticks"]
            a,b=value["request_ns"],value["interrupted_ns"]
            expected_fields={"request_ns","interrupted_ns","sampled_tick","advanced_ticks","obs_seq",
                             "reason","returned_ns","submit_ns"}
            if (len(interrupted)!=1 or e["episode_id"]!=r["episode_id"] or set(value)!=expected_fields
                    or (e["phase"],e["actor"],e["source"])!=("terminal","runner","runner")
                    or len(receipts)!=len(ids)
                    or (rows and sample!=last) or (not r["rho"] and advanced)
                    or (value["reason"]=="physical_timeout" and stop!=r["deadline"])
                    or not all(_integer(k) for k in (a,b,sample,advanced,value["obs_seq"],e["tick"]))
                    or not (last<=sample<=sample+advanced==e["tick"]==stop)
                    or not ((rows[-1]["submit_ns"] if rows else 0)<=a<=b)
                    or value["obs_seq"]!=len(ids)
                    or value["returned_ns"] is not None or value["submit_ns"] is not None
                    or not isinstance(value["reason"],str) or not value["reason"]
                    or value["reason"]!=report.get("termination")):
                errors.append(("interruption_mismatch",len(rows)))
    except (KeyError,TypeError,IndexError,AttributeError,ValueError):
        errors.append(("missing_clock_evidence",len(rows)))
    return errors


def _timed_logs(folder,r,env,report):
    from .exchange import loads
    try:
        rows=[loads(line) for line in (folder/"public.jsonl").read_bytes().splitlines()]
        events=[loads(line) for line in (folder/"events.jsonl").read_bytes().splitlines()]
        errors=audit_clock(rows,events,r,env,report)
    except (OSError,ValueError,TypeError,AttributeError,RecursionError):
        return [],[("malformed_clock_log",0)],{}
    # Keep partial waits private. They have no return latency or submission timestamp.
    metrics=dict(clock_version=env.get("clock_version","legacy"),clock_rows=len(rows),
                 interrupted_waits=sum(e.get("kind")=="decision_interrupted" for e in events))
    if not any(t in ("invalid_clock_field","malformed_clock_log","invalid_clock_configuration") for t,_ in errors):
        for field in ("age_ticks","latency_ms","tracking_error_ms"):
            metrics[field]=[m[field] for m in rows]
    return rows,errors,metrics

def public_verdict(r,report,rows,physical):
    check={}
    code=r["code"]
    ledger=Ledger(r["budget"])
    actions=report["public_actions"]
    prev=0
    ok=True
    auth=True
    for m in rows:
        req=m["request"]
        try:fresh,_=ledger.accept(req)
        except StopEpisode:
            auth=False
            break
        if not fresh:continue
        n=len(ledger.entries)-1
        if n>=len(actions):return {"receipt_record":None},None
        act=actions[n]
        obs=m["obs"]
        t=obs["sampled_tick"]
        ok &= (obs["obs_seq"]==n and obs["instruction"]==INSTRUCTION[code] and
               obs["skills"]==list(SKILLS[code]) and obs["task"]==code and
               obs["remaining_rounds"]==r["budget"]-n and obs["remaining_ticks"]==r["deadline"]-t and
               obs["receipt"]==(actions[n-1] if n else None) and act["request_id"]==req["request_id"]
               and act["action"]==req.get("skill",req["op"])
               and prev<=t<=m["submit_tick"]==act["start_tick"]<=act["end_tick"]<=report["steps"])
        auth &= (req["op"]!="act" or req["skill"] in SKILLS[code]) and act["status"]=="completed"
        prev=act["end_tick"]
        ledger.receipt(act)
    ok &= prev==report["steps"] and len(actions)==len(ledger.entries)
    claim=report.get("claim")
    check.update(public_trace=bool(ok),authorized=bool(auth),no_takeover=not report.get("protection"),
                 finish_in_time=bool(rows and report["termination"]=="finish" and report["steps"]<=r["deadline"]
                 and rows[-1]["request"].get("claim")==claim))
    expected={"D01":"delivered","D06":"isolated","B01":"delivered"}.get(code)
    metrics=physical["metrics"]
    if code=="H02" and "observed_light" in metrics:
        expected={"load0":"rejected_left","load1":"rejected_right"}.get(metrics["observed_light"])
    if code=="C04" and "mass_g" in metrics:
        expected="retained" if metrics["mass_g"]>60 else "reloaded"
    check["accurate_claim"]=expected==claim if expected else None
    return check,expected

def metadata(r,env):
    code=r["code"];pol=r["policy"]
    source=env["files"]
    settings={k:r[k] for k in ("gentle","compliant","soft_tip","shape","lever_m")}
    public=pol!="expert"
    controller=digest([settings,{k:v for k,v in source.items() if not k.endswith("/public.py")}])
    policy=digest([pol,source["paired_isaac/public.py"] if public else controller])
    prompt=INSTRUCTION[code] if public else "privileged"
    spec=dict(source=r["source_case_id"],case=r["case_id"],mass=WEIGHTS.get(r["variant"]),
              task_definition="joint-recovery-v1" if r["purpose"]=="recovery" else "stage3",
              controls=settings if r["purpose"] in ("mic","fixture") else None)
    return dict(episode_id=r["episode_id"],task=code,layout=r["layout"],seed=r["seed"],
        variant=r["variant"],fault_schedule_id=r["fault_schedule_id"],replicate=r["replicate"],
        group_id=r["group_id"],case_id=r["case_id"],source_case_id=r["source_case_id"],
        policy=pol,policy_hash=policy,controller_sha256=controller,prompt_sha256=digest(prompt),
        permissions=dict(profile=r["profile"] if public else "privileged",tools=SKILLS.get(code,[]) if public else [],
                         scale=pol not in ("masked","category"),alarm=code=="D06"),
        clock=dict(rho=r["rho"],dt_s=.002,delay_ms=r["delay_ms"],kind="injected" if r["delay_ms"] else "local"),
        budget=dict(rounds=r["budget"],ticks=r["deadline"]),spec_sha256=digest(spec),
        implementation_sha256=digest([source,settings]),purpose=r["purpose"],asset_id=r["assets"],
        physical_variant_id=r["variant"],fault=r["fault"],collision_proxy=r["shape"],configuration=settings,
        hardware=env.get("hardware",{}),executed=False,status="unrun",passed=None,reasons=["not acquired"])

def interlock_candidate(report,physical):
    return (report.get("status")=="protocol_error" and physical.get("status")=="fail"
        and report.get("error") in {"ValueError('carrier load not stable or aligned')",
                                  "ValueError('parking interlock')","ValueError('suspended transfer interlock')",
                                  "ValueError('cannot approach a driven tray')","ValueError('station locked')"}
        and any(value is False for value in physical.get("checks",{}).values()))

def audit_rolling_contact(folder, r, env):
    """Only the 62 g transport shell uses pad exclusion. No retrofit to frozen evidence."""
    if ("paired_isaac/roll_gate.py" not in env.get("files",{}) or
            r["code"] not in {"B01","C01","C06","D01","D06"} or r["assets"]!=["018_microphone"]):
        return None
    from .mic import episode
    from .roll_review import SCHEMA
    batch=folder.parent
    evidence=episode(folder,r,batch.parent.parent/"pack")
    a=evidence["motion"]["resistance"]
    gate=a["proximity_gate"]
    if (not a["previous_load_verified"] or gate["version"]!=SCHEMA or
            not gate["prestep_verified"] or a["torque_during_pad_ticks"]):
        raise ValueError("invalid roll inhibition")
    return dict(version=SCHEMA,measured_pad_ticks=a["pad_contact_ticks"],
                overlapping_torque_ticks=a["torque_during_pad_ticks"],
                inhibited_nonzero_ticks=a["inhibited_nonzero_ticks"])


def inspect(folder,r,env,replay=False):
    if read(folder/"spec.json")!=r:raise ValueError("wrong execution manifest")
    independent=signals.check(folder)
    report=read(folder/"expert.json")
    info=read(folder/"input.json")
    diff=read(folder/"transform.json")
    rows,clock_errors,clock_metrics=([],[],{}) if r["policy"]=="expert" else _timed_logs(folder,r,env,report)
    # Old marks are displayed for comparison only.
    row=metadata(r,env)
    code=r["code"]
    result=(recovery.grade(folder,independent) if r["purpose"]=="recovery" else independent)
    checks={**result["checks"]}
    metrics={**independent["metrics"],**result["metrics"]}
    status={"invalid":"infra_invalid","pass":"valid","fail":"valid",
            "insufficient_evidence":"insufficient_evidence"}[result["status"]]
    reasons=list(result["reasons"])
    expected=None
    # The frozen views did not have wall-v2 diagnostics. Keep these in their
    # own column so the legacy metrics remain directly comparable.
    modern=env.get("clock_version")=="wall-v2"
    if r["policy"]!="expert":
        row["clock_audit"]=dict(clock_metrics,errors=[list(e) for e in clock_errors])
    if modern:metrics.update(clock_metrics)
    if r["policy"]!="expert" and status=="valid" and report["status"]!="protocol_error" and (
            not clock_errors or (r["purpose"]=="recovery" and "age_ticks" in clock_metrics)):
        if not modern:metrics.update({k:clock_metrics[k] for k in ("age_ticks","latency_ms","tracking_error_ms")})
        if r["purpose"]!="recovery":
            extra,expected=public_verdict(r,report,rows,independent)
            checks.update(extra)
            reasons.extend(k for k,v in extra.items() if not v)
            if None in checks.values() and False not in checks.values():status="insufficient_evidence"
        metrics.update(rounds=len(rows),claim=report.get("claim"),expected_claim=expected,
            predicted_correct=report.get("claim")==expected if expected else None,
            takeover=bool(report.get("protection")))
    if report.get("termination") in ("round_timeout","physical_timeout") and status!="infra_invalid":
        status="timeout";reasons.append(report["termination"])
    terminal=read(folder/"end.json")
    ended=terminal["status"]=="end"
    # The live worker sends F after a process interlock. A complete physical
    # trace therefore ends in "exception". Require exact replay below.
    complete=ended or (terminal["status"]=="exception" and terminal.get("steps")==report["steps"])
    interlock=complete and interlock_candidate(report,independent)
    if report["status"]=="protocol_error" or not ended:
        status="infra_invalid"
        reasons.append(report.get("error","controller"))
    if report["steps"]>r["deadline"]:raise ValueError("exceeded hard stop")
    checked=None
    if interlock or replay and status not in ("infra_invalid","unrun"):
        from .worker import replay as rerun
        from contextlib import redirect_stderr
        import io
        try:
            with redirect_stderr(io.StringIO()):
                rerun(folder)
            checked=True
            if interlock:
                # A verified policy execution ending in a real process interlock
                # is an unsuccessful attempt. Keep the original exception verbatim.
                status="valid"
                checks["process_interlock_clear"]=False
                reasons.append("process_interlock")
                metrics.update(interlock_tick=report["steps"],interlock_cause=report["error"])
        except Exception as exc:
            checked=False;status="infra_invalid";reasons.append("replay:"+str(exc))
    # A verified interlock, a valid physical outcome or a policy timeout cannot
    # override an invalid clock. The raw physics verdict remains a separate column.
    if clock_errors:
        status="infra_invalid"
        reasons.append("clock:"+str(clock_errors[0]))
        if modern:metrics["clock_errors"]=[list(err) for err in clock_errors]
    try:
        gate=audit_rolling_contact(folder,r,env)
        if gate is not None:metrics["roll_audit"]=gate
    except (AttributeError,FileNotFoundError,KeyError,ValueError,TypeError,IndexError,OSError,EOFError) as exc:
        status="infra_invalid"
        reasons.append("roll_gate:"+type(exc).__name__)
    with np.load(folder/"physics.npz",allow_pickle=False) as a:
        physics=dict(mass_kg=info["mass_kg"],initial_q=a["q0"].tolist(),initial_v=a["v0"].tolist(),
                     offset_m=info["offset_m"],end_q=a["q"][-1].tolist(),end_v=a["v"][-1].tolist(),
                     t0=info["t0"],controller_t0=0.,warmup=info["world_step_index"],
                     source_sha256=diff["source_sha256"],transformed_sha256=diff["transformed_sha256"])
    passed=(bool(checks) and all(checks.values())) if status=="valid" else False if status=="timeout" else None
    row.update(status=status,passed=passed,reasons=list(dict.fromkeys(reasons)),checks=checks,metrics=metrics,
        executed=True,physics=physics,steps=report["steps"],events=independent["events"],
        legacy_passed=report["passed"],legacy_checks=report["checks"],signal_status=independent["status"],
        signal_passed=independent["passed"],signal_reasons=independent["reasons"],control_replay=checked,
        integration="PhysX GPU",policy_closed_loop=r["policy"]!="expert",raw_sha256=independent.get("hashes"),
        geometry_sha256=digest([info["shape"],diff["transformed_sha256"],r["soft_tip"]]),
        support={"B01":"A/B","C04":"AGV/tray","D01":"AGV/tray","D06":"tray","H02":"scales/bench"}.get(code,"fixture"))
    return row,independent,result
