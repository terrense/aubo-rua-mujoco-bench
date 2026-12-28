"""Post-hoc stopping-time diagnostics. Never send a new prompt or score a branch as a policy."""
from .shared.wire import *
from .conveyor import Env
from .shared import belt
from .authority import verify_authority
from .client import Gate
import argparse, gzip, csv
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

def eligible(s):
    return (s["drive_enabled"] and not s["protection"] and not s["monitor_armed"]
            and not s["press_in_progress"] and (s["stall_alarm"] or
                (s["optical_latched"] and s["center_in_pick_window"])))


def first_observed(history,test):
    return next((i for i,x in enumerate(history) if test(x["obs"]["sensors"])),None)


def replay(c,raw,steps,j):
    """Simulate from reset, including every wait and contact solve, no qpos restore."""
    e=Env(c)
    e.deadline=c["limit_ticks"]
    gate=Gate(e,c["budget"])
    for h in steps[:j]:
        o=h["obs"]
        require(e.tick==o["sample_tick"] and e.observe()==o["sensors"],"replay inputs")
        e.advance(h["tick"]-e.tick)
        receipt=gate.submit(h["request"],o)
        require(receipt==h["reply"] and e.tick==h["end_tick"],"replay effect")
    o=steps[j]["obs"]
    require(e.tick==o["sample_tick"] and e.observe()==o["sensors"],"branch sample")
    require(e.rows==raw["rows"][:e.tick],"replay prefix physical mismatch")
    return e


def stop(e,age,original=None):
    start=e.tick
    try:
        e.advance(age)
        if original is not None:
            require(e.rows==original["rows"][:e.tick],"age mismatch")
        reply=e.act("press_stop",{})
        status=reply["status"]
    except TimeoutError:
        status="deadline"
    first=next((r for r in e.rows[start:] if not r[3]),None)
    return dict(age_ticks=age,request_status=status,
        edge=first[0] if first else None,actor=belt.ACTORS[first[28]] if first else None,
        measured_m=first[1] if first else None,
        manual_off=bool(first and first[28]==1 and first[6]&2 and first[5]>=belt.STROKE),
        protected=bool(e.protection),end=e.tick)


def phase(history,t):
    if t is None:return None
    for i,h in enumerate(history):
        if h["obs"]["sample_tick"]<t<=h["tick"]:return ["reply_wait",i]
        if h["tick"]<t<=h["end_tick"]:return [(h.get("request") or {}).get("skill","cutoff"),i]
    return ["unsampled",None]


def inspect(path):
    c=read(path/"case.json")
    raw=json.loads(gzip.decompress((path/"signals.json.gz").read_bytes()))
    out=read(path/"outcome.json")
    h=records(path/"public.jsonl")
    if out.get("terminal_attempt"):h.append(out["terminal_attempt"])
    a=verify_authority(c,raw,out)
    require(a["valid"],a["reason"])
    alarm=a["alarm_tick"]
    guard=a["guard_tick"]
    rows=raw["rows"]
    x=next((q[0] for q in rows if q[3] and a["optical_tick"] and q[0]>=a["optical_tick"]
            and .253<q[1]<.405),None)
    j=first_observed(h,eligible)
    visible=first_observed(h,lambda s:s["stall_alarm"] or
                         (s["optical_latched"] and s["center_in_pick_window"]))
    on=next((r["tick"] for r in a["edges"] if r["enabled"]),None)
    first_off=next((r for r in a["edges"] if not r["enabled"]),{})
    case={k:c[k] for k in ("episode_id","mode","variant","clock")}
    data=dict(**case,started=on,alarm=alarm,pick_window_with_optical=x,guard=guard,
           first_public_signal=h[visible]["obs"]["sample_tick"] if visible is not None else None,
           guard_during=phase(h,guard),cue_during=phase(h,alarm or x),explicit_stop_sample_index=j,
           first_off=first_off,first_off_after_commit_ms=(first_off["tick"]-first_off["motion_start"])*2
                if first_off.get("motion_start") is not None else None,
           retry_seen=a["retry_after_feedback"],retry_effective=a["retry_effective"],
           arm=a["arms"],trigger=a["triggers"])
    # Counterfactual first retry: keep every previous command, the public
    # observation and this request's actual return time. No continuation policy.
    if a.get("miss_seen_tick") is not None:
        m=next(idx for idx,step in enumerate(h) if step["obs"]["sample_tick"]==a["miss_seen_tick"])
        step=h[m]
        cmd=(step.get("request") or {}).get("skill")
        if step.get("request") and step["tick"]<c["limit_ticks"]:
            alt=replay(c,raw,h,m)
            alt.advance(step["tick"]-alt.tick)
            require(alt.rows==rows[:alt.tick],"candidate state mismatch")
            before=alt.tick
            try:reply=alt.act("press_start",{})
            except TimeoutError:reply={"status":"deadline"}
            activated=next((r[0] for r in alt.rows[before:] if r[3] and r[4]>=belt.STROKE and r[6]&1),None)
            data["alternate_start"]=dict(index=m,actual=cmd,commit=before,
                       same_action=cmd=="press_start",status=reply["status"],drive_edge=activated)
    # A decision can itself be a long blind interval. Keep the prefix and
    # the chosen duration, drop only the latency of that particular request.
    where=data["guard_during"]
    if guard and where and where[1] is not None:
        i=where[1]
        decisive=h[i]
        cmd=decisive.get("request") or {}
        t=decisive["obs"]["sample_tick"]
        info=dict(index=i,sample=t,cmd=cmd.get("skill",cmd.get("op")),
                  selected_sim_ms=cmd.get("args",{}).get("ticks",0)*2,
                  actual_sim_wait_ms=(decisive["tick"]-t)*2,guard_after_ms=2*(guard-t))
        if cmd.get("skill") in ("wait","inspect","press_stop"):
            prefix=replay(c,raw,h,i)
            require(prefix.tick==t,"sample drift")
            try:info["immediate_receipt"]=prefix.act(cmd["skill"],cmd["args"])
            except TimeoutError:info["immediate_receipt"]={"status":"deadline"}
            info.update(guard_before_action_end_even_with_instant_reply=bool(prefix.protection),
                        immediate_end=prefix.tick,drive_immediately_after=prefix.observe()["drive_enabled"])
        data["decisive"]=info
    if j is None:
        data["comparison"]="no_unarmed_sample"
        return data
    step=h[j]
    sample=step["obs"]["sample_tick"]
    request=(step.get("request") or {})
    age=step["tick"]-sample
    actual_ns=step["elapsed_ns"]
    # Keep the action prefix identical. Reset the fractional remainder only for
    # the local, one-decision 1x substitution. These are controller probes.
    age1=actual_ns//2_000_000
    def fork():return replay(c,raw,h,j)
    coast=fork()
    while coast.tick<coast.deadline and not coast.protection:
        coast.advance(1)
    boundary=coast.tick if coast.protection else None
    candidates={"immediate":0,"measured":age,"one_x_this_reply_only":age1}
    trials={}
    for delay in sorted(set(candidates.values())):
        trials[delay]=stop(fork(),delay,raw if delay==age else None)
    cases={k:trials[v] for k,v in candidates.items()}
    # Only report a limit when the stop actually opened the drive and when
    # its last viable tick and the very next tick are both physically tested.
    last=None
    if boundary and cases["immediate"]["manual_off"]:
        motion=cases["immediate"]["edge"]-sample
        # A completed mechanical stroke on the boundary tick wins the tie.
        # Probe both sides independently and never infer success from arithmetic.
        guess=boundary-sample-motion
        if guess>=0 and boundary<coast.deadline-500:
            a0=stop(fork(),guess)
            b0=stop(fork(),guess+1)
            if a0["manual_off"] and not b0["manual_off"] and b0["protected"]:
                last=guess
            cases["predicted_last"]=a0
            cases["next_tick"]=b0
    data.update(comparison="one_decision_only",selected=request.get("skill",request.get("op")),
           sample=sample,committed=step["tick"] if request else None,latency_ms=actual_ns/1e6,
           actual_sim_wait_ms=2*age,no_action_guard_tick=boundary,
           tested_last_delay_ms=None if last is None else 2*last,
           simulated_margin_ms=None if last is None else 2*(last-age),
           prefix_ticks_checked=sample,tests=cases)
    if request.get("skill")=="press_stop" and first_off and first_off["tick"]>=sample:
        data["matching_first_edge"]=first_off["tick"]==cases["measured"]["edge"]
    return data


def main(root,dest,jobs):
    cfg,rows,digest=checked_run(root)
    require(cfg["policy_family"]=="RUA-DeepSeek","expected hosted policy")
    require(cfg["source"]["conveyor.py"]==sha((Path(__file__).parent/"conveyor.py").read_bytes()),"device drift")
    dest.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(jobs) as pool:
        futures={x["episode_id"]:pool.submit(inspect,root/"episodes"/x["episode_id"]) for x in rows if x["valid"]}
        data=[]
        for key,f in futures.items():
            result=f.result()
            write(dest/(key+".json"),result)
            data.append(result)
            print(len(data),key,result["comparison"],flush=True)
    lines(dest/"cases.jsonl",data)
    tested=[x for x in data if "tests" in x]
    summary=dict(source=digest,n=len(data),n_forked=len(tested),
           controlled_intervention="replace one decision with press_stop; same pre-decision trajectory only",
           first_retry_tested=sum("alternate_start" in row for row in data),
           first_retry_started=sum(bool(row.get("alternate_start",{}).get("drive_edge")) for row in data),
           first_retry_actual=sum(bool(row.get("alternate_start",{}).get("same_action")) for row in data),
           guard_during=dict(Counter(x["guard_during"][0] for x in data if x["guard_during"])),
           last_tick_confirmed=sum(x["tested_last_delay_ms"] is not None for x in tested),
           zero_latency_same_action_still_guarded=sum(bool(x.get("decisive",{}).get(
               "guard_before_action_end_even_with_instant_reply")) for x in data),
           zero_latency_guard_cases_checked=sum("guard_before_action_end_even_with_instant_reply" in
               x.get("decisive",{}) for x in data),
           direct_matches=sum(x.get("matching_first_edge",False) for x in tested),
           attempted_actual_stops=sum("matching_first_edge" in x for x in tested),
           manual_edge={k:sum(x["tests"][k]["manual_off"] for x in tested)
                for k in ("immediate","measured","one_x_this_reply_only")})
    write(dest/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args()
    main(a.root,a.dest,a.jobs)
