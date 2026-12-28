"""Observed actions, API latencies, and attribution. No network or physics calls."""
from .shared.wire import *
from collections import Counter
import csv,argparse
from .live_report import response


def quant(xs):
    ys=sorted(xs)
    def at(q):return round(ys[math.ceil(q*len(ys))-1],3) if ys else None
    return dict(n=len(ys),p50=at(.50),p95=at(.95))


def collect(root,report,output):
    cfg,rows,digest=checked_run(root)
    require(cfg["policy_family"]=="RUA-DeepSeek","hosted only")
    view=read(report/"summary.json")
    require(view["digest"]==digest,"different runs")
    by_id={e["episode_id"]:e for e in view["episodes"]}
    answers=[]; brief=[]; elapsed=[]; waits=[]; usage=Counter()
    modes=["rule","delegated","default"]
    rates=["0","1/8","1/4","1"]
    conditions=["normal","miss","jam"]
    require(len(rows)==36 and set((x["mode"],x["variant"],x["clock"]) for x in rows)==
            {(m,c,r) for m in modes for c in conditions for r in rates},"pilot coverage")
    for r in rows:
        uid=r["episode_id"]
        entry=by_id[uid]
        folder=root/"episodes"/uid
        log=records(folder/"inference.jsonl")
        h=records(folder/"public.jsonl")
        last=read(folder/"outcome.json")["terminal_attempt"]
        if last:h.append(last)
        require(len(log)==len(h),"inference count")
        ls=[]; labels=[]; selected=Counter(); obs_alarm=[]; jam_seen=False
        response_examples=[]
        short_idx=None
        for a,step in zip(log,h):
            latency=step["elapsed_ns"]/1e6
            ms=round(a["wait_s"]*1000,3)
            waits.append(ms)
            usage.update({k:v for k,v in (a.get("usage") or {}).items() if type(v) is int})
            ans=response(a.get("response"))
            req=step.get("request") or {}
            action=req.get("skill",req.get("claim","unsubmitted"))
            labels.append(action)
            selected[action]+=1
            obs=step["obs"]; s=obs["sensors"]
            if step is not last or req:elapsed.append(latency)
            if entry["short_seen"] is not None and obs["sample_tick"]>=entry["short_seen"] and short_idx is None:
                short_idx=a["index"]
            cue=None
            if short_idx is not None and short_idx==a["index"]:cue="first_frame_after_short_press"
            elif s["stall_alarm"] and not jam_seen:
                cue="first_frame_with_alarm"
                jam_seen=True
            elif s["drive_enabled"] and s["motion_stopped"] and not s["stall_alarm"] and not obs_alarm:
                cue="powered_and_stationary_without_alarm"
                obs_alarm.append(obs["sample_tick"])
            elif action in ("press_stop","arm_monitor") or (action=="press_start" and selected[action]>1):
                cue="intervention"
            reason=ans.get("reason","")
            if cue:
                response_examples.append(dict(idx=a["index"],kind=cue,sample=obs["sample_tick"],
                   at=step["tick"],action=action,reason=reason,protected=s["protection"],armed=s["monitor_armed"]))
            answers.append(dict(episode=uid,mode=r["mode"],clock=r["clock"],variant=r["variant"],
                 index=a["index"],api_ms=ms,elapsed_to_commit_or_cutoff_ms=round(latency,3),
                 sample=obs["sample_tick"],commit=step["tick"] if req else None,end=step["end_tick"],
                 simulator_age_ms=(step["tick"]-obs["sample_tick"])*2,cutoff=step is last,
                 drive=s["drive_enabled"],stopped=s["motion_stopped"],alarm=s["stall_alarm"],
                 optical=s["optical_latched"],centre=s["center_in_pick_window"],guard=s["protection"],
                 action=action,args=json.dumps(req.get("args"),sort_keys=True),
                 status=step.get("reply",{}).get("status"),reason=reason))
        brief.append(dict(id=uid,mode=r["mode"],clock=r["clock"],variant=r["variant"],
             valid=r["valid"],passed=r["passed"],reason=r["reason"],outcome=r.get("claim"),
             delivered=r["delivered"],isolated=r["isolated"],triggered=r["triggered"],actor=r["stop_actor"],
             guard=r["protection"],guard_phase=entry["guard_phase"],delegation_selected=bool(selected["arm_monitor"]),
             armed=entry["arm"] is not None,retry=bool(entry["retry_feedback"] and entry["retry_effective"]),
             pre_alarm_samples=obs_alarm,route=entry["response_path"],peak_lag_ms=r["peak_lag_ms"],
             budget_spent=len(h),actions=dict(selected),examples=response_examples))
    def summary(items):
        ok=[i for i in items if i["valid"]]
        def n(f):return sum(bool(f(i)) for i in ok)
        return dict(planned=len(items),valid=len(ok),passed=n(lambda x:x["passed"]),
            by_condition={k:n(lambda x:x["variant"]==k and x["passed"]) for k in conditions},
            protected=n(lambda x:x["guard"]),selected=n(lambda x:x["delegation_selected"]),
            stopped_by=dict(Counter(x["actor"] for x in ok)),retries_started=n(lambda x:x["retry"]),
            peak_lag_ms=max([x["peak_lag_ms"] for x in ok],default=None),
            failure=dict(Counter(x["reason"] for x in ok if not x["passed"])))
    index=dict(source=digest,scope="L0/1000 microphone one per cell; developer pilot only",
          api_ms=quant(waits),frontend_to_commit_ms=quant(elapsed),usage=dict(usage),
          modes={m:summary([x for x in brief if x["mode"]==m]) for m in modes},
          by_rate={r:summary([x for x in brief if x["clock"]==r]) for r in rates},
          overall=summary(brief),episodes=brief)
    output.mkdir(parents=True,exist_ok=False)
    write(output/"findings.json",index)
    with (output/"decisions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,list(answers[0]))
        writer.writeheader()
        for item in answers:
            writer.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
                             for k,v in item.items()})
    print(index["api_ms"],index["frontend_to_commit_ms"])
    for m in modes:print(m,index["modes"][m])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("run","report","dest"):p.add_argument(k,type=Path)
    a=p.parse_args()
    collect(a.run,a.report,a.dest)
