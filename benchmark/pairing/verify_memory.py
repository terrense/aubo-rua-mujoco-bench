"""Independent post-run audit of recovery, memory chronology, and same-state ablations.

Does not send prompts or write to either run. Past transcripts are never used as policy input.
"""
import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .shared.wire import checked_run,read,records,identity,require,verify,write,sha,encode
from .recovery_memory import (stalled,context,valid_options,public_preview,lookup,learn,
                              check_source,PROTOCOL)
from .recovery_propose import GUIDE,QUERY
from .recovery_physics import capture,evaluate
from .recovery_shadow import variants
from .live_delay import replay
from .live_policy import system,SETTINGS,MODEL
from .live_report import response


def recheck(folder):
    event=read(folder/"memory.json")["event"]
    i=event["index"]
    raw=json.loads(gzip.decompress((folder/"signals.json.gz").read_bytes()))
    steps=records(folder/"public.jsonl")
    terminal=read(folder/"outcome.json")["terminal_attempt"]
    if terminal:steps.append(terminal)
    env=replay(read(folder/"case.json"),raw,steps,i)
    snap=capture(env)
    require(snap.state_hash==event["result"]["state_hash"],"restored state drift")
    if event["options"]:
        check=evaluate(snap,event["options"])
        require(encode(check)==encode(event["result"]),"unreproducible branch")
    else:require(not event["result"]["trials"],"invalid trials")
    return dict(id=folder.name,restored=True,trials=len(event["options"]),tick=env.tick)


def cmd(reply):
    r=response(reply)
    return r.get("capability","finish" if r.get("finish") else "invalid").removeprefix("cell.")


def asked(data,obs):
    try:
        choices=json.loads(data)["options"]
        if not isinstance(choices,list) or len(choices)>3:return []
        opts=[dict(skill=v["skill"].removeprefix("cell."),args=v.get("args",{})) for v in choices]
        return opts if valid_options(obs,opts) else []
    except (TypeError,KeyError,ValueError,AttributeError):
        return []


def verify_run(root,probes=None):
    cfg,rows,digest=checked_run(root)
    check_source()
    require(cfg["recovery"]["protocol"]==PROTOCOL,"different algorithm")
    fixture=cfg["configuration"]["model"]=="fixture"
    for path,h in cfg["source"].items():
        if path.startswith("recovery_") or path in ("live.py","live_policy.py","client.py","conveyor.py"):
            require(sha((Path(__file__).parent/path).read_bytes())==h,"changed core "+path)
    require([c["episode_id"] for c in read(root/"plan.json")]==[r["episode_id"] for r in rows],"order")
    bank=[]
    groups=[]
    found={}
    jobs=[]
    trace=[]
    seen=set()
    tokens=Counter()
    calls=Counter()

    def add(entry,arm):
        if fixture:return
        rid=entry.get("response_id",entry.get("id"))
        require(bool(rid) and rid not in seen,"duplicate provider response")
        require(entry.get("model_returned",entry.get("model"))==MODEL,"provider")
        seen.add(rid)
        u=entry["usage"]
        require(u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"],"usage")
        calls[arm]+=1
        tokens[arm]+=u["total_tokens"]

    for n,row in enumerate(rows,1):
        eid=row["episode_id"]
        folder=root/"episodes"/eid
        h=records(folder/"public.jsonl")
        last=read(folder/"outcome.json")["terminal_attempt"]
        frames=h+([last] if last else [])
        memory=read(folder/"memory.json")
        require(memory["before"]==identity(bank),"noncausal memory")
        ev=memory["event"]
        replies=records(folder/"inference.jsonl")
        require(len(replies)==len(frames),"decision alignment")
        for a in replies:add(a,"policy")
        first=next((i for i,x in enumerate(frames) if stalled(x["obs"],h[:i])),None)
        require((ev["index"] if ev else None)==first,"trigger mismatch")
        require([i for i,x in enumerate(replies) if "recovery" in x["request"]]==
                ([first] if ev else []),"unmatched decision")
        proposal=folder/"proposals.json"
        require(proposal.exists()==bool(ev and not fixture),"proposal coverage")
        accepted=None
        if ev:
            obs=frames[first]["obs"]
            key=context(obs,h[:first])
            require(ev["context"]==key,"nonpublic key")
            prior=lookup(bank,key,obs["tools"])
            require(prior==ev["memory"],"invalid memory source")
            a=replies[first]
            base=dict(a["request"])
            extra=base.pop("recovery")
            require(encode(extra)==encode(dict(guide=GUIDE,prior=prior,simulations=public_preview(ev))),
                    "private field or missing recovery evidence")
            if not fixture:
                p=read(proposal)
                add(p,"proposals")
                m=p["request"]["messages"]
                require(p["index"]==first+1 and len(m)==2 and m[0]==dict(role="system",content=
                    system(row["mode"])+"\n本轮只用于候选设计，覆盖之前的输出格式。"+QUERY)
                    and m[1]["role"]=="user" and json.loads(m[1]["content"])==base
                    and p["request"]==dict(SETTINGS,max_tokens=240,messages=m),"proposal prompt")
                require(asked(p["response"],obs)==ev["options"],"proposal altered")
                if frames[first].get("request"):
                    require(p["seconds"]+a["wait_s"]<=frames[first]["elapsed_ns"]/1e9+.001,
                            "unaccounted wall time")
            accepted=learn(bank,ev,h,row["valid"])
            alternatives=[v["skill"] for v in ev["options"]]
            choices=[v["option"]["skill"] for v in prior]
            act=cmd(a["response"])
            actual=(frames[first].get("request") or {}).get("skill")
            item=dict(order=n,episode=eid,mode=row["mode"],clock=row["clock"],condition=row["variant"],
                 step=first+1,previous=key["previous"]["skill"],candidates=alternatives,
                 positive=[opt["skill"] for opt,t in zip(ev["options"],ev["result"]["trials"]) if t["gain"]],
                 prior=choices,counts=[v["verified_episodes"] for v in prior],
                 selected=act,executed=actual,verified=bool(accepted),passed=row["passed"],
                 valid=row["valid"],latency_ms=round(frames[first]["elapsed_ns"]/1e6,3),
                 matches_prior=bool(choices and actual in choices),probes={})
            trace.append(item)
            found[eid]=item
            groups.append(folder)
            if row["valid"]:
                for label,v in variants(a["request"]):
                    jobs.append((eid,a["index"],row["mode"],label,v))
        require(accepted==memory["accepted"] and memory["after"]==identity(bank),"bad memory write")
    require(bank==read(root/"bank.json"),"end bank")
    probe_hash=None
    if probes:
        probe_hash=verify(probes)
        plan=read(probes/"plan.json")
        require(plan["source"]==digest,"wrong parent")
        expected={(e,i,m,a):v for e,i,m,a,v in jobs}
        logged=records(probes/"inference.jsonl") if expected else []
        require(len(logged)==len(plan["jobs"])==len(expected),"missing or duplicate probes")
        for task,r in zip(plan["jobs"],logged):
            e=task["episode"]
            v=expected.pop((e,task["index"],task["mode"],task["arm"]))
            require(identity(v)==task["input"] and v==r["request"],"unmatched prompt")
            add(r,"probes")
            found[e]["probes"][task["arm"]]=cmd(r["response"])
        require(not expected,"missing arm")
    else:require(not cfg["recovery"]["decision_diagnostic"],"missing requested probes")
    report=dict(source=digest,probe_sha256=probe_hash,episodes=len(rows),interventions=len(groups),
                memory_keys=len(bank),verified=sum(t["verified"] for t in trace),
                hits=sum(bool(t["prior"]) for t in trace),matching=sum(t["matches_prior"] for t in trace),
                probes=len(jobs) if probes else 0,calls=dict(calls),tokens=dict(tokens),
                unique_replies=len(seen),trace=trace)
    return report,groups


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--probes",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    a=cli.parse_args()
    require(not a.out.exists(),"use a new report path")
    result,groups=verify_run(a.root,a.probes)
    with ProcessPoolExecutor(a.jobs) as pool:
        result["replays"]=list(pool.map(recheck,groups))
    write(a.out,result)
    print({k:v for k,v in result.items() if k not in ("trace","replays")})


if __name__=="__main__":main()
