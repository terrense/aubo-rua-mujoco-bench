"""Execute each *selected* diagnostic action from its original observable prefix.

Re-use the full treatment's elapsed time for all arms to hold physical submission
state constant. This tests local effectiveness, never an episode success.
"""
import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .live_delay import replay
from .live_report import response
from .recovery_physics import capture, evaluate
from .shared.wire import read,records,require,write,checked_run,verify,identity
from .shared import public


def split(directory):
    verify(directory)
    plan=read(directory/"plan.json")
    calls=records(directory/"inference.jsonl")
    require(len(calls)==len(plan["jobs"]),"diagnostic coverage")
    return {(j["episode"],j["arm"]):response(c["response"]) for j,c in zip(plan["jobs"],calls)}


def worker(job):
    folder,actions,order=job
    data=read(folder/"memory.json")["event"]
    raw=json.loads(gzip.decompress((folder/"signals.json.gz").read_bytes()))
    steps=records(folder/"public.jsonl")
    i=data["index"]
    obs=steps[i]["obs"]
    env=replay(read(folder/"case.json"),raw,steps,i)
    require(capture(env).state_hash==data["result"]["state_hash"],"restore prefix")
    env.advance(steps[i]["tick"]-env.tick)
    require(env.rows==raw["rows"][:env.tick],"timed prefix")
    snap=capture(env)
    results={}
    cache={}
    for arm,a in actions.items():
        skill=a.get("capability","").removeprefix("cell.")
        args=a.get("arguments",{})
        current={"skill":skill,"args":args}
        try:
            public.validate(dict(op="act",obs_seq=i,request_id="local",**current),obs)
        except (KeyError,TypeError,ValueError):
            results[arm]=dict(skill=skill or "finish",gain=False,started=False,status="no_valid_action")
            continue
        key=identity(current)
        if key not in cache:
            # A neutral additional trial only satisfies the comparator's two-option interface.
            idle={"skill":"wait","args":{"ticks":1 if current!={"skill":"wait","args":{"ticks":1}} else 2}}
            t=evaluate(snap,[current,idle])["trials"][0]
            cache[key]=dict(skill=skill,args=args,status=t["status"],gain=t["gain"],
                 started=bool("powered_transport" in t["milestones"] and t["gain"]),
                 delta=t["delta"],duration=t["ticks"])
        results[arm]=cache[key]
    return dict(order=order,matched_tick=env.tick,actions=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","prior","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    require(not a.out.exists(),"new output required")
    cfg,rows,digest=checked_run(a.root)
    probes=a.root.with_name("probes-"+a.root.name)
    direct=split(probes)
    learned=split(a.prior)
    require(read(a.prior/"plan.json")["source"]==read(probes/"plan.json")["source"]==digest,"different parent")
    jobs=[]
    for n,r in enumerate(rows,1):
        e=r["episode_id"]
        if (e,"fork_memory_only") not in learned:continue
        f=a.root/"episodes"/e
        event=read(f/"memory.json")["event"]
        act=response(records(f/"inference.jsonl")[event["index"]]["response"])
        choices=dict(neither=direct[e,"neither"],
            simulation_only=direct[e,"simulation_only"] if event["memory"] else act,
            memory_only=learned[e,"fork_memory_only"],both=learned[e,"fork_memory_and_current"])
        jobs.append((f,choices,n))
    with ProcessPoolExecutor(2) as pool:
        details=list(pool.map(worker,jobs))
    totals={k:sum(d["actions"][k]["started"] for d in details)
            for k in ("neither","simulation_only","memory_only","both")}
    write(a.out,dict(digest=digest,prior=verify(a.prior),n=len(details),starts=totals,cases=details))
    print(len(details),totals)


if __name__=="__main__":main()
