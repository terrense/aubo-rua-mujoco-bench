"""Paid same-view action ablations after sealing the full runs. No physical credit."""
import copy
import json
import os
import random
from pathlib import Path
from .live_policy import Transport, system, MODEL
from .shared.wire import checked_run,read,write,records,lines,require,identity
from .exchange import freeze


def variants(view):
    base=copy.deepcopy(view)
    r=base.pop("recovery")
    yield "neither",base
    if r["prior"]:
        yield "memory_only",dict(base,recovery=dict(r,simulations=[]))
        yield "simulation_only",dict(base,recovery=dict(r,prior=[]))


def run(source,token):
    cfg,rows,digest=checked_run(source)
    require(cfg["recovery"]["decision_diagnostic"] and token,"missing permission")
    dest=source.with_name("probes-"+source.name)
    tmp=dest.with_name("."+dest.name)
    tmp.mkdir()
    jobs=[]
    for r in rows:
        eid=r["episode_id"]
        if not r["valid"]:continue
        for e in records(source/"episodes"/eid/"inference.jsonl"):
            if "recovery" not in e["request"]:continue
            for label,v in variants(e["request"]):
                jobs.append((eid,e["index"],r["mode"],label,v))
    random.Random(60102).shuffle(jobs)
    write(tmp/"plan.json",dict(source=digest,scope="one decision only",jobs=[
          dict(episode=e,index=i,mode=m,arm=a,input=identity(v)) for e,i,m,a,v in jobs]))
    saved=Path.cwd()
    try:
        os.chdir(tmp)
        for j,(e,i,m,a,v) in enumerate(jobs):
            channel=Transport(token)
            channel(json.dumps(v),system=system(m),provider=type("Provider",(),{"model":MODEL}))
            print("decision-only",j+1,len(jobs),flush=True)
    finally:
        os.chdir(saved)
    replies=records(tmp/"inference.jsonl") if jobs else []
    require(len(replies)==len(jobs),"missing reply")
    for job,x in zip(jobs,replies):
        require(x["model_returned"]==MODEL and x["request"]==job[-1],"unmatched prompt")
    print(freeze(tmp,dest),flush=True)
