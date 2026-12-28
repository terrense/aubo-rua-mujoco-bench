"""Secondary one-step ablation using previous verified simulations only.

Never loads an oracle sequence, a future observation, the current verdict, or a
private fault label for retrieval. No policy credit for a hypothetical action.
Run only after verify_memory. No environment commands or writes to primary runs.
"""
import argparse
import copy
import json
import os
import random
from collections import Counter
from pathlib import Path

from .shared.wire import checked_run,read,write,records,require,identity,verify
from .live_policy import Transport,system,MODEL
from .recovery_memory import lookup
from .verify_memory import cmd,verify_run
from .exchange import freeze


def remember(bank,event,order):
    """Verifier gain is sufficient in this diagnostic only. Never update the real bank."""
    if not event:return
    for option,t in zip(event["options"],event["result"]["trials"]):
        if t["status"]!="completed" or not t["gain"] or not t["delta"] or t["after"]["protection"]:continue
        effect={k:t["after"][k] for k in t["delta"] if event["context"]["observed"][k]!=t["after"][k]}
        if not effect:continue
        k=identity([event["context"],option,effect])
        found=next((x for x in bank if x["id"]==k),None)
        if not found:
            found=dict(id=k,context=event["context"],option=option,effect=effect,count=0,sources=[])
            bank.append(found)
        found["count"]+=1
        found["sources"].append(order)


def jobs_for(root,rows):
    bank=[]
    jobs=[]
    for n,row in enumerate(rows,1):
        eid=row["episode_id"]
        folder=root/"episodes"/eid
        ev=read(folder/"memory.json")["event"]
        if not row["valid"] or not ev:continue
        obs=records(folder/"inference.jsonl")[ev["index"]]["request"]
        evidence=lookup(bank,ev["context"],[s.removeprefix("cell.") for s in obs["capabilities"]])
        if evidence:
            sources=sorted(set(i for item in bank if item["context"]==ev["context"] for i in item["sources"]))
            require(sources and max(sources)<n,"future contamination")
            for arm in ("fork_memory_only","fork_memory_and_current"):
                body=copy.deepcopy(obs)
                rec=body["recovery"]
                if arm=="fork_memory_only":rec["simulations"]=[]
                rec["prior"]=[dict(x,source="过去同类操作的独立物理分叉，未要求主回合采纳") for x in evidence]
                jobs.append((dict(episode=eid,order=n,arm=arm,mode=row["mode"],sources=sources,
                                  prompt_hash=identity(body)),body))
        remember(bank,ev,n)
    random.Random(31128).shuffle(jobs)
    return jobs


def summary(plan,logs,jobs,original):
    require(len(jobs)==len(logs)==len(plan["jobs"]),"incomplete diagnostics")
    ids=set()
    table=[]
    for (job,view),saved,reply in zip(jobs,plan["jobs"],logs):
        require(job==saved and reply["request"]==view and reply["model_returned"]==MODEL,"different inputs")
        rid=reply["response_id"]
        require(rid and rid not in ids,"nonunique reply")
        ids.add(rid)
        key=job["order"]
        prev=original[key]
        previous=prev["probes"]
        if prev["prior"]:control=previous["simulation_only"]
        else:control=prev["selected"]
        selected=cmd(reply["response"])
        table.append(dict(order=key,arm=job["arm"],sources=job["sources"],answer=selected,
                       matched_prior=any(a["option"]["skill"]==selected for a in view["recovery"]["prior"]),
                       neither=previous["neither"],simulation_only=control))
    return dict(calls=len(logs),tokens=sum(r["usage"]["total_tokens"] for r in logs),
            arms={a:dict(Counter(x["answer"] for x in table if x["arm"]==a))
                        for a in sorted({x["arm"] for x in table})},
            decisions=sorted(table,key=lambda x:(x["order"],x["arm"])))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","proof","out"):cli.add_argument(k,type=Path)
    cli.add_argument("--live",action="store_true")
    a=cli.parse_args()
    _,rows,digest=checked_run(a.root)
    proof=read(a.proof)
    require(digest==proof["source"] and all(r["restored"] for r in proof["replays"]),"missing proof")
    primary,_=verify_run(a.root,a.root.with_name("probes-"+a.root.name))
    require(primary=={k:v for k,v in proof.items() if k!="replays"} and
            {r["id"] for r in proof["replays"]}=={r["episode"] for r in proof["trace"]},"missing replays")
    jobs=jobs_for(a.root,rows)
    plan=dict(source=digest,scope="verified counterfactual memory only, no physical credit",
              jobs=[j for j,_ in jobs])
    print("same-view queries",len(jobs),flush=True)
    original={t["order"]:t for t in proof["trace"]}
    if a.live:
        from .live import token_input,probe
        require(not a.out.exists() and 0<len(jobs)<=72,"new nonempty diagnostic required")
        tmp=a.out.with_name("."+a.out.name)
        tmp.mkdir()
        write(tmp/"plan.json",plan)
        key=token_input()
        probe(key)
        old=Path.cwd()
        try:
            os.chdir(tmp)
            for i,(job,view) in enumerate(jobs):
                channel=Transport(key)
                channel(json.dumps(view),system=system(job["mode"]),provider=type("Provider",(),{"model":MODEL}))
                print("reply",i+1,len(jobs),flush=True)
        finally:
            os.chdir(old)
        stats=summary(plan,records(tmp/"inference.jsonl"),jobs,original)
        write(tmp/"summary.json",stats)
        freeze(tmp,a.out)
    if a.out.exists():
        verify(a.out)
        stats=summary(plan,records(a.out/"inference.jsonl"),jobs,original)
        require(plan==read(a.out/"plan.json") and stats==read(a.out/"summary.json"),"altered history")
        print({k:v for k,v in stats.items() if k!="decisions"})


if __name__=="__main__":main()
