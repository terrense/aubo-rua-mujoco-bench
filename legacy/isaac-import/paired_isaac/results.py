"""Development summaries with separate diagnostics and explicit single-factor controls."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import argparse, json
from .plans import write,read,canonical
from .rollup import read_views,coverage
from .statistics import summarize,dist
from .diagnose import load,weight_pair
from .recovery import prefix
from .exchange import hashfile

def study(runs):
    rows=read_views(runs)
    sources={r["episode_id"]:p for p in runs for r in read_views([p])}
    def path(r):return sources[r["episode_id"]]/"evidence"/r["episode_id"]
    rate=Counter((r["purpose"],r["task"],r["policy"],r["status"],r["passed"]) for r in rows)
    result=dict(acquisitions={p.name:read(p/"complete.json") for p in runs},
        attempts=len(rows),status=dict(Counter(r["status"] for r in rows)),
        replay=dict(Counter(str(r.get("control_replay")) for r in rows)),
        by_task=[dict(purpose=k,task=t,policy=p,status=s,passed=v,n=n) for (k,t,p,s,v),n in sorted(rate.items(),key=str)])
    result["grids"]={k:{a:v for a,v in coverage(rows,k).items() if a!="not_run"} for k in ("expert","public","weights","recovery","timing")}
    # Never pool the offset-confounded pilot, budget probes, latency stress or clock conditions.
    variants=defaultdict(list)
    for r in rows:
        if r["purpose"]!="recovery":continue
        rho=r["clock"]["rho"]
        experiment=("injected" if r["clock"]["delay_ms"] else "single_clock" if rho else
                    "poll" if r["replicate"]==2 else "budget" if r["budget"]["rounds"]!=48 else
                    "offset_probe" if r["seed"]==1000 and r["replicate"]==0 else "matched_position")
        variants[experiment].append(r)
    result["recovery"]={}
    for experiment,v in variants.items():
        groups=defaultdict(list)
        for r in v:groups[(r["policy"],r["budget"]["rounds"],r["seed"])].append(r)
        group_rows=[]
        for (policy,budget,seed),values in sorted(groups.items()):
            complete=len(values)==3 and all(r["status"] in ("valid","timeout") for r in values)
            p=prefix([path(r) for r in values])["comparison"] if complete else {}
            group_rows.append(dict(policy=policy,seed=seed,budget=budget,complete=complete,
                all_pass=complete and all(r["passed"] for r in values),
                no_early_cue=complete and all(x["no_prior_difference"] is True for x in p.values()),
                prefix=p,episodes={r["fault"]:r["episode_id"] for r in values}))
        result["recovery"][experiment]=dict(summary=summarize(v),groups=group_rows)
    pairs=defaultdict(list)
    for r in rows:
        if r["purpose"]=="weights":
            pairs[(r["task"],r["policy"],r["seed"],r["replicate"])].append(r)
    result["weights"]=[]
    for (task,policy,seed,rep),v in sorted(pairs.items()):
        if len(v)!=2:raise ValueError("incomplete acquired pair")
        a,b=sorted(v,key=lambda r:r["variant"])
        comparison=weight_pair(load(sources[a["episode_id"]],a),load(sources[b["episode_id"]],b))
        result["weights"].append(dict(task=task,policy=policy,seed=seed,replicate=rep,
            both_predicted=all(r["metrics"].get("predicted_correct") for r in v),
            both_completed=all(r["passed"] for r in v),
            valid=all(r["status"] in ("valid","timeout") for r in v),
            same_position=comparison["same_station"],no_early_cue=comparison["no_early_cue"],
            first_difference=comparison["first_prefix_difference"],flipped=comparison["changes_choice"],
            cases={r["variant"]:r["episode_id"] for r in v}))
    result["interlocks"]=[dict(episode=r["episode_id"],tick=r["metrics"]["interlock_tick"],
        error=r["metrics"]["interlock_cause"],policy=r["policy"],task=r["task"],seed=r["seed"])
        for r in rows if "process_interlock" in r["reasons"]]
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("views",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=study(a.views)
    write(a.out,data)
    print(data["status"],data["replay"])
    for name,v in data["recovery"].items():
        print(name,Counter((r["policy"],r["no_early_cue"],r["all_pass"]) for r in v["groups"]))
    for t in ("C04","H02"):
        for policy in ("feedback","masked","category","open_loop"):
            pairs=[r for r in data["weights"] if r["task"]==t and r["policy"]==policy]
            if pairs:print(t,policy,len(pairs),{k:sum(bool(r[k]) for r in pairs) for k in ("both_completed","both_predicted","no_early_cue")})
if __name__=="__main__":main()
