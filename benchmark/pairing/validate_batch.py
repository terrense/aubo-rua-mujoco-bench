"""Independent, offline evidence validation. No policy, clock lock or integration."""
from .audit import records,verify,read,regrade,report_dir,write,lines,uid,require,Path
from .shared.wire import identity,sums
from .diagnose_belt import analyze
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import argparse,math,sys,traceback,time


def audit_initial(directory):
    rows=records(directory/"episodes.jsonl")
    plan={r["episode_id"]:r for r in read(directory/"plan.json")}
    results=[]
    for row in rows:
        key=row["episode_id"]
        source=directory/"episodes"/key/"initial.json"
        if not source.exists():
            require(not row["valid"],"missing initial state on valid row")
            continue
        case=plan[key]
        p=read(source)
        require(identity(p)==row["physics_hash"] and p["world"]=="RH/Z+" and p["dt"]==.002,
                "physical identity")
        require(len(p["qpos"])==len(case["mujoco_start_qpos"]),"qpos layout")
        d=max(abs(u-v) for u,v in zip(case["mujoco_start_qpos"],p["qpos"]))
        shaped=case["variant"] in ("low","high")
        # Archived q[0] has a different sample time from client t0.
        # Validate same-phase alignment separately in reset_check.
        masses=[b["mass"] for b in p["bodies"]]
        if shaped:
            expect=case["mass_kg"]
            if not isinstance(expect,list):expect=[expect]
            require(len(expect)==len(masses) and all(abs(a-b)<1e-8 for a,b in zip(expect,masses)),
                    "actual body mass/order")
        results.append(dict(task=case["task"],group=case["group_id"],variant=case["variant"],
                  episode=key,spec=case["spec_hash"],physics=row["physics_hash"],
                  source_qpos_max_abs=d,source_qpos_required=not shaped,unadjusted_match=d<=1e-7,
                  masses_kg=masses,configuration=identity(case["layout_spec"])))
    return results


def worker(path,check):
    try:
        begin=time.perf_counter()
        if check=="score":
            d=regrade(path)
            s=read(d/"summary.json")
            x=dict(count=s["count"],matched=s["matched"],authority_checked=s["authority_checked"],
                   authority_invalid=s["authority_invalid"])
            initial=audit_initial(path)
        else:
            d=analyze(path)
            s=read(d/"summary.json")
            x={k:v for k,v in s.items() if isinstance(v,int)}
            initial=[]
        return dict(source=path.name,check=check,path=d.name,summary=x,
                   seconds=time.perf_counter()-begin,initial=initial),None
    except Exception:
        return dict(source=path.name,check=check),traceback.format_exc()


def main(paths,jobs):
    require(jobs>0,"jobs")
    out=report_dir("verified")
    tasks=[(path,"score") for path in paths]
    tasks.extend((p,"belts") for p in paths if read(p/"run.json")["track"]=="belt")
    write(out/"plan.json",dict(command=sys.argv,work=[(p.name,q) for p,q in tasks]))
    print(out,flush=True)
    digest=[]; initial=[]; actor=[]; errors=[]
    with ProcessPoolExecutor(jobs) as pool:
        work=[pool.submit(worker,*t) for t in tasks]
        for j in work:
            res,error=j.result()
            initial.extend(res.pop("initial",[]))
            if error:
                errors.append(dict(**res,reason=error))
                print(error,flush=True)
                lines(out/"errors.jsonl",errors)
            elif res["check"]=="score":
                ds=out.parent/res["path"]
                actor.extend(records(ds/"authority.jsonl"))
            digest.append(res)
            lines(out/"checks.jsonl",digest)
    lines(out/"initial.jsonl",initial)
    lines(out/"authority.jsonl",actor)
    by=defaultdict(set)
    for i in initial:
        if i["task"]=="D01" and i["variant"]!="base":by[i["group"]].add(i["physics"])
    phase_count=sum(i["source_qpos_required"] and not i["unadjusted_match"] for i in initial)
    counters=Counter((r["mode"],r["clock"],r["budget"],r["variant"],r["stop_decision"],
                      r["retry_after_feedback"],r["retry_effective"]) for r in actor)
    fields=("mode","clock","budget","variant","stop_decision","retry_after_feedback","retry_effective")
    summary=dict(failed_checks=len(errors),initial_count=len(initial),different_before_phase_alignment=phase_count,
        source_total=sum(i["source_qpos_required"] for i in initial),
        d01_groups=len(by),d01_distinct_physics={k:len(v) for k,v in by.items()},
        scored=sum(x.get("summary",{}).get("matched",0) for x in digest),
        authority=len(actor),counters=[dict(zip(fields,k),n=n) for k,n in counters.items()],
        counterexamples=sum(x.get("summary",{}).get("negative_attempts",0) for x in digest),
        rejected=sum(x.get("summary",{}).get("negative_rejected",0) for x in digest))
    write(out/"summary.json",summary)
    print(out,{k:v for k,v in summary.items() if isinstance(v,int)},flush=True)
    (out/"SHA256SUMS").write_bytes(sums(out))
    verify(out,ready=False)
    require(not errors and all(len(x)==1 for x in by.values()) and
            summary["counterexamples"]==summary["rejected"],"audits have discrepancies")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    main(args.paths,args.jobs)
