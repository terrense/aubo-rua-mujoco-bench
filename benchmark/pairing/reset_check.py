"""Reconstruct only reset and the archival sample phase, not policy trajectories."""
import argparse,importlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from .audit import report_dir,checked_run,read,identity,write,lines,Path,require,read_record
from .runner import MODULE,physical


def reconstruct(case):
    t=case["task"]
    env=importlib.import_module("benchmark.pairing."+MODULE[t]).Env(case)
    q=case["mujoco_start_qpos"]
    actual=physical(env)
    if t=="B01":
        env.advance(1)
        legacy_t=env.d.time
        q0=env.robot.positions[0]
        source="after first dwell step"
    elif t=="H02":
        legacy_t,q0=env.s.frames[0][:2]
        source="before fixture warmup"
    else:
        legacy_t,q0=env.s.hist[0][:2]
        source="first retained station history sample"
    reference=read_record(t,case["layout"],case["seed"])
    delta=max(abs(a-b) for a,b in zip(q,actual["qpos"]))
    z=np.asarray(q0)-q
    paired=case["variant"] in ("low","high")
    return dict(id=case["case_id"],task=t,variant=case["variant"],source=source,
                reference_time_s=reference["t0"],sample_time_s=round(legacy_t,6),client_time_s=actual["t0"],
                different_physics=paired,reference_minus_client_max_abs=delta,aligned_max_abs=float(np.abs(z).max()),
                aligned=bool(np.array_equal(np.round(q0,8),q) and reference["t0"]==round(legacy_t,6)),
                physics_hash=identity(actual))


def check(paths,jobs):
    dest=report_dir("resets")
    cases={}; outputs={}; runs={}
    for path in paths:
        cfg,rows,digest=checked_run(path)
        runs[path.name]=digest
        for r in rows:
            if "physics_hash" not in r:continue
            k=r["case_id"]
            case=read(path/"episodes"/r["episode_id"]/"case.json")
            require(case["spec_hash"]==r["spec_hash"] and case["case_id"]==k,"case")
            if k in cases:require(cases[k]["spec_hash"]==case["spec_hash"],"conflicting case")
            cases[k]=case
            outputs.setdefault(k,[]).append(r["physics_hash"])
    write(dest/"plan.json",dict(sources=runs,case_ids=sorted(cases)))
    results=[]
    with ProcessPoolExecutor(jobs) as pool:
        for item in pool.map(reconstruct,cases.values()):
            values=outputs[item["id"]]
            item.update(copies=len(values),same_reset=all(v==item["physics_hash"] for v in values))
            results.append(item)
    lines(dest/"resets.jsonl",results)
    reg=[i for i in results if not i["different_physics"]]
    cfg=dict(reset_count=len(results),episodes=sum(x["copies"] for x in results),
             reset_matches=sum(x["same_reset"] for x in results),
             archival_count=len(reg),archival_matches=sum(x["aligned"] for x in reg),
             by_task={t:dict(n=len(a),matched=sum(x["aligned"] for x in a),
                      phase=[a[0]["sample_time_s"],a[0]["client_time_s"]],
                      max_direct=max(x["reference_minus_client_max_abs"] for x in a),
                      max_aligned=max(x["aligned_max_abs"] for x in a))
                      for t in sorted(set(x["task"] for x in reg)) if (a:=[x for x in reg if x["task"]==t])})
    write(dest/"summary.json",cfg)
    print(dest,cfg)
    require(all(x["same_reset"] for x in results) and all(x["aligned"] for x in reg),"reset differences")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    check(args.paths,args.jobs)
