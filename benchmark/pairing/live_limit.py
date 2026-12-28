"""MuJoCo fork at the first physical cue. The continuously observing probe is not an agent."""
from .live_delay import replay,stop
from .shared.wire import *
from .shared.belt import COLUMNS
import argparse,gzip
from concurrent.futures import ProcessPoolExecutor


def work(input):
    case,folder,delay=input
    c=read(folder/"case.json")
    h=records(folder/"public.jsonl")
    raw=json.loads(gzip.decompress((folder/"signals.json.gz").read_bytes()))
    where=next(i for i,step in enumerate(h)
        if step["obs"]["sensors"]["drive_enabled"] and not step["obs"]["sensors"]["monitor_armed"])
    e=replay(c,raw,h,where)
    observed=e.tick
    while not e.protection and e.tick<e.deadline:
        s=e.observe()
        if s["stall_alarm"] or (s["center_in_pick_window"] and s["optical_latched"]):break
        e.advance(1)
    cue=e.tick
    if not e.s.running or e.protection:raise ValueError("no live cue")
    row=e.rows[-1]
    result=dict(episode=c["episode_id"],condition=case,original_mode=c["mode"],
        original_clock=c["clock"],prefix_match_ticks=observed,ideal_sample_tick=cue,initial_x_m=row[1])
    if delay is None:
        while e.tick<e.deadline and not e.protection:e.advance(1)
        if not e.protection:raise ValueError("missing protection edge")
        return dict(**result,boundary=e.tick,zero_motion_budget_ms=2*(e.tick-cue))
    event=stop(e,delay)
    return dict(**result,**event,steady_after_action=bool(abs(e.rows[-1][2])<.004),
        centre_at_end=e.rows[-1][1],cue_to_off_ms=2*(event["edge"]-cue) if event["edge"] else None)


def main(root,dest,jobs):
    cfg,rows,digest=checked_run(root)
    require(cfg["policy_family"]=="RUA-DeepSeek","wrong client")
    # First qualifying trace in the original randomised plan irrespective of success.
    queue={}
    for row in rows:
        if not row["valid"] or row["variant"] not in ("normal","jam") or row["mode"]!="rule":continue
        folder=root/"episodes"/row["episode_id"]
        if any(x["obs"]["sensors"]["drive_enabled"] for x in records(folder/"public.jsonl")):
            queue.setdefault(row["variant"],folder)
    dest.mkdir(parents=True,exist_ok=False)
    out=dict(source=digest,interpretation="Artificial 500 Hz observation, original controller, no new inference or recovery credit",probes={})
    with ProcessPoolExecutor(jobs) as pool:
        tasks=[(k,d,t) for k,d in queue.items() for t in [None,0]]
        base=list(pool.map(work,tasks))
        more=[]
        for k,d in queue.items():
            coast,immediate=[x for x in base if x["condition"]==k]
            require(immediate["manual_off"],"no immediate manual stop")
            predicted=coast["boundary"]-immediate["edge"]
            more.extend((k,d,predicted+i) for i in [-1,0,1])
            out["probes"][k]=dict(coast=coast,immediate=immediate,tests=[])
        for x in pool.map(work,more):
            out["probes"][x["condition"]]["tests"].append(x)
    for k,v in out["probes"].items():
        passed=[x["age_ticks"] for x in v["tests"] if x["manual_off"] and
                (k=="jam" or .253<x["centre_at_end"]<.405)]
        failed=[x["age_ticks"] for x in v["tests"] if not x["manual_off"] and x["protected"]]
        v["confirmed_latest_ms"]=max(passed)*2 if passed and max(passed)+1 in failed else None
        print(k,v["confirmed_latest_ms"],v["immediate"]["cue_to_off_ms"])
    write(dest/"summary.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args()
    main(a.root,a.dest,a.jobs)
