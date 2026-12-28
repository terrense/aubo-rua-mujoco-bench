"""Offline re-integration of frozen shopfloor prefixes. No provider access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from benchmark import ROOT
from benchmark.scenes import _bind
from benchmark.shopfloor import replay as old

SOURCE = ROOT / "benchmark_release" / "shopfloor"
PLAN = [
    ("compound",14,2,None),
    ("compound",14,568,None),
    ("compound",15,2,None),
    ("jam",10,442,None),
    ("jam",10,2,None),
    ("compound",14,568,"i5h.press"),
    ("compound",14,2,"i5h.press"),
    ("jam",10,442,"station.panel"),
    ("jam",10,2,"station.panel"),
]


def state(sim):
    data, model = sim.d, sim.m
    kind = mj.mjtState.mjSTATE_INTEGRATION
    x = np.empty(mj.mj_stateSize(model,kind))
    mj.mj_getState(model,data,x,kind)
    return dict(integration=x, qvel=data.qvel.copy(),
                warmstart=data.qacc_warmstart.copy(), contacts=data.contact.geom.copy(),
                distances=data.contact.dist.copy(),force=data.efc_force.copy())


def one(job):
    root, (condition,n,ms,forced) = job
    path=SOURCE/"runs"/"deepseek"/"realtime"/condition/"record.json"
    source=json.loads(path.read_bytes())
    name=f"{condition}-{n}-{ms}-{forced or 'reference'}"
    dest=root/name
    dest.mkdir()
    class Fork(old.Replay):
        @property
        def cost_ms(self):
            return ms if len(self.rows)==n else 2

        def decide(self,view):
            i=len(self.rows)
            if i==n:
                np.savez_compressed(dest/"state.npz",**state(self.env.sim))
            choice=super().decide(view)
            if i==n and forced:
                # The runner has already charged the same decision time. Only
                # the submitted action changes. Rebuild the receipt state from
                # the true prefix, removing the discarded counterfactual choice.
                rs = [h["result"] for h in view["payload"]["history"]
                      if h["result"].get("status")=="completed"]
                self.policy.count=old.Counter(r["skill"] for r in rs)
                self.policy.blocked=bool(rs[-1].get("stalled"))
                act=("press_stop","i5H") if forced=="i5h.press" else ("check_run","system")
                self.policy.emit(*act,"prefix experiment")
                choice=old.Decide(forced,{})
                self.rows[-1]["choice"]=old.dataclasses.asdict(choice)
            if i==n:
                np.savez_compressed(dest/"arrival.npz",**state(self.env.sim))
            return choice

    run=_bind(old.replay,Replay=Fork,cue=lambda trace, variant:n)
    result=run(source,name,dest)
    record=json.loads((dest/"record.json").read_bytes())
    turn=record["steps"][n]
    # Verify original public observations, latent sampled states and receipts
    # over the entire matched prefix (the source routine also checks these).
    if any(a["view"]["payload"]!=b["view"]["payload"] or a["after"]!=b["after"]
           for a,b in zip(record["steps"][:n],source["steps"][:n])):
        raise ValueError("prefix mismatch")
    result.update(name=name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  prefix=n,submitted=turn["choice"].get("capability"),
                  arrival_tray_m=turn["arrival"]["tray_m"],actor="experimenter",
                  declaration=record["finish"],budget=32,finish_in_budget=True,
                  api_calls=0,latency_source="synthetic_replayed_ms")
    print(name,result["passed"],result["submitted"],result["drive"],flush=True)
    return result


def compare(a,b):
    out={}
    with np.load(a) as x, np.load(b) as y:
        for k in x.files:
            out[k]=None if x[k].shape!=y[k].shape else float(np.max(np.abs(x[k]-y[k]),initial=0))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--references",type=Path,help="reuse the five matched unmodified rule forks")
    args=p.parse_args()
    root=ROOT/"runs"/("shop-prefix-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    root.mkdir(parents=True,exist_ok=False)
    print(root,flush=True)
    jobs=PLAN if not args.references else PLAN[5:]
    command="python -B -m benchmark.pairing.legacy"
    records=[]
    if args.references:
        command += " --references runs/"+args.references.name
        summary=json.loads((args.references/"summary.json").read_bytes())
        records=summary["episodes"][:5]
        for r,(condition,n,ms,forced) in zip(records,PLAN[:5],strict=True):
            assert r["name"]==f"{condition}-{n}-{ms}-reference"
            path=SOURCE/"runs"/"deepseek"/"realtime"/condition/"record.json"
            if r["source_sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("input changed")
    old.dump(root/"plan.json",dict(jobs=jobs,command=command,
                                   original_path="benchmark_release/shopfloor/runs/deepseek/realtime"))
    with ProcessPoolExecutor(args.jobs) as pool:
        records.extend(pool.map(one,[(root,cfg) for cfg in jobs]))
    paired=[]
    for i,j in ((0,1),(1,5),(0,6),(3,4),(3,7),(4,8)):
        a,b=((args.references if args.references and k<5 else root)/records[k]["name"] for k in (i,j))
        paired.append(dict(a=a.name,b=b.name,pre=compare(a/"state.npz",b/"state.npz"),
                           action_start=compare(a/"arrival.npz",b/"arrival.npz")))
    old.dump(root/"summary.json",dict(episodes=records,paired=paired))
    if any(v!=0 for z in paired for v in z["pre"].values()):
        raise ValueError("pre-decision mismatch")
    waits={r["name"]:r["first_ms"] for r in records}
    if any(v!=0 for z in paired if waits[z["a"]]==waits[z["b"]] for v in z["action_start"].values()):
        raise ValueError("matched delay yielded an action-start mismatch")
    print("verified",len(records),len(paired))


if __name__=="__main__":
    main()