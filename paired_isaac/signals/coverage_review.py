"""Separate passive starts, simultaneous motion and literal two-pad lifting evidence."""
from collections import Counter, defaultdict
import argparse
import hashlib
import numpy as np

from factorybench.pair import compare, engine, resolve, DT
from benchmark.stage3.coop import pair
from benchmark.stage3.fixtures import stock
from .core import ARMS, Tape, longest, norm
from .coverage import (Path, ROOT, read, write, csv_rows, inventory, assignment,
                       layout, need, mj, summarize)


def mapping(key, assets):
    """Resolve catalog tags to physical free bodies, excluding distractors."""
    if not assets:
        return {}
    code, slug = key.split("/")
    i, seed = int(slug[1]), int(slug[3:])
    if code[0] in "AH":
        by_body = {name:d["id"] for name,d in assignment(code,seed,layout(code,seed)["side"]).items()}
    elif code[0] == "E":
        by_body = {"part_"+n:next(x for x in assets if x.partition("_")[0] == short)
                   for n,short in stock(code,i,seed).items()}
    elif code in ("F03","F05"):
        by_body = dict(zip(("payload","second"),pair(code,seed),strict=True))
    else:
        by_body = {"payload":assets[0]}
    need(sorted(by_body.values())==sorted(assets), "unresolved tags "+key)
    return by_body


def dynamic(catalog):
    rows=[]
    for folder in sorted((ROOT/"qualification/live08").glob("???")):
        if not folder.is_dir():
            continue
        t=Tape(folder)
        need(t.pinned is True,"unverified dynamic trace")
        key=t.scene["case_id"]
        for name,asset in mapping(key,catalog[key]).items():
            p,_=t.obj(name)
            on=t.other(name)
            lifted=p[:,2]-p[0,2]
            arms=[arm for arm in ARMS if arm+"_jaw0_pad" in t.ids]
            pads=[t.ids[f"{arm}_jaw{j}_pad"] for arm in arms for j in (0,1)]
            supported=t.hit((on>=0)&~np.isin(on,pads))
            for arm in arms:
                held=t.fingers(on,arm)[0]
                if held.any():
                    air=held & ~supported
                    high=air & (lifted>.078)
                    rows.append(dict(case_id=key,body=name,asset_id=asset,arm=arm,
                                     longest_grip_ticks=longest(held),
                                     peak_free_lift_mm=round(float(np.max(lifted[air],initial=0))*1000,4),
                                     direct_ticks=longest(high)))
    return rows


def angle_deg(x,y):
    dot=abs(np.sum(x*y,axis=-1))/(norm(x)*norm(y))
    return np.degrees(2*np.arccos(np.clip(dot,0.,1.)))


def mic_samples(old,catalog):
    """Reintegrate held MuJoCo controls to compare matching times, not peak indices."""
    entries=[]
    for i in range(5):
        with np.load(ROOT/f"evidence/resets/L{i}/trace.npz",allow_pickle=False) as z:
            ids=z["ids"].tolist()
            attitude=z["r"].astype(float)
            reference=z["quat0"].astype(float)
            speed=z["v"].astype(float)
        for j,(key,name) in enumerate(ids):
            if name!="payload" or "018_microphone" not in catalog[key]:
                continue
            code,slug=key.split("/")
            k=(code,i,int(slug[3:]))
            m=engine(code).model(*k)
            need(m.opt.timestep==DT and not m.actuator_trntype.any(),"actuation mismatch")
            d=mj.MjData(m)
            d.qpos[:]=resolve(*k)["start_qpos"]
            d.ctrl[:]=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]
            body=m.body(name)
            mj.mj_forward(m,d)
            qt=[d.xquat[body.id].copy()]
            for _ in range(250):
                mj.mj_step(m,d)
                mj.mj_kinematics(m,d)
                qt.append(d.xquat[body.id].copy())
            qt=np.asarray(qt)
            phys=attitude[:,j]
            v=speed[-1,j]
            gap=angle_deg(qt,phys)
            row=old[(key,name)]
            need(abs(angle_deg(qt,qt[0]).max()-row["mj_deg"])<.0001,"MuJoCo reference")
            need(abs(angle_deg(phys,reference[j]).max()-row["physx_deg"])<.0001,"PhysX reference")
            entries.append(dict(**row,
                abs_peak_diff_deg=round(abs(row["physx_deg"]-row["mj_deg"]),5),
                initial_gap_deg=round(float(gap[0]),5),simultaneous_peak_deg=round(float(gap.max()),5),
                simultaneous_peak_tick=int(gap.argmax()),final_gap_deg=round(float(gap[-1]),5),
                physx_final_mm_s=round(float(norm(v[:3]))*1000,5),
                physx_final_rad_s=round(float(norm(v[3:])),5),
                last100ms_angular_excursion_deg=round(float(angle_deg(phys[-51:],phys[-51]).max()),5)))
    return entries


def audit(root):
    inv=inventory()
    catalog={f'{s["code"]}/L{s["layout"]}-{s["seed"]}':s["assets"].split()
             for s in csv_rows("cases.csv")}
    olds=read(ROOT/"evidence/paired.json")["measurements"]
    old={(r["case_id"],r["body"]):r for r in olds}
    expected={r["case_id"]:r for r in inv["missing"]}
    pins={r["case_id"]:r["sha256"] for r in read(ROOT/"evidence/starts.json")["starts"]}
    packs=[root/code for code in sorted(inv["counts"])]
    hashes={}
    for folder in packs+[root/"smoke"]:
        info=read(folder/"backend.json")
        need(info["steps"]==250 and info["contact"]=="passive" and info["shape"]=="round",
             "wrong reset configuration")
        for r in info["inputs"]:
            need(pins[r["case_id"]]==r["sha256"] and r["case_id"] in expected,
                 "unmatched case fingerprint")
        hashes[folder.name]={k:hashlib.sha256((folder/k).read_bytes()).hexdigest()
                             for k in ("trace.npz","backend.json")}
    smoke=summarize(root/"smoke")["measurements"]
    need(len({x["case_id"] for x in smoke})==1,"unexpected smoke")
    new=compare(packs)
    add={(r["case_id"],r["body"]):r for r in new["measurements"]}
    need(new["grade"] is None and len(new["measurements"])==len(add) and not set(old)&set(add)
         and {k for k,n in add}==set(expected),"duplicate/omitted passive control")
    static=defaultdict(list)
    for k in sorted({k for k,n in old}|set(expected)):
        for body,asset in mapping(k,catalog[k]).items():
            need((k,body) in old or (k,body) in add,"missing body "+k+" "+body)
            static[asset].append([k,body])
    for k,d in expected.items():
        need([k,d["body"]] in static[d["asset_id"]],"wrong added body")
    need(set(static)=={o["id"] for o in csv_rows("objects.csv")},"uncovered asset")
    grasp=dynamic(catalog)
    two=defaultdict(set)
    for r in grasp:
        if r["direct_ticks"]>=50:
            two[r["asset_id"]].add(r["case_id"].split("/")[0])
    multi={a:sorted(tasks) for a,tasks in two.items() if len(tasks)>=2}
    mic=mic_samples(old,catalog)
    peak=[r for r in olds if abs(r["mj_deg"]-r["physx_deg"])>10.]
    summary=dict(historical_cases=inv["historical_cases"],historical_trajectories=len(old),
                 historical_assets=len(inv["observed"]),added_cases=len(expected),
                 added_batches=inv["counts"],added_trajectories=len(add),static_assets=len(static),
                 live08_gripped_assets=len({r["asset_id"] for r in grasp}),
                 live08_direct_assets=len(two),live08_two_process_assets=len(multi),
                 historical_peak_diff_over_10_deg=len(peak),
                 over_10_by_code=dict(Counter(r["case_id"][:3] for r in peak)),
                 over_10_mic=sum(r["abs_peak_diff_deg"]>10 for r in mic),
                 simultaneous_over_10_mic=sum(r["simultaneous_peak_deg"]>10 for r in mic))
    return dict(grade=None,summary=summary,smoke_excluded=smoke[0]["case_id"],raw=hashes,
                supplement=inv["missing"],paired_controls=new,static_witnesses=static,
                live08_two_pad_grips=grasp,live08_two_process_lifts=multi,historical_mic=mic)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.folder)
    write(args.out,result)
    print(result["summary"])
