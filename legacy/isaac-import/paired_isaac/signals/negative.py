"""Mutate private in-memory copies. Integrity checks never short-circuit physical scoring."""
import argparse
import hashlib
import io
from pathlib import Path
import numpy as np
from . import check, evaluate
from .core import Tape, ROOT, need
from .coverage import write


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def alter(t, base, case):
    if case=="wrong_position_one_tick":
        t.obj("payload")[0][-100,0]+=.04
    if case=="sliding_one_tick":
        t.obj("payload")[1][-100,0]=.1
    if case=="drop":
        lift=next(x["start"] for x in base["events"] if x["kind"]=="giver")
        t.obj("payload")[0][lift+60,2]=.60
    if case=="borrow_table_A":
        # Redirect one actual world support from B to A. The static-body
        # sentinel in detail must follow the geom; positions are unchanged.
        ix=np.flatnonzero(t.b==t.ids["table_B"])[-1]
        t.b[ix]=t.ids["table_A"]
        t.contacts[ix,2]=t.b[ix]
        t.detail[ix,5]=-t.b[ix]-1
    if case=="cohold_pulse":
        # Keep just the last 40 receiving samples before breaking a single
        # one. This is a threshold control and a one-sample mutation of it.
        start,end=next((x["start"],x["end"]) for x in base["events"] if x["kind"]=="cohold")
        on=t.other("payload")
        rows=(on==t.ids["i5H_jaw0_pad"])&(t.t>=start)&(t.t<end-40)
        t.contacts[rows,3]=0.
    if case=="split_hold":
        start,end,_=base["metrics"]["hold"]["accepted"]
        t.q[start+160:end-160,16]=0.
    if case=="lost_rebound":
        t.q[-1,16]=.006
    if case=="scale_bias":
        name,g=("payload","tray") if t.code=="C04" else ("load0","scale0")
        rows=t.other(name)==t.ids[g]
        t.contacts[rows,3]*=.5
    if case=="heavy_shift":
        name="load1" if base["metrics"]["observed_light"]=="load0" else "load0"
        t.obj(name)[0][-1,0]+=.006
    if case=="spring_closes_early":
        k=base["metrics"]["completion_ticks"]["cross"]
        t.q[k,16]=np.radians(64.99)
    if case=="scan_gap":
        sample=np.flatnonzero(t.data["scan_hit"]>=0)
        t.data["scan_hit"][sample[len(sample)//2]]=-2
    if case=="missing_drive":
        t.data["belt_drive"][np.flatnonzero(t.data["belt_drive"])[0]]=0
    if case=="no_alarm":
        t.data["jam_alarm"][:]=0
    if case=="late_ray":
        seen=base["metrics"]["reprojected_rim_first"]
        t.data["rim_hit"][seen+1]=t.data["rim_hit"][seen]
        t.data["rim_hit"][seen]=-2


def test_copy(folder,case,rule):
    base=check(folder)
    need(base["passed"] is True,"positive unavailable "+str(folder))
    t=Tape(folder)
    before={k:digest(v) for k,v in t.data.items()}
    alter(t,base,case)
    control=None
    if case=="cohold_pulse":
        control=evaluate(t)
        need(control["passed"] is True and control["metrics"]["cohold_ticks"]==40,
             "threshold control not accepted")
        before={k:digest(v) for k,v in t.data.items()}
        start=next(x["start"] for x in control["events"] if x["kind"]=="cohold")
        rows=(t.other("payload")==t.ids["i5H_jaw0_pad"])&(t.t==start+20)
        t.contacts[rows,3]=0.
    after={k:digest(v) for k,v in t.data.items()}
    changed={k:[before[k],after[k]] for k in before if before[k]!=after[k]}
    need(changed,"mutation changed no samples")
    with io.BytesIO() as stream:
        np.savez_compressed(stream,**t.data)
        modified=hashlib.sha256(stream.getbuffer()).hexdigest()
    # A synthetic copy is not a newly verified file. Evaluate only semantic
    # checks and never treat its inherited pin as validation.
    t.pinned=None
    result=evaluate(t)
    need(result["status"]=="fail" and result["checks"].get(rule) is False,
         f"undetected {case} {result['reasons']}")
    return dict(case=case,source=folder.name,code=t.code,changed=changed,
                baseline_sha256=t.hashes["physics.npz"],modified_sha256=modified,
                integrity_reject=modified!=t.hashes["physics.npz"],
                rejected_by=rule,semantic_reject=result["checks"][rule] is False,
                control_ticks=control["metrics"]["cohold_ticks"] if control else None,
                post_ticks=result["metrics"].get("cohold_ticks") if control else None)


def negatives(proof=None):
    cases=[("B01","wrong_position_one_tick","placed"),("B01","sliding_one_tick","placed"),
           ("B01","drop","no_forbidden"),("B01","borrow_table_A","no_forbidden"),
           ("B01","cohold_pulse","cohold"),
           ("A04","split_hold","continuous_hold"),("H06","split_hold","continuous_hold"),
           ("H06","lost_rebound","spring_return"),("A04","lost_rebound","spring_return"),
           ("C04","scale_bias","weight_accuracy"),("H02","scale_bias","weight_difference"),
           ("H02","heavy_shift","heavy_retained"),("F02","spring_closes_early","held_through_cross")]
    rows=[test_copy(ROOT/"qualification/live08"/code,case,rule) for code,case,rule in cases]
    if proof is not None:
        for code,case,rule in [("D03","scan_gap","continuous_scan"),
                               ("D01","missing_drive","drive_edges"),
                               ("D01","late_ray","observed_rim"),("D06","no_alarm","jam_before_stop")]:
            folder=next(f for f in sorted(proof.glob(code+"-*")) if f.is_dir() and check(f)["passed"])
            rows.append(test_copy(folder,case,rule))
    return dict(semantic_rejections=sum(r["semantic_reject"] for r in rows),
                integrity_rejections=sum(r["integrity_reject"] for r in rows),
                task_grade=None,tests=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--campaign",type=Path)
    args=parser.parse_args()
    result=negatives(args.campaign)
    write(args.out,result)
    print(result["semantic_rejections"],"semantic",result["integrity_rejections"],"integrity")
