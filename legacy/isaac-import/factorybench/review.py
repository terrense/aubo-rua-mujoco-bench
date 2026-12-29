"""Offline zero-input reset diagnostics. A large displacement is never a success."""
from pathlib import Path
import argparse
import json
import numpy as np
from . import DT


def summarize(root):
    meta=json.loads((root/"backend.json").read_bytes())
    b=meta["backend"]
    steps=meta["steps"]
    if not (meta["kind"]=="paired_reset" and meta["task_grade"] is None and
            b["pipeline"] is True and b["dynamics"] is True and b["device"].startswith("cuda")
            and b["broadphase"].lower()=="gpu" and abs(b["dt_s"]-DT)<1e-8 and 1<=steps<=5000):
        raise ValueError("backend or scope mismatch")
    with np.load(root/"trace.npz",allow_pickle=False) as z:
        ids,p,q,v,start,rot=(z[k] for k in ("ids","p","r","v","xyz0","quat0"))
        support,torque,lever,inertia=(z[k] for k in ("support","torque","lever","inertia_min"))
    n=len(ids)
    from .passive import resist
    if (meta["contact"] not in ("raw","passive") or support.shape!=(steps+1,n)
        or torque.shape!=(steps+1,n,3) or lever.shape!=(n,) or inertia.shape!=(n,)
        or not all(np.isfinite(x).all() for x in (support,torque,lever,inertia))
        or (meta["contact"]=="raw" and (lever.any() or torque.any()))):
        raise ValueError("contact mode or wrench stream mismatch")
    if (not n or ids.shape!=(n,2) or len(set(map(tuple,ids)))!=n or start.shape!=(n,3)
        or rot.shape!=(n,4) or p.shape!=(steps+1,n,3) or q.shape!=(steps+1,n,4)
        or v.shape!=(steps+1,n,6) or not all(np.isfinite(x).all() for x in (p,q,v,start,rot))
        or not np.allclose(np.linalg.norm(q,axis=2),1,atol=1e-5)
        or not np.allclose(np.linalg.norm(rot,axis=1),1,atol=1e-5)):
        raise ValueError("malformed reset trace")
    expected=np.stack([resist(w[:,3:],f,lever,inertia,DT) for w,f in zip(v,support,strict=True)])
    if (np.any(lever<0) or np.any(inertia<0) or not np.allclose(expected,torque,atol=1e-10,rtol=1e-8)
            or np.max((torque*v[:,:,3:]).sum(axis=2))>1e-10):
        raise ValueError("non-passive torque or force mismatch")
    if len({x["case_id"] for x in meta["inputs"]})!=len(meta["inputs"]):
        raise ValueError("duplicate input")
    if set(ids[:,0])!={x["case_id"] for x in meta["inputs"]}:
        raise ValueError("station mismatch")
    delta=np.linalg.norm(p-start,axis=2)*1000
    speed=np.linalg.norm(v[:,:,:3].astype(float),axis=2)*1000
    angle=2*np.degrees(np.arccos(np.clip(abs((q*rot).sum(2))/(
        np.linalg.norm(q.astype(float),axis=2)*np.linalg.norm(rot,axis=1)),0.,1.)))
    rows=[]
    for i,(case,name) in enumerate(ids.tolist()):
        rows.append(dict(case_id=case,body=name,initial_mm=round(float(delta[0,i]),5),
                         peak_mm=round(float(delta[:,i].max()),5),
                         peak_deg=round(float(angle[:,i].max()),5),
                         end_mm=round(float(delta[-1,i]),5),end_mm_s=round(float(speed[-1,i]),5)))
    return dict(kind="paired_reset",duration_s=round(steps*DT,6),starts=len(meta["inputs"]),
                worst_mm=max(r["peak_mm"] for r in rows),task_grade=None,measurements=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    value=summarize(args.root)
    if value!=json.loads((args.root/"summary.json").read_bytes()):
        raise ValueError("diagnostic summary changed")
    print(value["starts"],"starts, max displacement (mm)",value["worst_mm"])
