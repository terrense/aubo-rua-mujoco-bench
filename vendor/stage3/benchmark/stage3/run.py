"""Rule-only, development qualification for the 48 x 5 x 10 MuJoCo matrix."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
import argparse
import gzip
import json
import hashlib
import traceback
import time

import mujoco
import numpy as np

from benchmark import ROOT
from ..stage2.run import canonical, digest, FAMILIES, CODES, ENGINES
from ..factory.assets import catalog

DEST = ROOT / "benchmark_release" / "stage3"
VALID = {item["id"] for item in catalog()}


def engine(code):
    if code not in CODES:
        raise ValueError(code)
    return import_module("benchmark.stage3." + ENGINES[code[0]])


def ids(codes=CODES):
    for j in range(10):
        for code in codes:
            for layout in range(5):
                yield code, layout, 1000 + layout * 10 + j


def pathof(root, code, layout, seed):
    return root / "records" / code / f"L{layout}-{seed}.json.gz"


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def packed(obj):
    return gzip.compress(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode(),mtime=0)


def mark(code,evidence):
    result=canonical(engine(code).judge(code,evidence))
    if not isinstance(result,dict) or not result or any(type(v) is not bool for v in result.values()):
        raise ValueError("judge requires boolean checks")
    return result


def episode(code,layout,seed):
    module=engine(code)
    raw=module.run(code,layout,seed)
    t=np.asarray(raw.pop("time"),float)
    q=np.asarray(raw.pop("qpos"),float)
    if len(t)<3 or q.ndim!=2 or len(q)!=len(t) or min(np.diff(t))<=0 or not np.isfinite(q).all():
        raise ValueError("invalid physics record")
    if np.ptp(q[:,:16],axis=0).max()<.01:
        raise ValueError("no arm motion")
    arrays=dict(time=t,qpos=q)
    for k in ("qvel","ctrl","flags"):
        if k in raw:
            arrays[k]=np.asarray(raw.pop(k))
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("non-finite samples")
    data=canonical(raw)
    if not data["initial"] or not data["events"] or not data["layout_spec"]:
        raise ValueError("missing setup")
    if not isinstance(data["assets"],list) or set(data["assets"])-VALID:
        raise ValueError(f"asset references {data['assets']}")
    checks=mark(code,data["evidence"])
    data.update(code=code,layout=layout,seed=seed,solver="rule",mujoco=mujoco.__version__,
                duration_s=round(float(t[-1]-t[0]),6),checks=checks,passed=all(checks.values()),
                frames=len(t),trajectory_sha256=digest(arrays),start_qpos=q[0].round(8).tolist(),
                final_qpos=q[-1].round(8).tolist(),t0=round(float(t[0]),6))
    return data,arrays


def execute(root,case,verify=False,motion=None):
    code,layout,seed=case
    path=pathof(root,*case)
    start=time.perf_counter()
    try:
        data,a=episode(*case)
        if verify:
            old=load(path)
            if data!=old:
                raise ValueError("replay mismatch: "+str([k for k in data if data[k]!=old.get(k)]))
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                old=load(path)
                if old!=data:
                    tgt=root/"attempts"/code/(path.name[:-8]+"-"+hashlib.sha256(path.read_bytes()).hexdigest()[:12]+".json.gz")
                    tgt.parent.mkdir(parents=True,exist_ok=True)
                    tgt.write_bytes(path.read_bytes())
            tmp=path.with_suffix(".tmp")
            tmp.write_bytes(packed(data))
            tmp.replace(path)
        if motion:
            target=motion/code/(path.name[:-8]+".npz")
            target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,**a)
        return data["passed"],time.perf_counter()-start,[k for k,v in data["checks"].items() if not v]
    except Exception:
        return False,time.perf_counter()-start,[traceback.format_exc()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--families",default="ABCDEFGH")
    p.add_argument("--codes",nargs="+",choices=CODES)
    p.add_argument("--layouts",nargs="+",type=int,choices=range(5))
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--resume",action="store_true",help="skip existing passes")
    p.add_argument("--motion",type=Path,help="also store sampled arrays in this scratch directory")
    a=p.parse_args()
    codes=a.codes or [c for c in CODES if c[0] in a.families.upper()]
    cases=[c for c in ids(codes) if (not a.seeds or c[2] in a.seeds) and (not a.layouts or c[1] in a.layouts)]
    if not cases or len(set(cases))!=len(cases):
        p.error("invalid selection")
    if a.resume and a.verify:
        p.error("cannot skip verification")
    if a.resume:
        cases=[x for x in cases if not pathof(a.out,*x).is_file() or not load(pathof(a.out,*x))["passed"]]
    ok=0
    start=time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs={pool.submit(execute,a.out,c,a.verify,a.motion):c for c in cases}
        for j,job in enumerate(as_completed(jobs),1):
            success,secs,msg=job.result()
            ok+=int(success)
            print(j,*jobs[job],"PASS" if success else "FAIL",round(secs,3),*msg,flush=True)
    print("verified" if a.verify else "qualified",ok,"/",len(cases),round(time.perf_counter()-start,2))
    if ok!=len(cases):
        raise SystemExit(1)


if __name__=="__main__":
    main()
