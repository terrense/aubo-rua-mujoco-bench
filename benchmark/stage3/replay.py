"""Independently integrate the first reset in each physical layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from .run import CODES, DEST, episode, ids, pathof, load


def check(case):
    ref=load(pathof(DEST,*case))
    data,_=episode(*case)
    if data!=ref or not data["passed"]:
        raise ValueError((case,[k for k,v in data.items() if ref.get(k)!=v]))
    return dict(code=case[0], layout=case[1], seed=case[2], trajectory_sha256=data["trajectory_sha256"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--families",default="ABCDEFGH")
    p.add_argument("--out",type=Path,default=DEST/"replay")
    a=p.parse_args()
    cases=[x for x in ids() if x[0][0] in a.families and x[2]%10==0]
    if not cases:
        p.error("no tasks")
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    with ProcessPoolExecutor(a.jobs) as ex:
        tasks={ex.submit(check,x):x for x in cases}
        for j,f in enumerate(as_completed(tasks),1):
            case=tasks[f]
            key=case[0][0]
            data.setdefault(key,[]).append(f.result())
            print(j,case,flush=True)
            if len(data[key])==30:
                batch=sorted(data[key],key=lambda x:(x["code"],x["layout"]))
                (a.out/(key+".json")).write_bytes((json.dumps(batch,indent=1)+"\n").encode())


if __name__=="__main__":
    main()
