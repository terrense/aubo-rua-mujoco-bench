"""Offline release audit. Separate catalog, judge, reset and completed-cycle evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from catalog import audit, cases
from . import ROOT
from .reference import regrade
from .review import summarize
from .example import verify

E=ROOT/"evidence"


def check(condition,label):
    if not condition:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_bytes())


def check_files():
    expected=read(E/"sha256.json")
    for name,digest in expected.items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise ValueError(name)
        check(hashlib.sha256(path.read_bytes()).hexdigest()==digest, "changed file: "+name)
    return len(expected)


def check_starts():
    compiled=read(E/"starts.json")
    ref={r["case_id"]:r["sha256"] for r in compiled["starts"]}
    check(len(ref)==len(compiled["starts"])==2400 and set(ref)=={r["case_id"] for r in cases()},
          "compiled inventory mismatch")
    evidence={}
    for layout in ("0","1","2","3","4","0-raw"):
        folder=E/"resets"/("L"+layout)
        meta=read(folder/"backend.json")
        raw=layout=="0-raw"
        check(meta["contact"]==("raw" if raw else "passive") and meta["steps"]==250,"reset treatment")
        ids={r["case_id"]:r["sha256"] for r in meta["inputs"]}
        num=int(layout[0])
        check(len(ids)==48 and ids=={r["case_id"]:ref[r["case_id"]]
              for r in cases(layout=num,seed=1000+10*num)}, "paired start mismatch")
        data=summarize(folder)
        check(data==read(folder/"summary.json"),"GPU summary mismatch "+layout)
        if not raw:
            for row in data["measurements"]:
                evidence[row["case_id"],row["body"]]=(row["peak_mm"],row["peak_deg"])
    pair=read(E/"paired.json")
    rows=pair["measurements"]
    check(pair["grade"] is None and len(rows)==len(evidence)==710 and
          evidence=={(r["case_id"],r["body"]):(r["physx_mm"],r["physx_deg"]) for r in rows}
          and all(np.isfinite([r["mj_mm"],r["mj_deg"]]).all() for r in rows),"cross-engine mismatch")
    return dict(compiled=len(ref),gpu_starts=240,raw_controls=48,bodies=len(rows),
                task_grades_from_static_resets=0)


def full(jobs):
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        out=Path(tmp)/"starts"
        def run(module,*args):
            subprocess.run([sys.executable,"-B","-X","utf8","-m",module,*args],
                           check=True,cwd=ROOT)
        run("factorybench.compile","--sample","all","--audit-only","--jobs",str(jobs),"--out",out)
        check(read(out/"manifest.json")==read(E/"starts.json"),"compiler drift")
        run("factorybench.pair","--out",out/"paired.json")
        check(read(out/"paired.json")==read(E/"paired.json"),"CPU reference drift")
        for kind in ("handoff","workshop"):
            verify(kind,Path(tmp)/kind)
        subprocess.run([sys.executable,"-B","-X","utf8",ROOT/"workshop/test_evidence.py",
                        Path(tmp)/"workshop"],check=True,cwd=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true",help="also compile all, rerun CPU settling and both offline reviews")
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    check(args.jobs>0,"jobs")
    print("pinned files",check_files(),flush=True)
    print("development catalog",audit()["cases"],flush=True)
    print("archived judgments",regrade(),flush=True)
    print("paired resets",check_starts(),flush=True)
    if args.full:
        full(args.jobs)
    print("audit complete",flush=True)


if __name__=="__main__":
    main()
