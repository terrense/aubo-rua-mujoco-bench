"""Join independently judged views to the predeclared grids. No success from unmatched cases."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json
from . import ROOT
from .plans import digest,read,write,validate,matrix,canonical
from .statistics import summarize
from .exchange import hashfile

def index(r):
    return (r["purpose"],r["task"],r["policy"],r["group_id"],r["variant"],r["fault_schedule_id"],
            r["replicate"],r["clock"]["rho"],r["clock"]["delay_ms"],r["budget"]["rounds"],r["budget"]["ticks"])

def desired(r):
    return (r["purpose"],r["code"],r["policy"],r["group_id"],r["variant"],r["fault_schedule_id"],
            r["replicate"],r["rho"],r["delay_ms"],r["budget"],r["deadline"])

def coverage(rows,name):
    targets=[r for r in validate(matrix(name)) if r["code"] in ("B01","C04","D01","D06","H02")]
    wanted={desired(r):r for r in targets}
    table={}
    for r in rows:
        k=index(r)
        if k in wanted:
            if k in table:raise ValueError("duplicate planned condition")
            table[k]=r
    def counts(group):
        observed=[table[k] for k in group if k in table]
        statuses=Counter(r["status"] for r in observed)
        statuses["unrun"]+=len(group)-len(observed)
        return dict(plan=len(group),executed=sum(x["executed"] for x in observed),
             **{k:statuses[k] for k in ("valid","timeout","infra_invalid","insufficient_evidence","unrun")},
             passed=sum(x["passed"] is True for x in observed),
             configurations=sorted({x["controller_sha256"] for x in observed}))
    tasks=defaultdict(list)
    for k in wanted:tasks[(k[1],k[2],k[7],k[9])].append(k)
    return dict(total=counts(wanted),cells=[dict(task=t,policy=p,rho=r,budget=b,**counts(keys))
       for (t,p,r,b),keys in tasks.items()],not_run=[r["episode_id"] for k,r in wanted.items() if k not in table])

def read_views(paths):
    rows=[];seen=set()
    for path in paths:
        if read(path/"complete.json")["rows"]!=hashfile(path/"episodes.jsonl"):raise ValueError("view digest")
        for line in (path/"episodes.jsonl").read_bytes().splitlines():
            r=json.loads(line)
            if r["episode_id"] in seen:raise ValueError("duplicate view")
            seen.add(r["episode_id"])
            rows.append(r)
    return rows

def summary(paths,out):
    rows=read_views(paths)
    out.mkdir(exist_ok=False,parents=True)
    counts=summarize(rows)
    counts.update(grids={k:coverage(rows,k) for k in ("expert","public","weights","recovery","timing")},
               views={p.name:read(p/"complete.json") for p in paths},scope="development, provisional, no merged engine scores")
    write(out/"counts.json",counts)
    historical=read(ROOT/"reports/signals/history.json")
    prior={r["signals"]["case_id"]:r for r in historical["rows"] if r["path"].startswith("live08/")}
    with (out/"cases.jsonl").open("xb") as f:
        for r in rows:
            old=prior.get(r["source_case_id"]) if (r["variant"]=="base" and r["fault"]=="normal"
                     and r["purpose"]=="pilot") else None
            valid=r["status"] in ("valid","timeout")
            base={k:r[k] for k in ("episode_id","policy","purpose","task","source_case_id","variant",
                                      "fault_schedule_id","replicate","status","passed","reasons")}
            base.update(rho=r["clock"]["rho"],budget=r["budget"]["rounds"],
                archived=None if not old else old["receipt"],frozen_replay=old and old["replayed"],
                new_signal_verdict=r.get("signal_status"),new_control_replay=r.get("control_replay"),
                reintegrated_legacy=r.get("legacy_passed"),public_conformance=r["passed"] if r["policy"]!="expert" else None,
                empirical_policy_solvable=valid and r["passed"] is True and r["policy"]!="expert"
                     and not r.get("metrics",{}).get("takeover",False))
            f.write(canonical(base)+b"\n")
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("views",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=summary(a.views,a.out)
    print(r["counts"])
    for k,v in r["grids"].items():print(k,{k:x for k,x in v["total"].items() if k!="configurations"})
if __name__=="__main__":main()
