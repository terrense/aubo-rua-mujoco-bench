"""Audit physical starts, rerun judges and index task-specific object assignments."""
import argparse
import csv
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .run import CODES, DEST, VALID, FAMILIES, engine, load, pathof, mark, ids
from ..stage2.audit import invalidate


def token(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def sha(x):
    return hashlib.sha256(token(x).encode()).hexdigest()


def ensure(test,why):
    if not test:
        raise ValueError(why)


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit_row(root,case):
    code,layout,seed=case
    path=pathof(root,*case)
    r=load(path)
    ensure((r["code"],r["layout"],r["seed"])==case and r["solver"]=="rule",case)
    ensure(r["frames"]>2 and r["duration_s"]>0 and r["start_qpos"]!=r["final_qpos"],case)
    ensure(r["initial"] and r["layout_spec"] and not set(r["assets"])-VALID,case)
    checks=mark(code,r["evidence"])
    ensure(checks==r["checks"] and all(checks.values())==r["passed"],case)
    neg=deepcopy(r["evidence"])
    invalidate(code,neg)
    reject=[k for k,v in mark(code,neg).items() if not v]
    ensure(not r["passed"] or reject,("accepted corrupt witness",case))
    return r,reject


def rows(root,keys):
    # Resolve all imports on one thread (some prior engines reuse the same module).
    for k in sorted(set(c[0] for c in keys)):
        engine(k)
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda key:audit_row(root,key),keys))


def inspect_group(group):
    cfg={}
    ensure(len(group)==50,"expected 50 resets")
    for l in range(5):
        members=[r for r in group if r["layout"]==l]
        ensure(len(members)==10,("expected 10 resets",l))
        specs={token(r["layout_spec"]) for r in members}
        ensure(len(specs)==1,("geometry varies within layout",l))
        cfg[l]=members[0]["layout_spec"]
        for key in ("initial","start_qpos","trajectory_sha256"):
            ensure(len({token(r[key]) for r in members})==10,
                   ("duplicate "+key,members[0]["code"],l))
    ensure(len({token(s) for s in cfg.values()})==5,("repeated layout",group[0]["code"]))
    return cfg


def coverage(records):
    # Deliberately narrow metric. Each ID must have an independently verifiable
    # two-pad lift in the inventory sweep, not just appear in an XML model.
    direct={}
    second={}
    assignments=defaultdict(Counter)
    for r in records:
        code=r["code"]
        for item in r["assets"]:
            assignments[item][code]+=1
        if code not in ("A01","H02","A06","H01") or not r["passed"]:
            continue
        e=r["evidence"]
        g=e["grips"][0]
        name=g["item"]
        item=g["asset"]
        part=e["workpieces"][name]
        target=direct if code in ("A01","H02") else second
        ensure(r["assets"]==[item] and item==part["id"] and item not in target,item)
        ensure(g["pads"]==2 and g["lift"]>.078 and e["support"][name]["on_bench"],item)
        target[item]=dict(id=item,task=code,layout=r["layout"],seed=r["seed"],
                          scale=round(part["scale"],7),
                          dimensions_mm=" x ".join(f"{n*1000:.2f}" for n in part["span_m"]),
                          section_mm=round(part["jaw_width_m"]*1000,3),
                          mass_g=round(part["mass_kg"]*1000,2),
                          pads=g["pads"],lift_mm=round(g["lift"]*1000,2))
    out=[]
    for k in sorted(direct):
        other=second.get(k,{})
        out.append(dict(**direct[k],second_task=other.get("task"),second_layout=other.get("layout"),
                        second_seed=other.get("seed"),second_lift_mm=other.get("lift_mm"),
                        assignments=" ".join(f"{c}={n}" for c,n in sorted(assignments[k].items()))))
    return out


def audit(root,write=False,require_replay=False):
    keys=sorted(ids())
    ensure(set((root/"records").glob("*/*.json.gz"))=={pathof(root,*k) for k in keys},"record set mismatch")
    results=rows(root,keys)
    recs=[r for r,_ in results]
    data=[]
    tasks={}
    for code in CODES:
        group=[r for r in recs if r["code"]==code]
        cfg=inspect_group(group)
        tasks[code]=dict(**engine(code).TASKS[code],family=FAMILIES[code[0]],layouts=cfg,
                         passed=sum(r["passed"] for r in group),
                         assets=sorted({i for r in group for i in r["assets"]}))
    for r,neg in results:
        row={k:r[k] for k in ("code","layout","seed","passed","duration_s","frames","trajectory_sha256")}
        row.update(assets=" ".join(r["assets"]),checks=len(r["checks"]),
                   negative_rejected_by=" / ".join(neg),record_sha256=sha(r))
        data.append(row)
    direct=coverage(recs)
    replay={}
    if require_replay:
        for key in FAMILIES:
            for entry in json.loads((root/"replay"/(key+".json")).read_bytes()):
                idx=(entry["code"],entry["layout"],entry["seed"])
                ensure(idx not in replay and idx[0][0]==key,idx)
                replay[idx]=entry["trajectory_sha256"]
        ensure(replay=={(r["code"],r["layout"],r["seed"]):r["trajectory_sha256"]
                        for r in recs if r["seed"]%10==0},"replay hashes")
    attempts=[]
    for f in sorted((root/"attempts").glob("*/*.json.gz")):
        r=load(f)
        attempts.append(dict(file=f.relative_to(root).as_posix(),code=r["code"],layout=r["layout"],
                             seed=r["seed"],passed=r["passed"],
                             failed_checks=" / ".join(k for k,v in r["checks"].items() if not v)))
    summary=dict(cases=len(data),passed=sum(r["passed"] for r in recs),tasks=len(tasks),
                 task_layouts=len(tasks)*5,direct_inventory=len(direct),
                 two_task_inventory=sum(bool(d["second_task"]) for d in direct),
                 inventory_unscaled=sum(r["scale"]==1 for r in direct),
                 inventory_min_lift_mm=min(r["lift_mm"] for r in direct),
                 inventory_max_lift_mm=max(r["lift_mm"] for r in direct),
                 catalogue_tasks=sum(bool(t["assets"]) for t in tasks.values()),
                 catalogue_cases=sum(bool(r["assets"]) for r in recs),
                 catalogue_ids=len({i for r in recs for i in r["assets"]}),
                 single_arm_tasks=sum("+" not in t["arms"] for t in tasks.values()),
                 agv_tasks=sum(t["agv"] for t in tasks.values()),
                 regraded=len(results),negative_rejected=sum(bool(neg) for _,neg in results),
                 replay_matched=len(replay),prior_records=len(attempts),
                 prior_failed=sum(not r["passed"] for r in attempts),
                 sim_s=round(sum(r["duration_s"] for r in recs),3),
                 mujoco=sorted({r["mujoco"] for r in recs}),records_sha256=sha(data))
    print(json.dumps(summary,indent=2))
    if write:
        write_csv(root/"cases.csv",data)
        write_csv(root/"objects.csv",direct)
        if attempts:
            write_csv(root/"history.csv",attempts)
        for filename,value in (("tasks",tasks),("summary",summary)):
            (root/(filename+".json")).write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode())
        template=Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
        fields=("initial","assets","events","checks","duration_s","trajectory_sha256","layout","seed","passed")
        table={c:[{k:r[k] for k in fields} for r in recs if r["code"]==c] for c in CODES}
        payload=token(dict(tasks=tasks,objects=direct,records=table,summary=summary)).replace("<","\\u003c")
        (root/"index.html").write_bytes(template.replace("__DATA__",payload).encode())
    elif (root/"summary.json").exists():
        stored=json.loads((root/"summary.json").read_bytes())
        ensure(summary["records_sha256"]==stored["records_sha256"],"published record checksum")
    ensure(summary["passed"]==len(keys) and summary["two_task_inventory"]==len(VALID),"qualification incomplete")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEST)
    parser.add_argument("--write",action="store_true",help="write CSV, metadata and offline explorer")
    parser.add_argument("--require-replay",action="store_true",help="check the stratified verification ledger")
    args=parser.parse_args()
    audit(args.root,args.write,args.require_replay)
