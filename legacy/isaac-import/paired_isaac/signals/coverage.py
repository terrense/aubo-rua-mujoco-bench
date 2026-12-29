"""Read historical reset coverage and build small independent supplemental packs."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from factorybench import ROOT
from factorybench.compile import build, convert, mj
from factorybench.review import summarize
from .core import need
from benchmark.stage3.bench import layout
from benchmark.stage3.parts import assignment


def csv_rows(name):
    with (ROOT/"catalog/data"/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf8") as stream:
        json.dump(value,stream,indent=1,ensure_ascii=False,allow_nan=False)


def inventory():
    objects=csv_rows("objects.csv")
    ids={row["id"] for row in objects}
    need(len(ids)==len(objects),"duplicate object")
    catalog={f'{s["code"]}/L{s["layout"]}-{s["seed"]}':s["assets"].split()
             for s in csv_rows("cases.csv")}
    starts={}
    for batch in sorted((ROOT/"evidence/resets").glob("L[0-4]")):
        info=read(batch/"backend.json")
        need(info["contact"]=="passive" and info["task_grade"] is None,"raw or graded resets")
        for row in summarize(batch)["measurements"]:
            key=(row["case_id"],row["body"])
            need(key not in starts,"duplicate reset")
            starts[key]=(row["peak_mm"],row["peak_deg"])
    paired=read(ROOT/"evidence/paired.json")
    rows=paired["measurements"]
    need(paired["grade"] is None and len(starts)==len(rows) and
         starts=={(r["case_id"],r["body"]):(r["physx_mm"],r["physx_deg"]) for r in rows},
         "unpaired historical reset")
    cases={k for k,_ in starts}
    used={asset for key in cases for asset in catalog[key]}
    need(used<=ids,"unknown catalog id")
    missing=[]
    for row in objects:
        if row["id"] in used:
            continue
        code,i,s=row["task"],int(row["layout"]),int(row["seed"])
        key=f"{code}/L{i}-{s}"
        target=assignment(code,s,layout(code,s)["side"])
        names=[k for k,d in target.items() if d["id"]==row["id"]]
        need(len(names)==1 and row["id"] in catalog[key],"wrong task/object assignment")
        label=names[0]
        need(abs(float(row["mass_g"])-target[label]["mass_kg"]*1000)<.001,"witness mass")
        missing.append(dict(asset_id=row["id"],case_id=key,key=[code,i,s],body=label,
                            mass_kg=target[label]["mass_kg"]))
    return dict(task_grade=None,historical_cases=len(cases),historical_bodies=len(starts),
                observed=sorted(used),missing=missing,counts=dict(Counter(x["key"][0] for x in missing)))


def pack(root,smoke=False):
    data=inventory()
    root.mkdir(parents=True,exist_ok=False)
    write(root/"inventory.json",data)
    pins={a["case_id"]:a["sha256"] for a in read(ROOT/"evidence/starts.json")["starts"]}
    for code in (["A01"] if smoke else data["counts"]):
        dest=root if smoke else root/code
        (dest/"meshes").mkdir(parents=True)
        batch=[r for r in data["missing"] if r["key"][0]==code]
        if smoke:
            batch=batch[:1]
        need(len(batch)<=48 and len({r["case_id"] for r in batch})==len(batch),"invalid batch")
        entries=[]
        for r in batch:
            rec=convert((tuple(r["key"]),dest))
            need(pins[r["case_id"]]==rec["sha256"],"inconsistent source")
            scene=read(dest/(r["case_id"].replace("/","-")+".json"))
            b=next(b for b in scene["bodies"] if b["name"]==r["body"])
            need(abs(b["mass"]-r["mass_kg"])<1e-8 and b["joints"][0]["kind"]=="free",
                 "unexpected physical witness")
            entries.append(rec)
        write(dest/"manifest.json",dict(format="rua-factorybench/paired-0.2",compiler=mj.__version__,
                                        audit_only=False,starts=entries))
        print("ready",dest,len(entries),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    pack(args.pack,args.smoke)
