"""Create a new immutable evidence view. No network, no engine roll-out."""
import argparse,json,os,shutil,sys,html
from collections import defaultdict
from pathlib import Path
from . import ROOT
from .plans import read,write,canonical,digest
from .schedule import versions,seal,outstanding
from .exchange import export,hashfile
from .grading import inspect,metadata
from .statistics import summarize
from .recovery import prefix

def copy(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():raise FileExistsError(dst)
    shutil.copyfile(src,dst)

def await_seal(root,eid,locations,timeout):
    import time
    start=time.monotonic()
    while not locations.get(eid,(None,False))[1]:
        for f in (root/"seals").glob("*.json"):
            # Allow a concurrent producer to finish the small checksum file.
            if time.time()-f.stat().st_mtime<1.:continue
            ids=read(f)["ids"]
            if eid not in ids:continue
            if read(root/"claims"/f.name)["ids"]!=ids:raise ValueError("claim mismatch")
            seal(root,f.stem)
            for k in ids:locations[k]=(root/"batches"/f.stem/k,True)
            return
        if time.monotonic()-start>=timeout:raise TimeoutError("pending seal "+eid)
        time.sleep(10)

def gather(root,out,replay,follow=0):
    plan=read(root/"plan.json")["episodes"]
    env=read(root/"environment.json")
    if hashfile(root/"plan.json")!=env["plan_sha256"]:raise ValueError("plan was modified")
    if replay and env["files"]!=versions():
        print("Replay uses current trusted sources. Checking byte-for-byte controls against the recorded controller.")
    pending=outstanding(root,plan)
    locations={}
    for f in sorted((root/"claims").glob("*.json")):
        done=(root/"seals"/f.name).is_file()
        if done:seal(root,f.stem)
        for eid in read(f)["ids"]:
            locations[eid]=(root/"batches"/f.stem/eid,done)
    rows=[]
    packs=defaultdict(list)
    for r in plan:
        eid=r["episode_id"]
        if follow:await_seal(root,eid,locations,follow)
        folder,done=locations.get(eid,(None,False))
        destination=out/"evidence"/eid
        destination.mkdir(exist_ok=False,parents=True)
        if done:
            if read(folder/"spec.json")!=r:raise ValueError("evidence label mismatch")
            telemetry=read(root/(folder.parent.name+".telemetry.json"))
            if telemetry["terminal_errors"] or telemetry["process_code"]:raise ValueError("GPU diagnostics")
            for item in folder.iterdir():
                if item.is_file() and item.name!="expert.log":copy(item,destination/item.name)
            copy(folder.parent/"backend.json",destination/"backend.json")
            row,independent,result=inspect(folder,r,env,replay)
            row.update(batch=folder.parent.name,peak_MiB=telemetry["peak_MiB"],
                       acquisition_sha256=hashfile(root/"seals"/(folder.parent.name+".json")))
            write(destination/"independent.json",independent)
            write(destination/"judgment.json",result)
            if r["purpose"]=="recovery":
                packs[(r["group_id"],r["replicate"],r["rho"],r["policy"],r["budget"],r["delay_ms"])].append(folder)
            # Measurement metadata is retained even for rejected episodes.
            source=root/"pack"/(r["source_case_id"].replace("/","-")+".json")
            copy(source,destination/"source.json")
        else:
            row=metadata(r,env)
            if folder is not None:
                row.update(status="infra_invalid",reasons=["interrupted or unsealed acquisition"])
            write(destination/"spec.json",r)
        if done:
            from .events import convert
            with (destination/"standard-events.jsonl").open("xb") as stream:
                for event in convert(folder,r,row):stream.write(canonical(event)+b"\n")
            write(destination/"compliance.json",dict(status=row["status"],checks=row["checks"],
               passed=row["passed"],reasons=row["reasons"],origin="independent evidence + policy declaration"))
        write(destination/"episode.json",row)
        print(eid,row["status"],row["passed"],row["reasons"][:3],flush=True)
        rows.append(row)
    if follow and outstanding(root,plan):raise ValueError("plan not exhausted")
    reports=[prefix(v) for v in packs.values() if len(v)==3]
    write(out/"prefix.json",reports)
    return rows,env

def summary_page(rows,summary,path):
    labels=("episode_id","policy","variant","fault","legacy_passed","control_replay","signal_status","integration","passed","status","reasons")
    def cell(s):return "<td>"+html.escape(str(s))+"</td>"
    table="".join("<tr>"+"".join(cell(r.get(k,"—")) for k in labels)+"</tr>" for r in rows)
    page='''<!doctype html><meta charset=utf-8><title>PhysX 逐例复核</title>
    <style>body{font:15px system-ui;background:#faf9f5;margin:3em;color:#163a38}table{border-collapse:collapse}
    td{padding:.6em;border-bottom:1px solid #bdccc9}thead{position:sticky;top:0;background:#15443e;color:white}</style>
    <h1>PhysX 开发集逐例复核</h1><p>旧判据、控制回放、独立物理信号和最终工单合规分列。未配对，不能推断跨引擎优劣。</p>'''
    path.write_bytes((page+"<p>"+html.escape(str(summary["counts"]))+"</p><table><thead><tr>"+
                      "".join(map(cell,labels))+"</tr></thead><tbody>"+table+"</tbody></table>").encode())

def main(argv):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--follow",type=int,default=0,help="wait up to N seconds for each pending batch seal")
    a=p.parse_args(argv)
    a.out.mkdir(exist_ok=False,parents=True)
    rows,env=gather(a.run,a.out,a.replay,a.follow)
    summary=summarize(rows)
    write(a.out/"summary.json",summary)
    summary_page(rows,summary,a.out/"index.html")
    origin=dict(source=a.run.name,source_plan_sha256=hashfile(a.run/"plan.json"),
                version=digest(env["files"]),config=env,
                judge_sha256=digest({p.relative_to(ROOT).as_posix():hashfile(p) for p in (ROOT/"paired_isaac").rglob("*.py")}),
                control_replay=a.replay,replay_source_sha256=digest(versions()) if a.replay else None,
                identical_controller_sources=(versions()==env["files"]) if a.replay else None,counts=summary["counts"],contract_status="provisional")
    write(a.out/"metadata.json",origin)
    with (a.out/"episodes.jsonl").open("xb") as f:
        for row in rows:f.write(canonical(row)+b"\n")
    write(a.out/"complete.json",dict(summary=hashfile(a.out/"summary.json"),rows=hashfile(a.out/"episodes.jsonl")))
    return 0
