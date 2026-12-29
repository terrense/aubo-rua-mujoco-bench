"""Explicit acquisition, with append-only claims and independent seals."""
from __future__ import annotations
from pathlib import Path
import argparse,sys,json,hashlib,uuid,shutil,os,time,subprocess
from .plans import read,write,digest,canonical,plan_run,matrix,BASE,ROOT
from .launch import run, sample, no_kit
from .exchange import discover,hashfile
from .host import executable_path,platform_info

LIVE=("plans","gpu","transport","roll_gate","instrument","cadence","channel","worker","public","device","skills","host","launch","schedule")
def versions():
    files=[ROOT/"paired_isaac"/(n+".py") for n in LIVE]
    files+=list((ROOT/"factorybench").glob("*.py"))
    return {p.relative_to(ROOT).as_posix():hashfile(p) for p in sorted(files)}

def snapshot(root):
    from importlib.metadata import version
    root=Path(root)
    config=dict(files=versions(),base=BASE,plan_sha256=hashfile(root/"plan.json"),
                python=sys.version.split()[0],step_s=.002,host=platform_info(),
                dependencies={k:version(k) for k in ("numpy","mujoco")},
                clock_version="wall-v2",clock_limits=dict(max_observation_age_ticks=50,max_tracking_error_ms=4.,
                max_gpu_busy_pct=25),hardware=sample(),
                experiment="local_rule",policy_inputs="quantised state, FK rays and PhysX contacts",
                environment="Sim 5.1.0.0 / Lab 2.3 / headless / GPU PhysX")
    if not (root/"environment.json").exists():
        write(root/"environment.json",config)
        for path in config["files"]:
            if path.startswith("paired_isaac/"):
                out=root/"code"/path
                out.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/path,out)
    else:
        saved=read(root/"environment.json")
        if (any(saved.get(k)!=config[k] for k in ("files","plan_sha256","base","python","clock_limits","clock_version","host","dependencies"))
                or any(saved["hardware"].get(k)!=config["hardware"][k] for k in ("gpu_uuid_sha256","driver"))):
            raise ValueError("implementation or configuration changed: use a new run")
    return config

def split(rows,size):
    if not 1<=size<=48:raise ValueError("require 1..48 stations")
    chunk=[]
    for r in rows:
        offset=r["offset"]
        overlap=offset is not None and any(x["offset"] is not None and
                    abs(offset[0]-x["offset"][0])<8 and abs(offset[1]-x["offset"][1])<6 for x in chunk)
        mixed=bool(chunk and (offset is None)!=(chunk[0]["offset"] is None))
        if len(chunk)==size or r["rho"] or overlap or mixed:
            if chunk:yield chunk
            chunk=[]
        if r["rho"]:yield [r]
        else:chunk.append(r)
    if chunk:yield chunk

def seal(root,label):
    batch=root/"batches"/label
    dest=root/"seals"/(label+".json")
    if not (batch/"completed.json").is_file():raise ValueError("incomplete batch")
    from .launch import diagnostic_errors
    if diagnostic_errors((root/(label+".log")).read_text("utf8",errors="replace")):
        raise ValueError("cannot seal a batch with physics diagnostics")
    ids=read(batch/"backend.json")["episode_ids"]
    files=sorted([p for p in batch.rglob("*") if p.is_file()]+[root/(label+s) for s in (".telemetry.json",".log")])
    record=dict(ids=ids,hashes={p.relative_to(root).as_posix():hashfile(p) for p in files})
    if dest.exists():
        if read(dest)!=record:raise ValueError("acquisition integrity failure "+label)
    else:write(dest,record)
    return record

def outstanding(root,rows):
    pending={x["episode_id"]:x for x in rows}
    for p in sorted((root/"claims").glob("*.json")):
        for k in read(p)["ids"]:
            if k not in pending:raise ValueError("duplicated or unknown acquisition")
            del pending[k]
        if (root/"seals"/p.name).exists():
            if seal(root,p.stem)["ids"]!=read(p)["ids"]:raise ValueError("claim mismatch")
        else:print("Preserving interrupted batch as infra_invalid:",p.stem)
    return list(pending.values())

def acquire(root,gpu,rows,size):
    root=root.resolve()
    snapshot(root)
    for batch in split(outstanding(root,rows),size):
        ids=[x["episode_id"] for x in batch]
        label="b"+uuid.uuid4().hex[:9]
        argv=["-m","paired_isaac.gpu","--pack",str(root/"pack"),"--out",str(root/"batches"/label),
              "--plan",str(root/"plan.json"),"--cpu-python",sys.executable,"--ids",*ids]
        strict=bool(batch[0]["rho"])
        def begin():
            write(root/"claims"/(label+".json"),dict(ids=ids,began_s=time.time()))
        print(label,ids,flush=True)
        run(gpu,root/(label+".log"),argv,strict=strict,before_start=begin)
        seal(root,label)

def select(name,file):
    if file is not None:
        items=read(file)
        return items["conditions"] if isinstance(items,dict) else items
    if name=="poll":
        from .cadence import sample
        return sum(sample(((4,1048),(2,1025),(3,1037))),[])
    if name=="blocked-plus":
        from .design import expanded
        return sum(expanded(),[])
    if name=="blocked":
        from .design import blocks,fixed_positions
        return sum(fixed_positions(blocks()),[])
    if name=="clock-small":return matrix("recovery-small")[6:]
    if name=="pause-small":return matrix("recovery-small")[:6]
    if name=="extension":
        return [x for k in ("expert","public","weights-feedback") for x in matrix(k) if x["seed"]!=1000]
    if name=="proof":
        return matrix("recovery-small")[:6]+matrix("weights-feedback-small")+matrix("expert-small")+matrix("public-small")
    return matrix(name)
def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite")
    group.add_argument("--manifest",type=Path)
    parser.add_argument("--gpu",type=Path)
    parser.add_argument("--batch-size",type=int,default=24)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    a=parser.parse_args(argv)
    rows=plan_run(a.out,select(a.suite,a.manifest),resume=a.resume)
    print(a.out.name,len(rows),digest(rows),flush=True)
    if not a.prepare_only:
        if not a.gpu:parser.error("--gpu required")
        acquire(a.out,executable_path(a.gpu),rows,{"blocked":35,"blocked-plus":44,"poll":46}.get(a.suite,a.batch_size))
    return 0
