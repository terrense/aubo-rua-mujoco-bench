"""Summarize local acquisition metadata without exposing machine paths."""
from pathlib import Path
import argparse,json
from .plans import read,write,digest,ROOT,PROTOCOL
from .exchange import hashfile,discover
from .launch import diagnostic_errors
def batch(path):
    t=read(path)
    log=path.with_name(path.name.replace(".telemetry.json",".log"))
    if t["process_code"] or t["terminal_errors"] or diagnostic_errors(log.read_text("utf8",errors="replace")):
        raise ValueError("bad acquisition "+log.name)
    run=log.parent
    folder=run/"batches"/log.stem if (run/"batches").exists() else run/log.stem
    samples=[s for s in t["samples"] if "used_MiB" in s]
    b=read(folder/"backend.json") if (folder/"backend.json").is_file() else {}
    record=dict(id=log.stem,exit_code=t["process_code"],sha256=hashfile(log),elapsed_s=round(t["wall_s"],3),
       memory_peak_MiB=t["peak_MiB"],samples=len(samples),init_busy_pct=samples[0]["util_pct"],
       max_busy_pct=max(s["util_pct"] for s in samples),driver=samples[0]["driver"],gpu=samples[0]["gpu"],
       aggregate_pairs=b.get("aggregate_pairs_capacity"),stations=len(b.get("tasks",[])) or None,
       pipeline=b.get("pipeline"),dynamics=b.get("dynamics"),broadphase=b.get("broadphase"))
    if (folder/"completed.json").exists():
        elapsed=read(folder/"completed.json").get("elapsed")
        if elapsed:
            steps=max(read(f)["steps"] for f in folder.glob("*/end.json"))
            record.update(max_ticks=steps,physics_loop_s=elapsed,world_hz=steps/elapsed)
    return record

def inspect_run(path):
    batches=[batch(p) for p in sorted(path.glob("*.telemetry.json"))]
    result=dict(run_id=path.name,batches=batches)
    if (path/"environment.json").exists():
        e=read(path/"environment.json")
        result.update(plan_sha256=e["plan_sha256"],code_sha256=digest(e["files"]),
                      planned=len(read(path/"plan.json")["episodes"]))
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boot",type=Path,required=True)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--quarantine",type=Path,required=True)
    a=p.parse_args()
    boot=a.boot
    commands=[json.loads(x) for x in (boot/"return.jsonl").read_bytes().splitlines()]
    codes={f.stem:int(f.read_text("utf8")) for f in boot.glob("*.exit")}
    result=dict(protocol=PROTOCOL,base=(boot/"head.txt").read_text("utf8").strip(),
     initial_branch=(boot/"branch.txt").read_text("utf8").strip(),
     initial_status=(boot/"status.txt").read_text("utf8").strip(),
     source_rev="15fba868c0e4b7fa2c0e06efd31204012a0e62e4",cpu=commands,boot_exit_codes=codes,
     runs=[inspect_run(x) for x in [boot,*a.runs]],contract=discover(),
     interrupted=read(a.quarantine/"quarantine.json"))
    write(a.out,result)
if __name__=="__main__":main()
