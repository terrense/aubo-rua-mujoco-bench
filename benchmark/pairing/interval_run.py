"""Read-only 500 Hz collectors for the Stage 3 interval audit.

No module-global replacement. Each observer receives the original controller
and a private callback bound only to this execution. No mj_forward, contact or
pose changes. B01 already publishes the complete 500 Hz RLE, losslessly expanded.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import gzip
import json
import platform
import statistics
import subprocess
import sys
import time
import uuid

import mujoco
import numpy as np

from benchmark import ROOT
from benchmark.scenes import _bind
from benchmark.stage2.coop import expand
from benchmark.stage3 import run as legacy
from .shared.intervals import evaluate


def capture(code, layout, seed):
    """Return untouched legacy episode and complete input to evaluate()."""
    old = legacy.engine(code)
    rows = []
    data = {"rows": rows}
    if code in ("A04", "H06"):
        class RecordingBench(old.Bench):
            def tick(self, u):
                super().tick(u)
                touch = [False, False]
                pairs = []
                prefix = "switch" if code=="A04" else "shoe"
                for a,b in self.d.contact.geom:
                    if b in self.pads:
                        a,b = b,a
                    if a in self.pads:
                        name = self.index[b]
                        if name in (prefix+"0", prefix+"1"):
                            touch[int(name[-1])] = True
                            pairs.append([self.index[a],name])
                # Contact applied on [tick,tick+1), displacement at tick+1.
                rows.append(dict(tick=round(self.d.time/.002)-1, travel_m=self.d.qpos[16:].tolist(),
                                 contacts=touch, pad_pairs=pairs))
        runner = _bind(old.run, Bench=RecordingBench)
    elif code == "D03":
        def observed_scan(s):
            payload = s.m.body("payload").id
            def ray(*args):
                distance = mujoco.mj_ray(*args)
                geom = int(args[-1][0])
                body = int(s.m.geom_bodyid[geom]) if geom >= 0 else None
                rows.append(dict(tick=len(rows), episode_tick=round(s.d.time/.002)-1,
                                 beam_hit=body==payload, ray_geom=geom, ray_body=body,
                                 payload_body=payload, ray_distance_m=float(distance),
                                 drive_enabled=bool(s.running), direction=int(s.direction),
                                 supported=bool(s.surf==2), surface=int(s.surf),
                                 speed_m_s=float(s.d.qvel[19]), x_m=s.mm(),
                                 raw_center_m=float(s.rack.TRAY+s.d.qpos[19])))
                return distance
            return _bind(old.old.scan, mj=SimpleNamespace(mj_ray=ray))(s)
        conveyor = _bind(old.old.conveyor,scan=observed_scan)
        runner = _bind(old.run,old=SimpleNamespace(conveyor=conveyor))
    elif code == "B01":
        runner = old.run
    else:
        raise ValueError(code)
    run_one = _bind(legacy.episode, engine=lambda task: SimpleNamespace(run=runner))
    result, arrays = run_one(code,layout,seed)
    e = result["evidence"]
    if code=="H06":
        data["target_m"] = e["target"]
        # Frozen program samples the scalar immediately *before* unloading.
        # Trace the phase edge explicitly; do not infer hold from scalar seconds.
        data["legacy_end_tick"] = round(result["events"][3][0]/.002)
    if code=="A04":
        # In the frozen program residual settling follows the scalar snapshot.
        data["legacy_end_tick"] = len(rows)-250
    if code=="B01":
        rows.extend(dict(tick=i,signal=v) for i,v in enumerate(expand(e["samples"]).tolist()))
    if code=="D03":
        data["pause_ticks"] = round((e["keys"][2][0]-e["keys"][1][0])/.002)
        if len(rows)!=255 or any(r["episode_tick"]!=rows[0]["episode_tick"]+i for i,r in enumerate(rows)):
            raise ValueError("scan cadence")
    elif len(rows)!=round(float(arrays["time"][-1])/.002):
        raise ValueError("missing physical ticks")
    return result, data


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sample_id(key):
    k,l,s = key
    return f"{k}-L{l}-{s}"


def archive(key):
    return legacy.load(legacy.pathof(legacy.DEST,*key))


def audit_one(key, result, data):
    code,layout,seed = key
    ref = archive(key)
    old = legacy.mark(code,ref["evidence"])
    current = legacy.mark(code,result["evidence"])
    v2 = evaluate(code,data)
    if v2["v1"] is None:
        raise ValueError((key,"insufficient_evidence"))
    if code=="D03":
        criterion="扫码区停车且光束命中半秒"
        raw_ok = current[criterion] == v2["v1"]["passed"] and (
            v2["v1"]["reads"] == result["evidence"]["scan"]["reads"])
        strict = all(v for k,v in current.items() if k!=criterion) and v2["passed"]
    else:
        raw_ok = all(current.values()) == v2["v1"]["passed"]
        strict = v2["passed"]
    if code in ("A04","H06"):
        duration = result["evidence"]["overlap_s" if code=="A04" else "hold_s"]
        # The frozen controller takes its scalar snapshot before terminal
        # release/settling. Rebuild this exact legacy gate separately, leaving
        # both full-stream checks in the portable judge on identical input.
        measured = [r["travel_m"] for r in data["rows"][:data["legacy_end_tick"]]]
        b = np.asarray(measured)
        enabled = b>.010 if code=="A04" else np.abs(b-data["target_m"])<.005
        ticks = int(enabled.all(1).sum())
        touched = all(any(r["contacts"][j] for r in data["rows"]) for j in range(2))
        reset = max(map(abs,data["rows"][-1]["travel_m"])) < .002
        reconstructed = dict(contacts=touched,reset=reset,hold=ticks>=(175 if code=="A04" else 170))
        raw_ok = round(duration/.002) == ticks
        if code=="A04":
            skew = int(abs(np.argmax(enabled[:,0])-np.argmax(enabled[:,1])))
            raw_ok &= round(result["evidence"]["skew_s"]/.002)==skew
            reconstructed["skew"] = skew<=20
        raw_ok &= all(reconstructed.values())==all(current.values())
        v2["legacy_snapshot"] = dict(end=data["legacy_end_tick"], summed_ticks=ticks,
                                      checks=reconstructed, passed=all(reconstructed.values()))
    if code=="B01":
        raw_ok &= {k:round(t/.002) for k,t in result["evidence"]["events"].items()}==v2["events"]
    return dict(episode_id=sample_id(key), task=code, layout=layout, seed=seed,
                archive_regrade=all(old.values()), archive_checks_match=old==ref["checks"],
                trajectory_matches=result["trajectory_sha256"]==ref["trajectory_sha256"],
                record_matches=result==ref, v1_raw_matches=bool(raw_ok),
                v1=all(current.values()), v2=strict, reason=v2["reason"],
                summed_ticks_full=v2["v1"].get("summed_ticks"),
                summed_ticks_snapshot=v2.get("legacy_snapshot",{}).get("summed_ticks"),
                sample_count=len(data["rows"]), longest_valid_run=v2["longest_valid_run"],
                margin_ticks=v2["margin_ticks"], trajectory_sha256=result["trajectory_sha256"]),v2


def run_one(args):
    root,key=args
    location = root/"episodes"/sample_id(key)
    location.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter()
    result,data = capture(*key)
    (location/"samples.json.gz").write_bytes(gzip.compress(encode(data),mtime=0))
    (location/"v1.json.gz").write_bytes(gzip.compress(encode(result),mtime=0))
    rec,score = audit_one(key,result,data)
    (location/"score.json").write_bytes(encode(score))
    (location/"events.jsonl").write_bytes(b"".join(encode(dict(
        episode_id=sample_id(key),tick=tick,phase="interval_boundary",kind=name,source="intervals",
        actor="referee",value=tick,unit="tick",raw_ref="samples.json.gz"))
        for name,tick in score["events"].items()))
    rec["elapsed_s"]=round(time.perf_counter()-t,4)
    return rec


def summary(records):
    stats={}
    for k in sorted(set(r["task"] for r in records)):
        group = [r for r in records if r["task"]==k]
        lengths = [r["longest_valid_run"] for r in group]
        stats[k] = dict(count=len(group), archive_regrade=sum(r["archive_regrade"] for r in group),
                        same_trajectory=sum(r["trajectory_matches"] for r in group),
                        same_record=sum(r["record_matches"] for r in group),
                        v1_v2={str(i)+str(j):sum(r["v1"]==i and r["v2"]==j for r in group)
                               for i in (0,1) for j in (0,1)},
                        min_margin_ticks=min(r["margin_ticks"] for r in group),
                        longest_ticks=dict(min=min(lengths),median=statistics.median(lengths),max=max(lengths)),
                        disagreements=[r["episode_id"] for r in group if r["v1"]!=r["v2"]],
                        inconsistent=[r["episode_id"] for r in group if not
                                      (r["v1_raw_matches"] and r["archive_checks_match"] and r["record_matches"])])
    return stats


def checksum(root):
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
                   for p in sorted(root.rglob("*"),key=lambda p:p.as_posix())
                   if p.is_file() and p.name not in ("SHA256SUMS","READY")).encode()


def regrade(root):
    if checksum(root)!=(root/"SHA256SUMS").read_bytes():
        raise ValueError("manifest differs")
    archived = [json.loads(l) for l in (root/"episodes.jsonl").read_bytes().splitlines()]
    keys = [tuple(k) for k in json.loads((root/"plan.json").read_bytes())]
    if [r["episode_id"] for r in archived]!=[sample_id(k) for k in keys] or len(set(keys))!=len(keys):
        raise ValueError("plan mismatch")
    for key,expected in zip(keys,archived):
        base=root/"episodes"/sample_id(key)
        rec,score=audit_one(key,legacy.load(base/"v1.json.gz"),legacy.load(base/"samples.json.gz"))
        if (dict(rec,elapsed_s=expected["elapsed_s"])!=expected or
                json.loads((base/"score.json").read_bytes())!=score):
            raise ValueError(("changed verdict",key))
    if summary(archived)!=json.loads((root/"summary.json").read_bytes()):
        raise ValueError("changed summary")
    print("regraded",len(archived),"physical streams")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--regrade",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.regrade:
        return regrade(args.regrade)
    run_id = "intervals-"+uuid.uuid4().hex[:12]
    root=ROOT/"runs"/run_id
    root.mkdir(parents=True,exist_ok=False)
    print(str(root),flush=True)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    sources = [Path(__file__),Path(__file__).parent/"shared"/"intervals.py"]
    meta=dict(run_id=run_id,namespace="stage3.interval_probe",head=head,started_utc=stamp(),
              host=platform.platform(),cpu=platform.processor(),python=platform.python_version(),
              numpy=np.__version__,mujoco=mujoco.__version__,tick_ms=2,
              source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sources},
              argv=["python","-B","-m","benchmark.pairing.interval_run",*sys.argv[1:]])
    first=[("A04",0,1000),("H06",0,1000)]
    plan=first if args.pilot else first+[key for key in legacy.ids(["A04","H06"]) if key not in first]+[
        ("B01",0,1000),("D03",0,1000)]
    (root/"run.json").write_bytes(encode(meta))
    (root/"plan.json").write_bytes(encode(plan))
    records=[]
    with (root/"episodes.jsonl").open("xb") as dest:
        def accept(rec):
            dest.write(encode(rec))
            dest.flush()
            records.append(rec)
            print(len(records),rec["episode_id"],rec["v1"],rec["v2"],rec["margin_ticks"],flush=True)
        for key in first:
            accept(run_one((root,key)))
        if not args.pilot:
            with ProcessPoolExecutor(args.jobs) as pool:
                for record in pool.map(run_one,[(root,key) for key in plan[len(first):]]):
                    accept(record)
    meta["finished_utc"]=stamp()
    (root/"run.json").write_bytes(encode(meta))
    stats=summary(records)
    (root/"summary.json").write_bytes(encode(stats))
    (root/"SHA256SUMS").write_bytes(checksum(root))
    print(stats)
    if any(s["inconsistent"] for s in stats.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()
