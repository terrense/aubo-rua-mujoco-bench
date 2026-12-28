"""Independently recheck saved geometry measurements and export grouped summaries."""
import argparse
from pathlib import Path
import uuid
from hashlib import sha256
import json
from collections import Counter

import numpy as np

from .geometry_probe import VARIANTS, summary, encode, checksum, digest, run


def verify(root):
    root=Path(root)
    if checksum(root)!=(root/"SHA256SUMS").read_bytes():
        raise ValueError("geometry checksum mismatch")
    plan=json.loads((root/"plan.json").read_bytes())
    stored=[json.loads(l) for l in (root/"episodes.jsonl").read_bytes().splitlines()]
    expected={item["asset_id"]+"-"+v for item in plan["items"] for v in plan["factors"]}
    if plan["factors"]!=VARIANTS or {r["episode_id"] for r in stored}!=expected or len(stored)!=len(expected):
        raise ValueError("invalid plan coverage")
    base={r["asset_id"]:r for r in stored if r["variant"]=="nominal"}
    for r in stored:
        path=root/"episodes"/r["episode_id"]
        spec=json.loads((path/"spec.json").read_bytes())
        src=base[r["asset_id"]]
        command_hash=sha256((path/"motion.json").read_bytes()).hexdigest()
        if r["baseline_plan_sha256"]!=src["baseline_plan_sha256"]:
            raise ValueError("different frozen plan")
        changed="offset" in VARIANTS[r["variant"]]
        if (command_hash!=src["baseline_plan_sha256"])!=changed:
            raise ValueError("unexpected Cartesian plan drift")
        if (r["ctrl_sha256"]!=src["ctrl_sha256"])!=changed:
            raise ValueError("unexpected actuator signal drift")
        if sha256(encode(spec)).hexdigest()!=r["physical_variant_id"]:
            raise ValueError("physical variant ID mismatch")
        evidence=json.loads((path/"evidence.json").read_bytes())
        checks=run.mark(r["task"],evidence)
        if checks!=r["checks"] or all(checks.values())!=r["passed"]:
            raise ValueError("regrade mismatch")
        with np.load(path/"samples.npz",allow_pickle=False) as a:
            i=spec["stages"]["lift_end"]-1
            n=len(a["qpos"])
            if not np.array_equal(a["tick"],np.arange(n)):
                raise ValueError("nonconsecutive ticks")
            if digest({"ctrl":a["ctrl"]})!=r["ctrl_sha256"]:
                raise ValueError("wrong command tape")
            if int(a["pads"][i].sum())!=r["number_of_pads"]:
                raise ValueError("pad contact mismatch")
            lift=a["xyz_m"][i,2]-a["xyz_m"][spec["stages"]["approach"]-1,2]
            if abs(lift-r["lift_m"])>1.e-9:
                raise ValueError("lift displacement mismatch")
            valid=a["pads"][:i+1].all(1)&(a["support_geom"][:i+1]<0)
            slip=a["relative_m"][:i+1][valid]
            if (len(slip)!=r["air_two_pad_ticks"] or
                (len(slip)>0 and abs(np.linalg.norm(slip-slip[0],axis=1).max()-r["slip_peak_m"])>1.e-10)):
                raise ValueError("contact interval or slip mismatch")
    if summary(stored)!=json.loads((root/"summary.json").read_bytes()):
        raise ValueError("summary drift")
    return stored


def review(root):
    rows=verify(root)
    report=summary(rows)
    report["reject_counts"]=dict(Counter(r["first_rejection"] for r in rows if not r["passed"]))
    report["source_digest"]=sha256((root/"SHA256SUMS").read_bytes()).hexdigest()
    report["isaac"]={"paired":0,"state":"pending","reason":"requires matching backend measurements"}
    report["strata"]={}
    for k in ("family","scaled","task"):
        report["strata"][k]={}
        for field in sorted({r[k] for r in rows}):
            report["strata"][k][str(field)] = summary([r for r in rows if r[k]==field])["variant"]
    target=root.parent/("geometry-review-"+uuid.uuid4().hex[:12])
    target.mkdir(exist_ok=False)
    (target/"summary.json").write_bytes(encode(report))
    (target/"SHA256SUMS").write_bytes(checksum(target))
    print(target)
    print("regraded",len(rows))
    print(report["reject_counts"])
    print(report["task"],report["scaled"],report["family"])
    for r in report["018"]:
        print(r["variant"],r["number_of_pads"],round(r["lift_m"]*1000,2),
              None if r["slip_peak_m"] is None else round(r["slip_peak_m"]*1000,2),
              round(r["weak_pad_N"],3),r["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    review(p.parse_args().root)
