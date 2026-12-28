"""Private, unscored generator for future held-out mass/friction calibration.

A generated seed is *not* a Stage 3 reset seed. A future qualified adapter must
install these explicit poses and inertias before simulation. Never publish the
resulting manifests to the policy process, or pass them to the dev runner.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import math
import random
from pathlib import Path

from .exchange import ROOT, RUNS, identity, uid, read_record, write, lines, sha


TRANSLATION_M=.005
YAW_RAD=math.radians(3)
VERSION="rfb-private-plan-v1"


def pose_key(case):
    return case["task"],tuple(case["relative_x_y_yaw_m_rad"])


def near(first, second):
    """Compare normalized source-frame poses even across layouts/assets."""
    task,p=first
    other,q=second
    return (task==other and math.dist(p[:2],q[:2])<=TRANSLATION_M and
            abs(math.remainder(p[2]-q[2],2*math.pi))<=YAW_RAD)


def seen():
    """Frozen Stage 3 initial target poses, normalized relative to their source."""
    keys=[]
    for task in ("C04","H02"):
        for layout in range(5):
            for local in range(10):
                r=read_record(task,layout,1000+layout*10+local)["initial"]
                if task=="C04":
                    x,y,deg=r["seeded_offset_xy_yaw_deg"]
                    pose=(x,y,math.radians(deg))
                else:
                    pose=(r["x"]+.45,r["y"],r["yaw_rad"])
                keys.append((task,pose))
    return keys


def validate(rows,prior):
    """Reject missing siblings, private leakage to another split and pose reuse."""
    families=defaultdict(list)
    used=set()
    for r in rows:
        if r["case_id"] in used:
            raise ValueError("duplicate case_id")
        used.add(r["case_id"])
        families[r["group_id"]].append(r)
    known=list(prior)
    for group,branches in families.items():
        if len(branches)!=2 or {b["variant"] for b in branches}!={"low","high"}:
            raise ValueError("missing or duplicate branch")
        if len({r["split"] for r in branches})!=1:
            raise ValueError("group crosses splits")
        if len({identity({k:v for k,v in r.items() if k not in
                          {"mass_kg","variant","case_id","spec_hash"}})
                for r in branches})!=1:
            raise ValueError("non-weight difference between siblings")
        key=pose_key(branches[0])
        if any(near(key,p) for p in known):
            raise ValueError("near or exact duplicate")
        known.append(key)
        a,b=sorted(branches,key=lambda x:x["variant"]!="low")
        for r in branches:
            if r["spec_hash"]!=identity({k:v for k,v in r.items() if k!="spec_hash"}):
                raise ValueError("spec hash mismatch")
        if a["task"]=="C04":
            if not a["mass_kg"][0]<.06<b["mass_kg"][0]:
                raise ValueError("mass does not cross threshold")
        elif a["mass_kg"]!=b["mass_kg"][::-1] or a["mass_kg"][0]>=a["mass_kg"][1]:
            raise ValueError("H02 is not a mass swap")
    return len(families)


def build(master,per_task=10):
    """Randomness ends here. Both engines would consume the sampled SI values."""
    rng=random.Random(master)
    prior=seen()
    known=list(prior)
    rows=[]
    for task in ("C04","H02"):
        for j in range(per_task):
            layout=j%5
            source=read_record(task,layout,1000+layout*10+rng.randrange(10))
            seed=rng.getrandbits(48)
            # Reuse high-level work orders. Physical variants and initial poses
            # are new; no claim of unseen asset categories.
            for attempt in range(2000):
                bound=(.022,.022,math.radians(16)) if task=="C04" else (.020,.034,.17)
                pose=[round(rng.uniform(-v,v),8) for v in bound]
                candidate=(task,tuple(pose))
                if not any(near(candidate,old) for old in known):
                    break
            else:
                raise ValueError("cannot separate candidate poses")
            known.append(candidate)
            base=dict(version=VERSION,task=task,layout=layout,seed=seed,
                      asset_ids=source["assets"],layout_spec=source["layout_spec"],
                      frame="gate_offset" if task=="C04" else "scale_pair_offset",
                      relative_x_y_yaw_m_rad=pose,
                      contact_friction_multiplier=round(rng.uniform(.88,1.12),5),
                      uniform_density_inertia=True,mirror_same_asset=task=="H02")
            group_id=identity(base)[:24]
            # A whole physical group and both labels remain in one partition.
            split="calibration" if j%5==0 else "candidate_test"
            low=round(rng.uniform(.043,.052),6) if task=="C04" else round(rng.uniform(.071,.084),6)
            high=round(rng.uniform(.067,.079),6) if task=="C04" else round(rng.uniform(.139,.157),6)
            for v in ("low","high"):
                mass=[low,high] if v=="low" else [high,low]
                if task=="C04":
                    mass=mass[:1]
                data=dict(**base,split=split,group_id=group_id,variant=v,mass_kg=mass,
                          case_id=identity([group_id,v])[:28])
                rows.append(dict(**data,spec_hash=identity(data)))
    if validate(rows,prior)!=per_task*2:
        raise ValueError("plan count mismatch")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master",type=int,default=312007)
    p.add_argument("--per-task",type=int,default=10)
    args=p.parse_args()
    if args.per_task<5:
        p.error("at least five groups per task")
    rows=build(args.master,args.per_task)
    output=RUNS/uid("private-draft")
    output.mkdir(parents=True,exist_ok=False)
    for split in ("calibration","candidate_test"):
        lines(output/(split+".jsonl"),[r for r in rows if r["split"]==split])
    write(output/"plan.json",dict(version=VERSION,master=args.master,per_task=args.per_task,
          heldout="unfrozen_private_draft",not_for_decision_input=True,executed=0,
          generated_cases=len(rows),physical_groups=len(rows)//2,
          calibration_cases=sum(r["split"]=="calibration" for r in rows),
          prior_cases=len(seen()),near_m=TRANSLATION_M,near_rad=YAW_RAD,
          script_sha256=sha(Path(__file__).read_bytes()),manifest_hash=identity(rows)))
    print("private draft",output.name,len(rows),"unscored")


if __name__=="__main__":
    main()