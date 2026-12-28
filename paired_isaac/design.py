"""Development blocks and private, inactive holdout candidates. No answer publication."""
from __future__ import annotations
from itertools import product
from pathlib import Path
import argparse, math, secrets,random
from .plans import validate, matrix, digest, write, read, ROOT, condition, SEEDS, PILOT
from .schedule import select,versions

def blocks():
    """Block by physical position, not policy outcome. Never merge stress tests into the originals."""
    # Phase 1: a fixed three-way prefix, controls, fixtures, microphone factorial.
    # Each row index is a station. Repeat at identical coordinates across new processes.
    combos=list(product(("round","source"),(.0025,0.)))
    d=[[] for _ in range(8)]
    for i in range(8):
        shape,lever=combos[i%4]
        for l,s in [(0,1000),(1,1010)]:
            d[i].append(condition("D01",l,s,shape=shape,lever_m=lever,gentle=i<4,purpose="mic"))
        if i<4:
            for l,s in [(0,1000),(1,1010)]:
                d[i].append(condition("B01",l,s,shape=shape,lever_m=lever,purpose="mic"))
        if i<3:
            fault=("normal","short","jam")[i]
            for policy in ("feedback","open_loop"):
                d[i].append(dict(condition("D01",purpose="recovery",fault=fault,policy=policy),replicate=1))
        if i<2:
            d[i]+=[condition("F02",purpose="fixture",soft_tip=i==0),condition("H04",purpose="fixture",compliant=i==0)]
    # Balance by the longest command chain. Keep fault schedules at fixed offsets.
    # No mixing of labels among the source-specific empty seats.
    pilots=[r for k in ("expert","public") for r in matrix(k) if r["seed"]!=1000]
    pairs=[r for r in matrix("weights") if not (r["seed"]==1000 and r["policy"]=="feedback")]
    for r in pilots:
        min(d,key=len).append(r)
    # Allocate the weight variants in adjacent blocks, same station index and position.
    remaining=[]
    for i in range(0,len(pairs),2):
        j=min(range(0,8,2),key=lambda j:len(d[j])+len(d[j+1]))
        d[j].append(pairs[i]);d[j+1].append(pairs[i+1])
    assert sum(map(len,d))==280
    return d

def expanded():
    """Extra occupied slots keep the original 35 stations fixed in all eight blocks."""
    groups=blocks()
    for j,pol in enumerate(("feedback","open_loop")):
        for i,fault in enumerate(("normal","short","jam")):
            r=groups[3*j+i]
            for index,(l,s) in enumerate(SEEDS[1:],1):
                r.append(condition("D01",l,s,policy=pol,fault=fault,purpose="recovery",
                                   trigger=round(.155+.004*(index%5),3)))
    for i,budget in enumerate((32,64)):
        r=groups[6+i]
        r.extend(dict(x,budget=budget) for x in matrix("recovery-small")[:6])
        for l,s in ((0,1000),(1,1010),(2,1020)):
            r.append(dict(condition("B01",l,s,shape=("round","source")[i],purpose="mic"),replicate=1))
    assert all(len(b)==44 for b in groups)
    return fixed_positions(groups)

def fixed_positions(groups):
    # Issue unique offsets in a single plane. Offset is part of the acquired manifest.
    def offset(i):
        return [float((i%5-2)*8),float((i//5-3)*6),0.]
    # Place the feedback recovery case nearest the world origin.
    order=[17,18,12,13,16,11,22,23]+[k for k in range(48) if k not in {17,18,12,13,16,11,22,23}]
    return [[dict(r,offset=offset(order[i])) for i,r in enumerate(rows)] for rows in groups]

def candidates(dev,seed=None,count=5):
    """All 2400 historical initial states are development. Generate new specifications only.
    No ready-to-run test scenes exist until the two producers validate these changes.
    """
    rnd=random.Random(secrets.randbits(128) if seed is None else seed)
    taken=set(dev)
    output=[]
    for j in range(count):
        family="private-prototype-"+str(j)
        center=[round(.065+.03*j,4),round(rnd.uniform(.034,.045),4)]
        spec=dict(layout="new-cell-"+str(j),fixture_translation_m=center,
            family=family,scale_pitch_m=round(.252+.008*j,4),
            stock_m=[.079,.033,round(.055+.003*j,5)],
            min_geometry_separation_m=.020,rig="i10H+i5H")
        group=digest(spec)
        for arm in ("normal","short","jam"):
            output.append(dict(group_id=group,spec=spec,schedule=arm,interlock="common",
                   trigger_m=round(rnd.uniform(.112,.206),4) if arm=="jam" else None,
                   case_id=digest([group,arm]),eligible=False))
    verify_holdout(taken,output)
    return output

def verify_holdout(dev,held):
    seen={};ids=set()
    for h in held:
        if h["group_id"] in dev or h["case_id"] in ids or digest(h["spec"])!=h["group_id"]:
            raise ValueError("leaked group or duplicated case")
        ids.add(h["case_id"])
        group=h["group_id"]
        spec=h["spec"]
        if not spec["layout"].startswith("new-cell-") or not spec["family"].startswith("private-prototype-"):
            raise ValueError("unseen layout and family required")
        for k,x in seen.items():
            if k!=group and math.dist(x["spec"]["fixture_translation_m"],spec["fixture_translation_m"])<.020:
                raise ValueError("near-duplicate private layout")
        seen.setdefault(group,{"spec":spec,"schedules":[]})["schedules"].append(h["schedule"])
    if not seen or any(sorted(s["schedules"])!=["jam","normal","short"] for s in seen.values()):
        raise ValueError("split counterfactual siblings")
    return True

def main(argv):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--holdout",action="store_true")
    a=p.parse_args(argv)
    if a.holdout and not a.out.resolve().is_relative_to((ROOT/"runs").resolve()):
        p.error("private candidates belong under runs/")
    a.out.mkdir(parents=True,exist_ok=False)
    hashes={}
    for k in ("expert","public","weights","recovery","timing","mic","fixture"):
        rows=matrix(k)
        expanded=validate(rows)
        hashes[k]=dict(planned=len(expanded),configuration_sha256=digest(expanded))
        write(a.out/(k+".json"),dict(conditions=rows))
    groups=fixed_positions(blocks())
    for i,rows in enumerate(groups):
        write(a.out/("block%02d.json"%i),dict(conditions=rows))
    validate(sum(groups,[]))
    if a.holdout:
        dev={digest(["rfb-paired-v1",s["case_id"]]) for s in read(ROOT/"evidence/starts.json")["starts"]}
        write(a.out/"private-candidates.json",candidates(dev))
    write(a.out/"index.json",dict(dev_only=True,frozen=False,plans=hashes,
          block_sizes=list(map(len,groups)),live_sources=digest(versions()),model_runs=0,
          unrun_interfaces=["stepwise_model","preauthorized_model","local_fast_control"],
          exclusions=["old archives are development","no held-out scores"]))
    return 0
