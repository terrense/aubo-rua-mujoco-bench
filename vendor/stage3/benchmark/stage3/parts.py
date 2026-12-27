"""Fit a real catalogue mesh into an individual task and derive its contact profile.

The exposed physical proxy is a union of longitudinal bounding slabs on one free
body. It preserves local width, height and offset, but fills cavities/rounds.
No handles, welds, common payload, or joint between gripper and part.
"""
from functools import lru_cache
from pathlib import Path
from xml.etree.ElementTree import SubElement
import json

import numpy as np

from ..duopilot.station import clip, vec, cell
from ..factory.assets import catalog, surface_mesh

SIZE = json.loads(Path(__file__).with_name("sizes.json").read_bytes())
ITEMS = {a["id"]:a for a in catalog()}
assert set(ITEMS) == set(SIZE)
NAMES = sorted(SIZE)


@lru_cache(None)
def shape(item):
    v, f = surface_mesh(item)
    span = np.array(SIZE[item])
    order = np.eye(3)[np.argsort(-span,kind="stable")]
    if np.linalg.det(order) < 0:
        order[1] *= -1
    # Uniform scale in the source frame after undoing catalogue normalization.
    raw = np.sort(span)[::-1]
    scale = min(1., np.min([.156, .076, .058] / raw))
    length, width, height = raw * scale
    v = (v-(v.max(0)+v.min(0))*.5) * (span * scale / np.ptp(v,axis=0)) @ order.T
    edges = np.unique(np.sort(f[:, [[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    def bounds(a,b):
        c = clip(v,edges,a,b)
        return c.min(0), c.max(0)

    # Search pad stations for opposing, near-parallel flanks near the projected
    # centre of mass. Avoid pinching the asymmetric head of a tool.
    coarse = [bounds(*p) for p in zip(np.linspace(-.5,.4,10)*length, np.linspace(-.4,.5,10)*length)]
    center = np.average([(a+b)/2 for a,b in coarse], weights=[np.prod(b-a) for a,b in coarse],axis=0)
    choices = []
    for x in np.linspace(-length*.24, length*.24, 13):
        if abs(x)+.017 > length/2:
            continue
        lo,hi = bounds(x-.016,x+.016)
        sections = [bounds(x+r-.002,x+r+.002) for r in [-.010,0,.010]]
        taper = sum(np.ptp([s[j][1] for s in sections]) for j in range(2))
        score = taper + abs(center[0]-x)*.72 + abs(center[1]-(lo[1]+hi[1])/2)*.6
        choices.append((score, x))
    x = min(choices)[1]
    cut = np.r_[np.linspace(-length/2,x-.016,5),np.linspace(x+.016,length/2,5)]
    blocks = []
    for a,b in zip(cut,cut[1:]):
        lo,hi = bounds(a,b)
        if (hi-lo).min()<1e-6:
            raise ValueError((item,a,b))
        blocks.append(((lo+hi)/2,(hi-lo)/2))
    c,r = blocks[4]
    grasp = np.array([c[0], c[1], max(-height/2+.0048,c[2]-.0085)])
    desc = dict(id=item,scale=scale,span_m=[length,width,height],grip_m=grasp,
                jaw_width_m=2*r[1],mass_kg=ITEMS[item]["mass_kg"])
    return v,f,blocks,desc


@lru_cache(None)
def pool(k):
    # Assign the complete inventory once across protected picking & scale
    # inspection. Alternate by sorted ID, so each seed has a distinct item.
    if k=="A01":
        return NAMES[::2]
    if k=="H02":
        return NAMES[1::2]
    if k=="H03":
        # Flat end faces suitable for the side label, no actuator on the tag.
        marked="007 023 038 042 043 062 081 112 113 117".split()
        return [n for n in NAMES if n[:3] in marked]
    if k=="A06":
        # Every fitted profile clears the cover: 196 x 188 x 70 mm cavity
        # vs at most 156 x 76 x 58 mm, including the bounded yaw envelope.
        # Re-test every non-gauge SKU in a second, different grasp task.
        measured=set(pool("H01"))
        return [n for n in NAMES if n not in measured]
    good=[]
    for item in NAMES:
        d=shape(item)[3]
        l,w,h=d["span_m"]
        if dict(A03=w<=.076001 and l<.146,
                H01=abs(d["jaw_width_m"]-.052)>.004 and d["jaw_width_m"]>.022,
                A05=l>.11 and w<.055 and l/w>=2.4)[k]:
            good.append(item)
    if k=="H01":
        # Avoid ID-order bias and distribute both gauge outputs over layouts.
        low=[n for n in good if shape(n)[3]["jaw_width_m"]<.052]
        high=[n for n in good if n not in low]
        rng=np.random.default_rng(3101)
        rng.shuffle(low)
        rng.shuffle(high)
        n=min(25,len(low))
        order=low[:n]+high[:50-n]
        if len(order)!=50:
            raise ValueError("gauge capacity")
        rng.shuffle(order)
        return order
    if k=="A03":
        np.random.default_rng(3301).shuffle(good)
    return good[:50]


def assignment(k,seed,bit):
    if k not in ("A01","A03","A05","A06","H01","H02","H03"):
        return {}
    name = {"A03":"top","H02":"load"+str(bit)}.get(k,"part")
    items=pool(k)
    code=items[(seed-1000)%len(items)]
    d=shape(code)[3].copy()
    if k=="H02":
        d["mass_kg"]=.078
    return {name:d}


def install(asset,body,name,desc,color):
    v,f,blocks,_ = shape(desc["id"])
    SubElement(asset,"mesh",name=name+"_mesh",vertex=vec(v),face=vec(f),inertia="convex")
    SubElement(body,"geom",name=name+"_shell",type="mesh",mesh=name+"_mesh",
               mass="0",contype="0",conaffinity="0",rgba=color)
    volumes = np.array([np.prod(r) for c,r in blocks])
    for i,((c,r),mass) in enumerate(zip(blocks,desc["mass_kg"]*volumes/volumes.sum())):
        cell.box(body,c,r,"0 0 0 0",mass=mass,contype=1,conaffinity=7,
                 name=name if i==4 else name+"_slice"+str(i))
