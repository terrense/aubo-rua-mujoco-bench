"""Five physical freight-dock layouts and five conveyor layouts.

Uses the same 500 Hz free-body physics, contacts and evaluator as stage 2.
Only reset, fixed equipment placement and resulting controller coordinates vary.
"""
from functools import lru_cache
from types import MethodType, SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

from .. import mobile
from ..scenes import _bind
from ..shopfloor.geometry import make_model
from ..stage2 import logistics as old
from ..stage2.logistics_geo import L, SECOND, selector, xml
from ..stage2.logistics_cell import Cell, Workshop, PARK
from ..workshop.geometry import KEYS


TASKS = old.TASKS
update = old.update

# Absolute world positions in metres. All ten resets share the same fixture.
# Cold store and temporary weigh station use different docking/staging distances.
DOCKS = (
    (-.820, -.242, .665),
    (-.898, -.300, .699),
    (-.955, -.196, .624),
    (-1.012, -.287, .612),
    (-1.070, -.222, .716),
)
# Four switches on two independent pedestals, window width and clear top.
# Both contact caps and the actual moving arm setpoints follow the pedestal.
LINES = (
    (0., 0., .000, .376, .825),
    (-.041, -.037, .023, .332, .803),
    ( .025, -.066, -.025, .420, .872),
    (-.062, .012, -.033, .350, .843),
    ( .019, -.028, .042, .397, .811),
)
PARTS = ("018", "020", "079", "038", "001")


def item_for(code, seed):
    # Rotating the order by task yields two examples of each part per layout.
    # The overhead scan must intersect the part's central cross-section.
    return PARTS[((int(seed) % 10) // 2 + int(code[1:]) - 1) % 5]


def params(code, layout):
    if layout not in range(5):
        raise ValueError("unknown arrangement")
    if code.startswith("C"):
        x, tx, tz = DOCKS[layout]
        spec = dict(park_x_m=x, park_y_m=L.CARTY, rack_x_m=tx, rack_z_m=tz)
        if code == "C06":
            spec["shuttle_x_m"] = round(SECOND[0]+x-PARK[0], 6)
        return spec
    dx, dy, dz, width, top = LINES[layout]
    keys = [[round(x + dx*(1 if i%2==0 else -1), 6),round(y+dy,6),round(z+dz,6)]
            for i,(x,y,z) in enumerate(KEYS)]
    return dict(switches_xyz_m=keys, opening_width_m=width, opening_top_m=top)


def arr(g, attr="pos"):
    return np.fromstring(g.get(attr,"0 0 0"), sep=" ")


def move(g, offset):
    g.set("pos", L.vec(arr(g)+offset))


def _dock(w, spec):
    x = spec["park_x_m"]
    for g in w.findall("geom"):
        name = g.get("name","")
        px,py,pz=arr(g)
        if name in ("depot", "depot_stripe", "rail", "indicator", "meter", "stand"):
            dx, dz = spec["rack_x_m"]-L.TRAY, spec["rack_z_m"]-L.TZ
            if name == "depot":
                half = arr(g, "size")
                half[2] += dz/2
                g.set("size",L.vec(half))
                dz /= 2
            move(g,[dx,0,dz])
        elif (name.startswith(("second","align")) or
              (pz==.001 and abs(px-L.PICK)<.32 and abs(py-L.CARTY)<.28)):
            move(g,[x-L.PICK,0,0])
    w.find("body[@name='carrier']").set("pos",L.vec([spec["rack_x_m"],0,spec["rack_z_m"]]))


def _conveyor(w,spec):
    for i,key in enumerate(spec["switches_xyz_m"]):
        w.find(f"body[@name='push{i}']").set("pos", L.vec(key))
    width,top=spec["opening_width_m"],spec["opening_top_m"]
    for g in w.findall("geom"):
        x,y,z=arr(g)
        name=g.get("name","")
        if name in ("window_upper","window_side1","window_side-1"):
            half=arr(g,"size")
            if name=="window_upper":
                z=(1.76+top)/2
                half[2]=(1.76-top)/2
            else:
                y=np.sign(y)*(.84+width/2)/2
                half[1]=(.84-width/2)/2
            g.set("size",L.vec(half))
            g.set("pos",L.vec((x,y,z)))
        elif abs(x-L.WALL)<1e-7 and z==.831:
            move(g,[0,0,top-.825])
            g.set("size",L.vec([.037,width/2+.014,.007]))
        elif abs(x-L.WALL)<1e-7 and abs(y)==.189:
            g.set("pos",L.vec([x,np.sign(y)*(width/2+.001),(.641+top)/2]))
            g.set("size",L.vec([.037,.008,(top-.641)/2]))
        else:
            for i,(kx,ky,kz) in enumerate(KEYS):
                # Only the switch consoles, deck trim, mounting legs and beacons.
                if abs(y-ky)>1e-7:
                    continue
                if (abs(x-kx)<1e-7 or
                        (i<2 and abs(abs(x-kx)-.102)<1e-7)):
                    offset=np.array(spec["switches_xyz_m"][i])-KEYS[i]
                    if z in (.30,.315,.02):
                        if z==.02:
                            offset[2]=0
                        else:
                            offset[2]/=2.
                            half=arr(g,"size")
                            half[2]+=offset[2]
                            g.set("size",L.vec(half))
                    move(g,offset)
                    break


@lru_cache(maxsize=12)
def _fixture(code, layout, item, sign):
    root=ET.fromstring(xml(code,item,sign))
    w=root.find("worldbody")
    spec=params(code,layout)
    (_dock if code.startswith("C") else _conveyor)(w,spec)
    return ET.tostring(root,encoding="unicode")


def model(code,layout,seed):
    item=item_for(code,seed)
    sign=selector(seed) if code=="D04" else 1
    make=_bind(make_model, _xml=lambda k: _fixture(code,layout,k,sign))
    return make(item)


def rack_l(code,layout):
    if code[0]=="D":
        return L
    x,tx,tz=DOCKS[layout]
    return SimpleNamespace(**{**vars(L),"TRAY":tx,"TZ":tz})


def park(code,layout):
    if code.startswith("D"):
        return PARK
    return np.array([DOCKS[layout][0],L.CARTY,0.])


def second(layout):
    return (round(SECOND[0]+DOCKS[layout][0]-PARK[0],6),SECOND[1],0.)


def reset(item,seed):
    # Same source pose generator as stage 2 with bounded in-cassette offsets.
    # The steel tray has a smaller tolerance than the AGV bin.
    key=int(item["object_id"][:3])
    return np.random.default_rng([seed,key]).uniform(-1.,1.,3)*[.023,.023,17.]


class Station(Cell):
    def __init__(self,code,layout,seed):
        self.layout=layout
        self.spec=params(code,layout)
        self.park=park(code,layout)
        self.rack=rack_l(code,layout)
        keys=self.spec.get("switches_xyz_m",KEYS)
        self.wait=MethodType(_bind(Cell.wait,L=self.rack),self)
        self.push=MethodType(_bind(Workshop.push,KEYS=keys),self)
        self.prepare_key=MethodType(_bind(Workshop.prepare_key,KEYS=keys),self)
        self.place_on_tray=MethodType(_bind(Cell.place_on_tray,L=self.rack),self)
        base=_bind(Workshop.__init__,KEYS=keys,sample=reset)
        init=_bind(Cell.__init__,Workshop=type("Reset",(),{"__init__":base}),part=item_for,
                   model=lambda c,s:model(c,layout,s))
        init(self,code,seed)
        self.e["arrangement"]=layout
        self.e["geometry"]=self.spec
        self.initial["seeded_offset_xy_yaw_deg"]=reset(self.item,seed)

    def mm(self):
        return round(float(self.rack.TRAY+self.d.qpos[19]),6)

    def goto(self,goal=None,*,suspended=False):
        return super().goto(self.park if goal is None else goal,suspended=suspended)

    def parked(self):
        margin=_bind(mobile.parking_margin,GOAL=self.park)(self.pose)
        return bool(margin>=0 and np.linalg.norm(self.d.qvel[16:19])<.005),round(float(margin),6)


def run(code,layout,seed):
    s=Station(code,layout,seed)
    if code[0]=="C":
        _bind(old.freight,SECOND=second(layout))(s)
    else:
        old.conveyor(s)
    return dict(**s.finish(),layout_spec=s.spec,assets=[s.item["object_id"]])


def judge(code,evidence):
    layout=evidence.get("arrangement")
    if layout not in range(5) or evidence.get("geometry")!=params(code,layout):
        return {"工位几何与记录一致":False}
    evaluate=_bind(old.judge,L=rack_l(code,layout),PARK=park(code,layout),SECOND=second(layout))
    return evaluate(code,evidence)
