"""Five spatial layouts per rack or assembly task. No hardware or model transport.

The hand closes directly on the catalog mesh in E01--05; E06 transports an
independent catalog item inside an open tray. G retains the two mating pieces'
designed clearances. Stage 2 control and scoring are reused without globals.
"""
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..duopilot.station import clip, vec
from ..factory.assets import catalog, mesh, surface_mesh
from ..scenes import _bind
from ..stage2 import fixtures as old
from ..stage2.fixtures_rule import Rule

TASKS = old.TASKS
_DATA = {x["id"][:3]: x for x in catalog()}
# Rack centre, lateral pitch factor, upper deck height and lower deck height.
_RACK = (
    (-.315, 1., .876, .778),
    (-.343, .92, .899, .790),
    (-.290, 1.02, .863, .768),
    (-.303, .88, .883, .758),
    (-.324, 1.04, .906, .801),
)
# Seat centre shift, installation yaw, infeed centre shift. The workpiece and
# receiving seat move independently. The rails in G05 lie along world X.
_PLANT = (
    ( .000, .000, .00, .000, .000),
    (-.055, .070, .23,-.025, .034),
    ( .052,-.063,-.31, .034,-.038),
    ( .038, .082,-.20,-.035,-.043),
    (-.094,-.098, .31, .046, .059),
)
# Indexed by physical configuration, never by trial success.
_STOCK = ("007","023","042","062","112","113")
_COLORS = dict(red=old.RED, reserve=old.VIOLET, yellow=old.AMBER, blue=old.BLUE,
               upper=old.AMBER, lower=old.BLUE, old=old.RED, new=old.AQUA,
               stock=old.AQUA, insert=old.AMBER)


def spec(code, layout):
    if code not in TASKS or layout not in range(5):
        raise ValueError((code, layout))
    if code[0] == "E":
        x, sx, high, low = _RACK[layout]
        return dict(center_m=x, bay_pitch_m=round(.215*sx, 6), width_m=round(.686*sx, 6),
                    levels_m=[low, high], buffer_x_m=x, gate_center_m=x+.165*sx if code=="E05" else None)
    dx, dy, yaw, ax, ay = _PLANT[layout]
    if code == "G05":
        return dict(stop_face_x_m=-.046+dx*.5, lane_y_m=-.08+.9*dy, lane_clearance_m=.0035,
                    feed_x_m=-.521+ax*.45)
    if code == "G06":
        return dict(seat_m=[old.NEST[0]+dx*.52, old.NEST[1]+dy*.54], yaw_rad=yaw,
                    left_supply_m=[old.A[0]+ax,old.A[1]+ay],
                    right_supply_m=[old.D[0]-ax,old.D[1]-ay])
    base = .64 if code=="G02" else -.46 if code=="G04" else 0.
    return dict(seat_m=[old.B[0]+dx,old.B[1]+dy], yaw_rad=base+yaw,
                # Keep the widest bridge supply outside the rotated receiver base.
                supply_m=[old.A[0]+(-.058 if layout==4 else ax),old.A[1]+ay])


def setup(code, layout, seed):
    cfg = spec(code, layout)
    if code[0]=="E":
        cx, sx, high, low = _RACK[layout]
        start, goal = old.setup(code,seed)
        def pose(p):
            # Sampled poses are rounded to 0.1 micrometre, including their Z.
            h = high if abs(p[2]-old.HIGH)<1e-7 else low if abs(p[2]-old.LOW)<1e-7 else p[2]
            return (cx+(p[0]+.315)*sx,p[1],h,p[3])
        start = {k:pose(v) for k,v in start.items()}
        goal = {k:pose(v) for k,v in goal.items()}
        return start, goal
    rng = np.random.default_rng([ord("G"), int(code[1:]), seed])
    def jitter(xy, dx=.03, dy=.02, da=.24):
        return tuple((np.r_[xy,old.Z,0.] + rng.uniform(-1.,1.,4)*[dx,dy,0.,da]).round(7))
    if code=="G05":
        x,y = cfg["feed_x_m"],cfg["lane_y_m"]
        return {"slide": jitter([x,y], .038, .0013, .024)}, {
            "slide": (cfg["stop_face_x_m"]-.047, y, old.Z, 0.)}
    dest = (*cfg["seat_m"], old.Z+.009, cfg["yaw_rad"])
    if code=="G06":
        return {"socket":jitter(cfg["left_supply_m"]), "core":jitter(cfg["right_supply_m"])}, {
            "socket":dest,"core":(*old.offset(dest,0.,0.,.009),dest[3])}
    part = {"G01":"pin", "G02":"key", "G03":"ring", "G04":"bridge"}[code]
    return {part:jitter(cfg["supply_m"],.038,.025,.19)}, {part:dest}


def stock(code, layout, seed):
    if not code.startswith("E"):
        return {}
    if code == "E06":
        return dict(insert="073")
    names = setup(code, layout, seed)[0]
    return {k:_STOCK[(int(code[1:])-1+layout+2*j)%len(_STOCK)] for j,k in enumerate(names)}


@lru_cache(None)
def shape(short):
    """Preserve catalog aspect and individual collision hull. Centre at floor."""
    uid = _DATA[short]["id"]
    c, cf = mesh(uid)
    v, vf = surface_mesh(uid)
    order = np.eye(3)[np.argsort(-np.ptp(c,axis=0))]
    if np.linalg.det(order)<0:
        order[0] *= -1
    c, v = c@order.T, v@order.T
    origin = (c.min(axis=0)+c.max(axis=0))*.5
    origin[2] = c[:,2].min()
    scale = .49 if short=="073" else 1.
    c = (c-origin)*scale
    v = (v-origin)*scale
    edges = np.unique(np.sort(cf[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    band = clip(c,edges,-.0125,.0125)
    w = float(np.ptp(band[:,1]))
    z = float(max(.006,band[:,2].max()*.49-.008))
    return c,cf,v,vf,(w,z)


def remodel_rack(w, code, layout, goals):
    cx, sx, high, low = _RACK[layout]
    base = len(w)
    # Generate the nominal X locations and stretch the rack about its original
    # centre. The feed table and robot base stay fixed.
    nominal = {k:((p[0]-cx)/sx-.315,*p[1:]) for k,p in goals.items()}
    _bind(old.rack, HIGH=high, LOW=low)(w,code,nominal)
    for g in list(w)[base:]:
        pos = np.fromstring(g.get("pos"),sep=" ")
        size = np.fromstring(g.get("size"),sep=" ")
        pos[0] = cx+(pos[0]+.315)*sx
        size[0] *= sx
        g.set("pos",vec(pos))
        g.set("size",vec(size))


def tooling(w, code, goals):
    old.tooling(w,code,goals)
    if code=="G05":
        # End both rail profiles at the face of the relocated stop.
        stop = goals["slide"][0]+.047
        for i in range(2):
            for kind,x0 in [("track",-.635),("lip",-.356)]:
                g = w.find(f"geom[@name='{kind}_{i}']")
                p = np.fromstring(g.get("pos"),sep=" ")
                d = np.fromstring(g.get("size"),sep=" ")
                p[0] = (x0+stop)*.5
                d[0] = (stop-x0)*.5
                # 58 mm wide slide constrained by a 65 mm rail opening. The
                # former 70 mm opening let the part miss the 5 mm tolerance.
                if kind=="track":
                    p[1] = goals["slide"][1] + (2*i-1) * (.029+.0035+d[1])
                g.set("pos",vec(p))
                g.set("size",vec(d))


def xml(code, layout, seed):
    make = _bind(old.xml.__wrapped__, setup=lambda k,s:setup(k,layout,s),
                 rack=lambda w,k,g:remodel_rack(w,k,layout,g), tooling=tooling)
    root = ET.fromstring(make(code,seed))
    if not code.startswith("E"):
        return ET.tostring(root,encoding="unicode")
    ET.SubElement(root.find("option"),"flag",multiccd="enable")
    for n in ("upper","lower","platen"):
        top = root.find(f".//geom[@name='{n}']")
        top.attrib.update(priority="1",condim="6",solref=".010 1",solimp=".88 .95 .002",
                          friction=".85 .004 .0025")
    for name, short in stock(code,layout,seed).items():
        b = root.find(f".//body[@name='part_{name}']")
        for g in b.findall("geom"):
            b.remove(g)
        c,cf,v,vf,_ = shape(short)
        for tag, verts, faces in (("hull",c,cf),("surface",v,vf)):
            mid = name+"_"+tag
            ET.SubElement(root.find("asset"),"mesh",name=mid,vertex=vec(verts),face=vec(faces),inertia="convex")
            visual = tag=="surface"
            mass = _DATA[short]["mass_kg"] if name!="insert" else .032
            ET.SubElement(b, "geom",type="mesh",mesh=mid,name=mid,contype="0" if visual else "1",
                          conaffinity="0" if visual else "7",rgba=_COLORS[name] if visual else "0 0 0 0",
                          mass="0" if visual else str(mass),group="0" if visual else "3")
    return ET.tostring(root,encoding="unicode")


def model(code, layout, seed):
    m = mj.MjModel.from_xml_string(xml(code,layout,seed))
    if m.neq or m.nu != (16 if code=="G06" else 8):
        raise ValueError("unexpected constrained part or actuator count")
    return m


class Demo(Rule):
    def __init__(self,code,layout,seed):
        self.layout = layout
        self.items = stock(code,layout,seed)
        self.cfg = spec(code,layout)
        self.buffer = (self.cfg.get("buffer_x_m",old.S2[0]),*old.S2[1:])
        _bind(Rule.__init__, setup=lambda c,s:setup(c,layout,s),
              model=lambda c,s:model(c,layout,s))(self,code,seed)

    def move(self,i=None,p=None,*args,**kwargs):
        if self.code=="E05" and p is not None and p[0]==-.150:
            p = [self.cfg["gate_center_m"],*p[1:]]
        return super().move(i,p,*args,**kwargs)

    def handle(self,k,dest,i=0):
        dims = dict(old.DIMS)
        if k in self.items:
            dims[k] = shape(self.items[k])[-1]
        _bind(Rule.handle,DIMS=dims)(self,k,dest,i)

    def summary(self,err):
        ev = _bind(Rule.summary,S2=self.buffer)(self,err)
        if self.code=="E05":
            p = np.asarray(self.positions)[:,self.loc["stock"]][:,:3]
            across = abs(p[:,1]+.146)<.014
            ev["gap_error"] = np.max(abs(p[across,0]-self.cfg["gate_center_m"]),initial=0.)
        return ev

    def run(self):
        data = _bind(Rule.run,S2=self.buffer)(self)
        data.update(layout_spec=self.cfg, assets=[_DATA[k]["id"] for k in self.items.values()])
        data["initial"].update(catalog_parts={
            k:dict(id=_DATA[n]["id"], catalog_scale=.49 if k=="insert" else 1.,
                   dimensions_m=np.ptp(shape(n)[0],axis=0), grip_width_height_m=None if k=="insert" else shape(n)[-1])
            for k,n in self.items.items()},
            procedural_parts=[k for k in self.src if k not in self.items])
        return data


def run(code, layout, seed):
    return Demo(code,layout,seed).run()


judge = old.judge
