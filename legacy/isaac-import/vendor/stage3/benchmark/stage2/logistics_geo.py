"""Layout variants for AGV freight and the four-switch wall conveyor."""
from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np
from ..scenes import _bind
from ..shopfloor.geometry import _xml, make_model
from ..workshop.geometry import cell as L

# The freight dock uses the same AUBO kinematics and west-door occupancy map.
# The line beneath the receiving bin is replaced by an inert pedestal.
YARD = (-.868, -.695, .478)
SECOND = (-1.478, -.135, 0.)
TEAL = ".012 .68 .58 1"
BLUE = ".075 .35 .90 1"
RED = ".98 .22 .12 1"
GOLD = ".98 .59 .05 1"
LIGHT = ".77 .87 .9 1"
DARK = ".11 .21 .31 1"
PARTS = dict(C01="020", C02="079", C03="018", C04="020", C05="038", C06="079",
             D01="001", D02="018", D03="079", D04="038", D05="018", D06="020")


def selector(seed):
    return 1 if np.random.default_rng([int(seed), 7]).random() > .5 else -1


def part(code, seed):
    if code == "C04":
        return "079" if selector(seed) > 0 else "020"
    return PARTS[code]


def decor(w, name, centre, half, colour):
    L.box(w, centre, half, colour, name=name, contype=0, conaffinity=0)


def border(w, name, centre, size, colour):
    x, y, z = centre
    a, b = size
    for s in (-1, 1):
        decor(w, name + "x" + str(s), (x+s*a,y,z), (.005,b,.001), colour)
        decor(w, name + "y" + str(s), (x,y+s*b,z), (a,.005,.001), colour)


def hide(g):
    # Placeholder joints remain at rest so every variant has the same qpos schema.
    g.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0", group="5")


def dock(w, code):
    # Remove the production line, rear buttons and divider. Keep status lamps
    # at the dock, but no unused pushbuttons or parked second arm in the view.
    static = list(w.findall("geom"))
    names = [g.get("name") for g in static]
    begin = names.index("frame")
    end = names.index("wall_north")
    for i, g in enumerate(static):
        x, y, z = map(float, g.get("pos", "0 0 0").split())
        if (begin <= i < end or i >= names.index("back_console0") or
                (i < begin and x > .50)):
            if g.get("name") == "table_B":
                g.attrib.update(pos=L.vec([*YARD[:2], YARD[2]-.023]), size=".16 .116 .023",
                                rgba=".28 .57 .62 1")
            elif g.get("name") in ("lamp0","lamp1","alert0","alert1"):
                # Workshop telemetry still has named witnesses below the floor.
                g.set("pos", "0 0 -1")
            else:
                w.remove(g)
    for name in ("i5H_base_link","push0","push1","push2","push3"):
        for g in w.find(f"body[@name='{name}']").iter("geom"):
            hide(g)
    # A stationary tray sits on a steel stand. The held position servo has
    # the same compliance as the workshop tray, but its drive stays disabled.
    c = TEAL if code != "C04" else GOLD
    decor(w, "depot", (L.TRAY,0,.309), (.168,.106,.309), DARK)
    decor(w, "rail", (L.TRAY,0,.631), (.204,.146,.013), c)
    decor(w, "depot_stripe", (L.TRAY,-.107,.55), (.125,.002,.015), LIGHT)
    decor(w, "west_pallet", (*YARD[:2],.21), (.146,.099,.21), DARK)
    border(w, "target", YARD, (.143,.105), GOLD if code == "C05" else LIGHT)
    if code == "C06":
        border(w, "second", (*SECOND[:2],.002), (.284,.253), TEAL)
    if code == "C04":
        decor(w,"indicator",(-.141,.132,.775),(.069,.015,.044),DARK)
        decor(w,"meter",(-.141,.115,.775),(.057,.003,.031),TEAL)
        decor(w,"stand",(-.141,.14,.696),(.015,.015,.053),DARK)
    if code == "C03":
        for s in (-1,1):
            decor(w, f"align{s}", (L.PICK+s*.022,L.CARTY-.303,.002), (.004,.045,.001), GOLD)


@lru_cache(maxsize=40)
def xml(code, short, sign):
    root = ET.fromstring(_xml(short))
    w = root.find("worldbody")
    if code.startswith("C"):
        dock(w, code)
    if code in ("D03","D04","D06"):
        for g in w.find("body[@name='agv']").iter("geom"):
            hide(g)
    if code == "D03":
        # Scan field and reflective mark. The sensor itself casts a vertical ray.
        decor(w,"scan_post",(-.116,.18,.77),(.014,.012,.147),DARK)
        decor(w,"scan_head",(-.116,.08,.913),(.028,.118,.017),TEAL)
        decor(w,"scan_beam",(-.116,0,.79),(.006,.006,.098),".2 1 .65 .33")
        w.find("geom[@name='scan_beam']").set("group","2")
        for s in (-1,1):
            decor(w,f"scan{s}",(-.116,s*.158,.633),(.029,.012,.003),TEAL)
    if code == "D04":
        for s in (-1,1):
            border(w, f"sort{s}", (L.GOAL,s*.074,L.Z+.001), (.143,.061), TEAL if s>0 else GOLD)
        decor(w,"sort_light",(.577,.221,.82),(.043,.019,.043), TEAL if sign>0 else GOLD)
        decor(w,"sort_post",(.577,.221,.41),(.015,.015,.41), DARK)
    if code == "D05":
        decor(w,"rework",(.151,-.169,.638),(.31,.006,.013),BLUE)
    if code == "D06":
        for i in range(15):
            decor(w, f"danger{i}", (-.421+i*.067,-.17,.627), (.024,.006,.014), RED)
    return ET.tostring(root, encoding="unicode")


def model(code, seed):
    short = part(code, seed)
    make = _bind(make_model, _xml=lambda k: xml(code,k,selector(seed)))
    return make(short)
