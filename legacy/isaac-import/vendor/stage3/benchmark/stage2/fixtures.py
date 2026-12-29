"""Two AUBO cells with free rigid workpieces and no payload attachments.

IK, OEM link geometry and the compliant two-finger hand come from oldcell.
The open stepped rack supports top-down access. Assembly uses actual through
holes assembled from convex subparts; the guide never constrains the object.
"""
from functools import lru_cache
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..scenes import _bind, oldcell as arm

Z = arm.Z
GREY = ".28 .39 .49 1"
BLUE = ".05 .47 .86 1"
INK = ".09 .16 .22 1"
ALU = ".66 .76 .78 1"
AQUA = ".04 .73 .56 1"
AMBER = "1 .58 .075 1"
RED = ".90 .22 .14 1"
IVORY = ".95 .93 .78 1"
VIOLET = ".54 .39 .87 1"
# Pose (x,y,bottom_z,yaw); dimensions are half extents in metres.
HIGH, LOW = Z + .176, Z + .078
H1 = (-.53, .127, HIGH, 0.)
H2 = (-.315, .127, HIGH, 0.)
H3 = (-.100, .127, HIGH, 0.)
L1 = (-.53, -.040, LOW, 0.)
L2 = (-.315, -.040, LOW, 0.)
L3 = (-.100, -.040, LOW, 0.)
S1 = (-.53, -.235, Z, 0.)
S2 = (-.315, -.235, Z, 0.)
S3 = (-.100, -.235, Z, 0.)
A = (-.502, -.165, Z, 0.)
B = (-.145, -.020, Z + .009, 0.)
NEST = (.042, -.063, Z + .009, 0.)
D = (.365, -.182, Z, 0.)
T = {
    "E01": ("高位拣出", "从上层两件库存中取出红箱送到前方蓝色发货位，邻箱不得移动。"),
    "E02": ("按色分层入库", "将两件到货分别送到对应的黄、蓝库位，黄箱在上层，蓝箱在下层。"),
    "E03": ("先进先出补库", "先将上层旧库存送到发货位，再把新到货补入腾出的同一库位。"),
    "E04": ("跨层换库", "交换上下层两个料箱的位置，先把上层料箱暂存于白框，结束时白框留空。"),
    "E05": ("限高过道上架", "夹持料箱经货架隔板右侧缺口低空通行，放到左侧下层库位，不得越顶或碰撞。"),
    "E06": ("整盘带料上架", "抓住料盘两侧将整盘抬上高层，盘内独立零件不得掉出或被直接夹持。"),
    "G01": ("圆销入孔", "夹住销帽，将立式圆销沿孔轴插到底，退出夹爪。"),
    "G02": ("定向键入槽", "按定位槽方向旋正扁键，使长短边对齐，插入到槽底后释放。"),
    "G03": ("套环上轴", "夹持方形套环的外侧，使中心孔套过立轴并落到基座。"),
    "G04": ("双孔桥板装配", "旋转桥板使两个通孔同时对准两根导柱，落到底板后释放。"),
    "G05": ("压轨侧向进给", "合拢夹爪从尾部水平推送滑块，沿带压边的导轨推进至止挡后退回。"),
    "G06": ("双臂装座插芯", "左臂将空座体放到中央基准台并撤离，右臂再把插芯装入座体内。"),
}
TASKS = {k: dict(title=t, goal=g, arms="i10H+i5H" if k == "G06" else "i10H", agv=False)
         for k, (t, g) in T.items()}


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def offset(pose, x, y, z=0):
    return [*(np.asarray(pose[:2]) + rot(pose[3]) @ [x, y]), pose[2] + z]


def quat(yaw):
    return [np.cos(.5 * yaw), 0, 0, np.sin(.5 * yaw)]


def setup(code, seed):
    """Randomize stock and (for assembly) fixture pose before running any controller."""
    rng = np.random.default_rng([ord(code[0]), int(code[1:]), seed])
    def jitter(p, dx=.022, dy=.015, da=.26):
        return tuple((np.asarray(p) + rng.uniform(-1, 1, 4) * [dx, dy, 0., da]).round(7))
    p, g = {}, {}
    if code == "E01":
        p = dict(red=jitter(H2), reserve=jitter(H3))
        g = dict(red=S2)
    if code == "E02":
        p = dict(yellow=jitter(S1), blue=jitter(S3))
        g = dict(yellow=H1, blue=L3)
    if code == "E03":
        p = dict(old=jitter(H2), new=jitter(S1))
        g = dict(old=S3, new=H2)
    if code == "E04":
        p = dict(upper=jitter(H3), lower=jitter(L1))
        g = dict(upper=L1, lower=H3)
    if code == "E05":
        p = dict(stock=jitter((-.53, -.258, Z, 0.), .022, .014))
        g = dict(stock=L1)
    if code == "E06":
        tray = jitter(S2, .022, .013, .20)
        p = dict(tray=tray, insert=(*offset(tray, rng.uniform(-.014,.014), 0, .011), tray[3]))
        g = dict(tray=H2)
    if code in ("G01", "G02", "G03", "G04"):
        part = {"G01":"pin", "G02":"key", "G03":"ring", "G04":"bridge"}[code]
        p = {part:jitter(A, .041, .025, .32)}
        angle = {"G01":0., "G02":.64, "G03":0., "G04":-.46}[code]
        g = {part:jitter((*B[:3], angle), .026, .026, .075)}
    if code == "G05":
        y = float(rng.uniform(-.14, -.028))
        p = dict(slide=jitter((-.521, y, Z, 0.), .058, .002, .032))
        g = dict(slide=(-.093, y, Z, 0.))
    if code == "G06":
        p = dict(socket=jitter(A), core=jitter(D))
        nest = jitter(NEST, .013, .014, .056)
        g = dict(socket=nest, core=(*offset(nest, 0., 0., .009), nest[3]))
    if not p:
        raise ValueError(code)
    return p, g


def solid(body, name, pos, size, color, mass=None, yaw=0., cylinder=False):
    kw = dict(name=name, pos=pos, size=size, rgba=color, quat=quat(yaw),
              contype=1, conaffinity=7, condim=4, solref=".006 1")
    if mass is not None:
        kw["mass"] = mass
    return arm.elem(body, "geom", type="cylinder" if cylinder else "box", **kw)


def target(w, pose, color, dx=.079, dy=.056):
    for j in [-1, 1]:
        arm.decor(w, offset(pose, 0., j*dy, .0004), [dx, .0023, .0004], color)
        arm.decor(w, offset(pose, j*dx, 0., .0004), [.0023, dy, .0004], color)


def frame(w, dual):
    x, width = (-.105, .582) if dual else (-.306, .381)
    solid(w, "platen", [x, -.073, Z-.02], [width, .303, .02], ALU)
    for side in (-1, 1):
        for sign in (-1, 1):
            leg = [x+side*(width-.04), -.073 + sign*.235, .33]
            arm.decor(w, leg, [.022,.026,.33], GREY)
            arm.decor(w, [*leg[:2], .013], [.038,.036,.013], INK)
    arm.decor(w, [x,-.372,.638], [width,.005,.021], INK)
    for k in range(11):
        arm.decor(w, [x-.32 + k*.064,-.379,.639], [.018,.002,.003], AQUA)
    for x, y, z in arm.BASE[:1+int(dual)]:
        arm.decor(w, [x,y,z/2], [.12,.12,z/2-.01], GREY)
        arm.decor(w, [x,y,z-.009], [.152,.152,.009], INK)
        arm.decor(w, [x,y,.018], [.16,.16,.018], INK)


def rack(w, code, goals):
    for i, (y, level) in enumerate([(.127, HIGH), (-.04, LOW)]):
        solid(w, ["upper", "lower"][i], [-.315, y, level-.009], [.343,.078,.009], GREY)
        arm.decor(w, [-.315,y-.079,level-.008], [.343,.002,.007], AMBER)
        for j, x in enumerate([-.65, -.422, -.207, .02]):
            solid(w, f"post_{i}_{j}", [x,y+.059,(Z+level)/2], [.007,.014,(level-Z)/2], INK)
            for s in (-1,1):
                arm.decor(w,[x,y+s*.05,(Z+level)/2],[.006,.009,(level-Z)/2],INK)
        for j, x in enumerate([-.53, -.315, -.10]):
            arm.decor(w, [x,y-.082,level-.008], [.023,.001,.004], IVORY)
            target(w, (x,y,level,0.), ".44 .56 .64 1")
    solid(w, "backboard", [-.315,.218,.813], [.342,.007,.112], INK)
    for j in range(12):
        arm.decor(w, [-.620 + j*.055,.210,.902], [.014,.002,.008], ALU)
    for key, pose in goals.items():
        color = dict(yellow=AMBER, blue=BLUE, old=RED, new=AQUA, upper=AMBER, lower=BLUE)
        target(w, pose, color.get(key, BLUE), .075, .052)
    if code == "E04":
        target(w, S2, IVORY)
    if code == "E05":
        for j, (x, dx) in enumerate([(-.451,.217), (-.014,.051)]):
            solid(w, f"screen_{j}", [x,-.146,.792], [dx,.010,.092], ".18 .47 .58 .58")
            arm.decor(w, [x,-.146,.882], [dx,.011,.003], AMBER)
            for s in (-1,1):
                arm.decor(w,[x+s*(dx-.004),-.146,.791],[.004,.011,.091],INK)


def surround(body, pose, a, b, sx, sy, z, h, color, mass=None, name="guide"):
    """Solid frame with a real rectangular hole, optional free-body mass per bar."""
    for j, s in enumerate((-1, 1)):
        for axis, xy, size in [
            ("x", [s*(a+sx)/2, 0], [(sx-a)/2, b, h]),
            ("y", [0, s*(b+sy)/2], [sx, (sy-b)/2, h]),
        ]:
            solid(body, f"{name}_{axis}{j}", offset(pose, *xy, z), size, color, mass, pose[3])


def tooling(w, code, goals):
    if code == "G05":
        x, y = goals["slide"][:2]
        for j, s in enumerate((-1,1)):
            solid(w,f"track_{j}",[-.328,y+s*.042,Z+.021],[.291,.007,.021], GREY)
            solid(w,f"lip_{j}",[-.204,y+s*.032,Z+.049],[.152,.011,.005], AMBER)
        solid(w, "hard_stop", [x+.047+.009,y,Z+.023], [.009,.056,.023], RED)
        return
    dest = list(goals.values())[0]
    solid(w, "seat", [*dest[:2],Z+.0045], [.131,.112,.0045], GREY, yaw=dest[3])
    for sx in (-1,1):
        for sy in (-1,1):
            arm.elem(w, "geom", type="cylinder", size=[.008,.002],
                     pos=offset(dest,.113*sx,.093*sy,.002), rgba=INK, contype=0, conaffinity=0)
    if code == "G01":
        # Tangential blocks, 32 mm inscribed bore around a 24 mm pin.
        for k in range(16):
            ang = k*np.pi/8
            xy = np.asarray(dest[:2]) + rot(ang) @ [.033,0]
            solid(w, f"bore_{k}", [*xy,dest[2]+.0225], [.017,.010,.0225], INK, yaw=ang)
    if code == "G02":
        surround(w, dest,.031,.012,.063,.043,.0225,.0225,INK)
    if code in ("G03","G04"):
        for k,x in enumerate([0.] if code=="G03" else [-.056,.056]):
            solid(w, f"shaft{k}",offset(dest,x,0,.030),[.014,.030],AMBER,cylinder=True)
    if code == "G06":
        target(w, (*dest[:3],0), AQUA, .062, .051)


# (jaw width, TCP height from bottom) for each geometric workpiece.
DIMS = dict(tray=(.068,.014), pin=(.040,.058), key=(.040,.058),
            ring=(.076,.011), bridge=(.062,.011), socket=(.076,.015),
            core=(.040,.049), slide=(.058,.012))
BOX = (.052,.012)
ORIGIN = (0.,0.,0.,0.)


def part(w, name, pose):
    x,y,z,yaw = pose
    b = arm.elem(w, "body", name="part_"+name, pos=[x,y,z+.0004], quat=quat(yaw))
    arm.elem(b, "freejoint", name=name+"_joint")
    def box(pos,size,mass,color,n=0):
        solid(b, name+str(n), pos,size,color,mass)
    if name in ("pin","key","core"):
        h = .039 if name=="core" else .048
        if name=="pin":
            solid(b,"dowel",[0,0,h/2],[.012,h/2],ALU,.045,cylinder=True)
        else:
            size = [.027,.008] if name=="key" else [.017,.012]
            box([0,0,h/2],[*size,h/2],.045,ALU)
        box([0,0,h+.016],[.034,.020,.016],.063,RED,1)
        arm.decor(b,[.022,0,h+.0322],[.006,.013,.0002], IVORY)
    elif name=="bridge":
        for j,s in enumerate((-1,1)):
            box([0,s*.025,.017],[.092,.006,.017],.03,BLUE,j)
            box([s*.084,0,.017],[.008,.019,.017],.012,BLUE,j+2)
        box([0,0,.017],[.036,.019,.017],.063,BLUE,4)
    elif name=="ring":
        surround(b,ORIGIN,.019,.019,.041,.038,.017,.017,BLUE,.031,"rim")
    elif name=="socket":
        box([0,0,.0045],[.045,.038,.0045],.042,AQUA)
        surround(b,ORIGIN,.023,.018,.026+.019,.038,.0255,.0165,AQUA,.024,"socket")
    elif name=="slide":
        box([0,0,.018],[.047,.029,.018],.135,BLUE)
        arm.decor(b,[.022,0,.0362],[.005,.019,.0002],IVORY)
    elif name=="tray":
        box([0,0,.0055],[.060,.034,.0055],.037,BLUE)
        surround(b,ORIGIN,.054,.028,.060,.034,.024,.013,BLUE,.017,"tray")
    elif name=="insert":
        box([0,0,.015],[.019,.016,.015],.044,AMBER)
    else:
        shade = dict(red=RED, reserve=VIOLET, yellow=AMBER, blue=BLUE,
                     upper=AMBER, lower=BLUE, old=RED,new=AQUA,stock=AQUA)[name]
        box([0,0,.022],[.041,.026,.022],.115,shade)
        arm.decor(b,[.009,0,.04425],[.016,.014,.00025],IVORY)
        for j in range(5):
            arm.decor(b,[.000+j*.004,0,.0446],[.0009,.011,.0001],INK)


@lru_cache(maxsize=5)
def xml(code, seed):
    start, goals = setup(code, seed)
    dual = code == "G06"
    parser = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=ET.fromstring))
    build = _bind(arm.model_for, fixture=lambda root: None, ARMS=arm.ARMS[:1+int(dual)], mj=parser)
    root = build(arm.ITEMS[0])
    w = root.find("worldbody")
    w.remove(w.find("body[@name='payload']"))
    root.find("asset").remove(root.find("asset/mesh[@name='source']"))
    frame(w,dual)
    (rack if code[0]=="E" else tooling)(w,code,goals)
    for name, pose in start.items():
        part(w,name,pose)
    # Decorative markings on free objects do not contribute dynamic mass.
    for geom in w.findall("body/freejoint/../geom[@contype='0']"):
        geom.set("mass","0")
    return ET.tostring(root,encoding="unicode")


def model(code, seed):
    m = mj.MjModel.from_xml_string(xml(code, seed))
    if m.neq or m.nu != (16 if code=="G06" else 8):
        raise ValueError("unexpected constrained object or actuator count")
    return m

def run(code, seed):
    from .fixtures_rule import Rule
    return Rule(code, seed).run()


def judge(code, evidence):
    """Grade measured contacts, paths and poses only. Neither the GUI nor expert
    event names nor the controller's own success assessment contribute credit.
    """
    e = evidence
    obs = e["objects"]
    target_for = e["goals"]
    parts = {
        "E01":("red",), "E02":("yellow","blue"), "E03":("old","new"),
        "E04":("upper","lower"), "E05":("stock",), "E06":("tray",),
        "G01":("pin",), "G02":("key",), "G03":("ring",), "G04":("bridge",),
        "G05":("slide",), "G06":("socket","core")
    }[code]
    def stable(k):
        row = obs[k]
        return (row["end_free"] and row["drift_m"] < .001 and row["quaternion_drift"] < .01
                and row["yaw_tilt_rad"] < .04)

    def on(k, surface):
        return obs[k]["support_frames"].get(surface,0) >= 245

    def delta(k):
        return np.asarray(obs[k]["final"])-target_for[k]

    def fit(k, xy, z=.002, angle=.05):
        v = delta(k)
        return np.linalg.norm(v[:2]) < xy and abs(v[2]) < z and abs(v[3]) < angle

    checks = {
        "手臂无设备干涉":not e["robot_collisions"],
        "全部工件已松开且末段半秒稳定": all(stable(k) for k in obs)
    }
    if code != "G05":
        checks["各目标经指定臂双指受力离台"] = all(obs[k]["air_hold_s"] >= .12 for k in parts)
    if code[0] == "E":
        surfaces = {"red":"platen", "yellow":"upper", "blue":"lower", "old":"platen",
                    "new":"upper", "lower":"upper", "upper":"lower", "stock":"lower", "tray":"upper"}
        checks["落入指定区域并由对应层板承托"] = all(
            fit(k,.012) and on(k,surfaces[k]) for k in parts)
    if code=="E01":
        checks["未触动相邻库存"] = (on("reserve","upper") and
            obs["reserve"]["peak_travel_m"] < .002 and not obs["reserve"]["touch_s"])
    elif code=="E02":
        checks["黄箱高于蓝箱且分列存放"] = (
            obs["yellow"]["final"][2] > obs["blue"]["final"][2]+.080 and
            obs["yellow"]["final"][0] < obs["blue"]["final"][0]-.35)
    elif code=="E03":
        checks["旧箱交付后才拾取新箱"] = (e["buffer_s"] >= .5 and
            0 < e["buffer_start_s"] < obs["new"]["first_touch_s"]-.5)
    elif code=="E04":
        checks["白框接住上层箱并独立支撑"] = (
            e["buffer_s"] >= .5 and 0 < e["buffer_start_s"] < obs["lower"]["first_touch_s"])
        checks["下层箱放好才重新夹取上层箱"] = (
            e["buffer_start_s"] < e["swap_settle_s"] < e["regrip_s"]-.25
            and e["regrip_s"] < e["last_upper_contact_s"])
    elif code=="E05":
        checks["穿过右侧缺口且载荷未越顶"] = (
            e["cross_frames"] >= 5 and e["cross_gripped"] and e["gap_error"] < .025
            and .788 < e["cross_low"] <= e["cross_height"] < .840)
    elif code=="E06":
        lo,hi = e["cargo_height_range"]
        checks["物料随盘且未出界"] = (
            e["max_cargo_offset_m"] < .027 and .008 < lo <= hi < .016 and on("insert","tray"))
        checks["未直接夹取盘内零件"] = obs["insert"]["touch_s"]==0.
    elif code=="G01":
        checks["圆销同轴并触底"] = fit("pin",.003) and on("pin","seat")
    elif code=="G02":
        checks["对齐键槽并触底"] = fit("key",.003,angle=.025) and on("key","seat")
        checks["完成在手转向"] = abs(obs["key"]["final"][3]-e["start"]["key"][3]) > .20
    elif code=="G03":
        checks["套环中心对准立轴且由底板承托"] = fit("ring",.004) and on("ring","seat")
    elif code=="G04":
        f = obs["bridge"]["final"]
        g = target_for["bridge"]
        for x, side in [(-.056,"左"),(.056,"右")]:
            checks[side+"孔中心与导柱重合"] = (
                np.linalg.norm(np.subtract(offset(f,x,0),offset(g,x,0)))<.003)
        checks["桥板压至底板并符合朝向"] = fit("bridge",.003,angle=.024) and on("bridge","seat")
    elif code=="G05":
        slide = obs["slide"]
        checks["接触推送且未抬起"] = slide["touch_s"]>.2 and slide["z_max"]<Z+.002
        checks["进入轨道并抵达止挡"] = (
            fit("slide",.005) and on("slide","platen") and e["stop_contact_s"]>.04)
    elif code=="G06":
        checks["左臂装座后右臂取芯"] = (e["buffer_s"]>.5 and
            0 < e["buffer_start_s"] < obs["core"]["first_touch_s"]-.5)
        checks["座体已落在基准台"] = fit("socket",.003) and on("socket","seat")
        relative = np.asarray(obs["core"]["final"])-obs["socket"]["final"]
        checks["插芯装入座内并触底"] = (
            np.linalg.norm(relative[:2]) < .004 and abs(relative[2]-.009) < .0015
            and abs(relative[3]) < .025 and on("core","socket"))
    return {k:bool(v) for k,v in checks.items()}
