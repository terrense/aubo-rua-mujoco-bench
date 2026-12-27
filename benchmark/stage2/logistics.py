"""Twelve freight jobs with rule witnesses. No model endpoint or old-suite mutations."""
import math
import mujoco as mj
import numpy as np
from .logistics_geo import model, L, selector, SECOND, YARD
from .logistics_cell import Cell, GATE, LEFT, RIGHT, DOCK, BAY2, LINE
from ..workshop.geometry import BASE, PARK

TASKS = {}
for _code,_title,_goal in [
    ("C01","入库卸车","车辆绕柜停稳，取下货物并在入库台对准中心放稳，车辆留站。"),
    ("C02","西门发货","空车到站，缓存台取货装框，载货车返回西门。"),
    ("C03","车内转向","入站后原框垂直提货，长轴转为纵向放回，禁止暂存或带离。"),
    ("C04","称重分流","卸至称台，称重超过 60 g 的留检，轻件回装车辆。"),
    ("C05","撤车换低托","卸至暂存台，空车退至西门，重新抓取转存低位托架。"),
    ("C06","悬持移泊","取物后保持夹持，车辆横移至二号泊位，放回装框再送回一号位。"),
    ("D01","跨窗接驳","西门进料，装盘正送过窗，核验光学到位并停带，原盘内等待接取。"),
    ("D02","交付与空盘回送","到站卸货，穿窗送带，交付至 B 台后回送空盘并按停。"),
    ("D03","定点停扫续送","预装盘先在扫码区停稳并扫到物料，重新启带，二次停靠接取区。"),
    ("D04","到站分流","过窗停稳后，按到站分流灯将工件放到对应颜色的 B 台区域。"),
    ("D05","返修件逆向出库","右臂从 B 台装入返修托盘，逆向过窗，左臂卸入已停稳的车辆。"),
    ("D06","堵转隔离与撤臂","编码器停滞且驱动未撤时按停复核，双臂后撤至隔离区，禁止接取。"),
]:
    TASKS[_code] = dict(title=_title, goal=_goal,arms="i10H" if _code[0]=="C" else "i10H + i5H",
                        agv=_code[0]=="C" or _code in ("D01","D02","D05"))


def load_cart(s):
    s.note("对准车厢中心装框")
    s.put(0,(*s.pose[:2],L.CARTZ))


def freight(s):
    s.inbound()
    s.take(0)
    if s.code=="C02":
        load_cart(s)
        s.note("核实载荷后发往西门",GATE)
        s.goto(BASE)
    elif s.code=="C03":
        s.note("车厢内纵向转位 · 中轴回装")
        s.put(0,(*s.pose[:2],L.CARTZ), math.pi/2)
    elif s.code=="C06":
        s.note("高位持续夹持 · 空车平移换泊",BAY2)
        s.goto(SECOND,suspended=True)
        load_cart(s)
        s.note("载货返回一号泊位")
        s.goto()
    else:
        s.place_on_tray()
        if s.code=="C04":
            s.note("测量称台接触力 · 60 g 分流")
            if s.measure_mass() > 60:
                s.note("超重留检 · 原位锁定")
                s.wait(.8)
            else:
                s.note("轻件放行 · 回装")
                s.take(0)
                load_cart(s)
        elif s.code=="C05":
            s.note("临时托盘留料 · 空车退出",GATE)
            s.goto(BASE)
            s.e["empty_return"] = [float(s.d.time),s.surf]
            s.note("停车区清空 · 重新取件",DOCK)
            s.ready=True
            s.take(0)
            s.note("降至低位托架")
            s.put(0,YARD)


def conveyor(s):
    if s.code in ("D01","D02","D05"):
        s.inbound()
        if s.code=="D05":
            s.note("B 台逆向取件",RIGHT)
            s.safe = not s.running and s.surf == 3
            s.take(1)
            s.place_on_tray(1)
            s.reverse_charge = True
            s.reverse()
            s.note("返修品已回到左端",LEFT)
            s.take(0)
            load_cart(s)
            return
        s.take(0)
        s.place_on_tray()
    else:
        s.note("检查预装载和驱动状态",LINE)
        s.loaded()
    s.press_key(0)
    if s.code=="D03":
        s.note("靠近固定光束 · 低速进位")
        while s.mm() < -.143 and s.d.time<10:
            s.wait(.01)
        s.press_key(1)
        s.note("停稳后垂直扫描工件",LEFT)
        s.e["scan"] = scan(s)
        s.press_key(0)
    if s.code=="D06":
        s.note("检测驱动状态与持续停滞")
        while not s.jammed and s.d.time<10:
            s.wait(.01)
        s.wait(.34)
        s.e["stall"] = [s.active,s.direction,float(s.d.qvel[19]),s.surf]
        s.press_key(1)
        s.note("确认停机 · 双臂退至安全边界", LINE)
        s.move(1,[.754,-.1,1.01,0.])
        s.move(0,[-.758,-.1,1.01,0.])
        s.wait(.3)
        s.e["withdraw"] = [s.d.body(arm+"_tool").xpos.copy() for arm in L.ARMS]
        return
    s.receive()
    if s.code in ("D02","D04"):
        s.note("右侧接取区已停稳",RIGHT)
        s.take(1)
        if s.code=="D04":
            colour=s.m.geom("sort_light").rgba
            sign=1 if colour[1]>colour[0] else -1
            s.e["sort_rgb"] = colour[:3].copy()
            s.note("识别绿灯 · 远区" if sign>0 else "识别橙灯 · 近区")
            s.put(1,(L.GOAL,.074*sign,L.Z))
        else:
            s.note("交付 B 台 · 核实盘内已清空")
            s.put(1,(L.GOAL,0.,L.Z))
            s.reverse()


def scan(s):
    # A vertical barcode reader ignores decorative geometry. Count successive
    # valid samples of the actual free body inside the parked scan zone.
    hit = np.zeros(1,dtype=np.int32)
    n=0
    for _ in range(255):
        s.tick()
        mj.mj_ray(s.m,s.d,np.array([-.116,0.,.765]),np.array([0.,0.,-1.]),
                  np.array([1,1,0,1,1,1],dtype=np.uint8),1,-1,hit)
        if (hit[0]>=0 and s.m.geom_bodyid[hit[0]]==s.m.body("payload").id and
                not s.running and abs(s.d.qvel[19])<.004 and s.surf==2):
            n+=1
    return dict(x=s.mm(),reads=n,speed=float(s.d.qvel[19]),drive=s.direction)


def run(code,seed):
    s=Cell(code,seed)
    (freight if code[0]=="C" else conveyor)(s)
    return s.finish()


def update(model,data,record,frame_idx,arrays):
    flags=arrays["flags"][frame_idx]
    for i in range(2):
        model.geom("lamp"+str(i)).rgba[:]=[.02,1,.18,1] if flags[3] else [1,.78,.01,1]
        model.geom("alert"+str(i)).rgba[:]=[1,.01,.005,1] if flags[8] else [.24,.04,.035,1]


def near(a,b,tol=.012):
    return np.linalg.norm(np.asarray(a)[:2]-np.asarray(b)[:2]) < tol


def judge(code, e):
    """Re-evaluate measured supports, ordered contacts and location tolerances."""
    if not e or not all(k in e for k in ("surface","grips","drives","initial_surface","errors")):
        return {"物理见证完整":False}
    q, yaw = e["position"], e["angles_deg"]
    route, sensor, keys = e["drives"],e["sensor_events"],e["keys"]
    grips = e["grips"]
    heavy = code=="C04" and e["mass_g"] > 60
    need = dict(C01=[(0,1)], C02=[(0,2)], C03=[(0,1)], C04=[(0,1)] if heavy else [(0,1),(0,2)],
                C05=[(0,1),(0,2)], C06=[(0,1)], D01=[(0,1)], D02=[(0,1),(1,2)],
                D03=[], D04=[(1,2)], D05=[(1,3),(0,2)], D06=[])[code]
    start = 3 if code=="D05" else 2 if code in ("C02","D03","D04","D06") else 1
    ok = {
        "正确的上料支撑":e["initial_surface"]==start,
        "无碰撞与联锁违规":not e["errors"] and e["clearance"]>=0,
        "末端停机且无残留驱动":abs(e["belt_speed"])<.004 and e["lamp_drive"]==0 and e["cart_speed"]<.005,
        "自由物稳定释放半秒":e["surface"] in (1,2,3) and e["stable_s"]>=.5 and e["upright"]>.995,
        "依次从指定表面抓取" if need else "禁止夹持取料":
            [(g["arm"],g["source"]) for g in grips]==need,
    }
    if need:
        ok["双指接触后离面提起"] = bool(grips) and all(
            g["contact_s"]>=.1 and g["held"] and not g["supported"] and g["height"]>.8 for g in grips)
    if TASKS[code]["agv"]:
        ok["西门调度、整车入框与停靠核验"] = bool(route) and (
            near(route[0]["start"], BASE) and near(route[0]["stop"], PARK) and
            route[0]["surface"]==start and e["margin"]>=0 and
            all(d["speed"]<.005 for d in route) and bool(grips) and route[0]["time"] < grips[0]["time"])
    if code.startswith("C"):
        target = BASE if code in ("C02","C05") else PARK
        ok["车辆到指定终点、无输送驱动"] = near(e["agv"],target) and not keys
        framed = e["surface"]==1 and near(q, e["agv"], .024)
        stored = e["surface"]==2 and near(q,[L.TRAY,0.],.021) and e["tray_held_s"]>=.5
        if code=="C01":
            ok["缓存台居中定向卸车"] = stored and abs(yaw)<3
        if code=="C02":
            ok["出站时载荷在车框内"] = (framed and len(route)==2 and route[1]["surface"]==1
                                         and bool(grips) and grips[0]["time"]<route[1]["time"])
        if code=="C03":
            ok["纵向回装误差三度以内"] = framed and abs(yaw-90.)<3
            ok["提起后质心未越出车厢"] = e["max_recentre_m"]<.07
        if code=="C04":
            ok["实测称重误差两克以内"] = e["scale_samples"]>=100 and abs(e["mass_g"]-e["mass_ref_g"])<2
            ok["重件留检、轻件回装"] = stored if heavy else framed
        if code=="C05":
            ok["缓存停稳后空车离场"] = (e.get("load_hold_s",0)>=.24 and len(route)==2 and
                                   route[1]["surface"]==2 and len(grips)==2 and
                                   grips[0]["time"]<route[1]["time"]<grips[1]["time"])
            ok["低位托架承重"] = e["surface"]==3 and near(q,YARD,.018) and abs(q[2]-YARD[2])<.06
        if code=="C06":
            ok["移泊中持续悬持"] = e["rack_clear_s"]>=1 and e["min_height"]>.73
            ok["二号泊位回装返站"] = (len(route)==3 and near(route[1]["stop"],SECOND) and
                                  route[1]["surface"]==0 and route[2]["surface"]==1 and framed)
    else:
        press, transitions = {
            "D02":([1,1,1,1],[1,0,-1,0]), "D03":([2,2,0,0],[1,0,1,0]),
            "D05":([0,0,1,1],[-1,0])}.get(code,([1,1,0,0],[1,0]))
        ok["实际触键次数与行程"] = e["press_counts"]==press and all(
            not n or depth>=4 for n,depth in zip(press,e["strokes_mm"],strict=True))
        ok["载盘稳定且按序换向"] = (e.get("load_hold_s",0)>=.24 and [k[1] for k in keys]==transitions
                               and all(a[0] < b[0] for a,b in zip(keys,keys[1:])))
        if code in ("D01","D02","D03","D04"):
            x,v,drive,surf=e["arrival"]
            ok["带料过窗、光学到站、停带"] = (
                e["optical"] and .253<x<.405 and abs(v)<.004 and drive==0 and surf==2
                and len(keys)>=2 and 0<sensor.get("through",0)<sensor.get("camera_seen",0)<keys[-1 if code=="D03" else 1][0])
        if code in ("D01","D03"):
            ok["交接区载盘稳定待取"] = (
                e["surface"]==2 and e["tray_held_s"]>=.5 and .253<e["tray"]<.405 and near(q,[e["tray"],0],.03))
        if code=="D02":
            ok["交付先于空盘回程"] = (e["surface"]==3 and e["b_held_s"]>=.5 and near(q,[L.GOAL,0],.02) and
                             abs(yaw)<3 and 0<sensor.get("placed",0)<sensor.get("return_start",0)
                             <sensor.get("empty_through",0)<sensor.get("return_stop",0))
        if code=="D03":
            s=e["scan"]
            ok["扫码区停车且光束命中半秒"] = (s["reads"]>=250 and not s["drive"] and abs(s["speed"])<.004
                and abs(s["x"]+.116)<.025 and len(keys)==4 and keys[2][0]-keys[1][0]>.5)
        if code=="D04":
            sign=1 if e["sort_rgb"][1]>e["sort_rgb"][0] else -1
            ok["按分流灯选择正确落区"] = e["surface"]==3 and near(q,[L.GOAL,sign*.074],.016)
        if code in ("D02","D05"):
            approach, home = e["home_approach"],e["home"]
            need_surface = 2 if code=="D05" else 3
            ok["回程接近开关与左端按停"] = (approach[0]<-.22 and approach[1]<-.04 and approach[2]==need_surface
                                      and abs(home[0]-L.TRAY)<.01 and abs(home[1])<.004 and
                                      not home[2] and home[3]==need_surface)
        if code=="D05":
            ok["返修品从右台经逆送装车"] = (
                e["surface"]==1 and near(q,PARK,.022) and len(keys)==2 and keys[0][2]>.253 and
                0<sensor.get("right_load",0)<sensor.get("return_start",0)
                <sensor.get("rework_through",0)<sensor.get("return_stop",0)<sensor.get("lift_rework",0))
        if code=="D06":
            alarm,drive,v,surf=e["stall"]
            left,right=e["withdraw"]
            ok["带电堵转后断驱动并隔离货物"] = (
                alarm=="jam" and drive==1 and abs(v)<.004 and surf==2 and e["surface"]==2 and
                e["tray"]<0 and 0<sensor.get("jam",0)<sensor.get("forward_stop",0))
            ok["双腕撤出输送区"] = left[0]<-.75 and right[0]>.75 and min(left[2],right[2])>1.1
    return {k:bool(v) for k,v in ok.items()}
