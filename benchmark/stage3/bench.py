"""Direct tool/contact tasks on a configurable AUBO workbench and inspection stand."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..duopilot.station import _xml, cell as L, DT, vec
from .parts import assignment, install

DATA = {
    "A01": ("邻件保护拣选", "从两件蓝色库存中取走橙色零件，邻件保持原位。"),
    "A02": ("双基准靠挡找正", "用闭合指爪沿两条正交轴推料，靠齐直角基准，不得夹起。"),
    "A03": ("拆垛取底件", "先把顶件放到暂存区，再取出被压住的底件。"),
    "A04": ("双手同步解锁", "两臂在 40 ms 内压下两侧开关，共同保持至少 350 ms 后释放。"),
    "A05": ("长条转向入列", "将横放型材转向，沿窄框长轴摆正，勿越出边框。"),
    "A06": ("移开滑盖取料", "先沿导轨推开挡盖，再取出下方的零件。"),
    "H01": ("夹爪测宽分流", "两指夹持测宽，合格件进绿区，超宽件进红区。"),
    "H02": ("差重剔料", "比较两个独立称台的支撑力，只取走较轻的欠料件。"),
    "H03": ("侧标读码", "悬持工件转向读头，读取侧面标识后按码分流。"),
    "H04": ("按键回弹筛查", "依次压测两枚弹簧开关，找出同程指令下行程较小的硬键，检查回弹。"),
    "H05": ("凸销补压", "从三个定位销中找出两枚高销，压至齐平，禁止碰触原合格销。"),
    "H06": ("双端拉伸复检", "双臂将两只弹性滑块向外同步张开至规定跨距，保持后退出，验证回位。"),
}
TASKS = {k: dict(title=t, goal=g, arms="i10H + i5H" if k in ("A04", "H06") else "i10H",
                 agv=False) for k, (t, g) in DATA.items()}
ORANGE, BLUE, GREEN, RED = ".99 .46 .10 1", ".10 .51 .88 1", ".06 .67 .48 1", ".89 .21 .21 1"
METAL, DARK, SILVER = ".31 .39 .45 1", ".09 .16 .23 1", ".74 .81 .84 1"
Z, H = .70, .022
OUT, ALT = (-.136, -.135), (-.136, .117)


def layout(k, seed):
    rng = np.random.default_rng([seed, ord(k[0]), int(k[-1])])
    shift = rng.uniform(-.021, .021)
    x, y = -.45 + shift, rng.uniform(-.036, .036)
    a = rng.uniform(-.18, .18)
    side = int(np.random.default_rng([seed, 1]).integers(2))
    return dict(x=x, y=y, yaw_rad=a, side=side, offset=shift, span=rng.uniform(.042, .056))


OFFSETS = ((0.,0.),(-.048,.021),(.041,-.022),(.056,.032),(-.024,-.027))


def transform(layout,seed):
    if not (0<=layout<5 and 1000+10*layout<=seed<1010+10*layout):
        raise ValueError((layout,seed))
    return np.array([*OFFSETS[layout],0.])


def model(k, index, seed):
    shift=transform(index,seed)
    cfg = layout(k, seed)
    x, y, a, bit, offset, span = cfg.values()
    items=assignment(k,seed,bit)
    root, assets, old = _xml()
    w = root.find("worldbody")
    w.remove(old)
    for geom in list(w.findall("geom")):
        if geom.get("name") != "floor":
            w.remove(geom)
    # Leave the second arm parked on a visibly separate base for one-arm recipes.
    def block(name, xyz, size, color, body=w, **kw):
        return L.box(body, xyz, size, color, name=name, contype=1, conaffinity=7, **kw)

    def decor(xyz, size, color, body=w):
        g = L.decor(body, xyz, size, color)
        g.set("mass", "0")

    for bx, by, bz in L.BASE:
        decor([bx,by,bz/2],[.121,.121,bz/2-.01], METAL)
        decor([bx,by,bz-.009],[.148,.148,.009], DARK)
        decor([bx,by,.012],[.152,.152,.012], DARK)
    first = len(w)
    qc = k[0] == "H"
    block("bench", [-.055,0,Z-.022], [.666,.275,.022], ".43 .54 .62 1" if qc else ".70 .75 .75 1")
    decor([-.055,0,.64],[.66,.271,.018],DARK)
    decor([-.055,-.276,.677],[.652,.002,.009], GREEN if qc else BLUE)
    for xx in (-.65,.54):
        for yy in (-.21,.21):
            decor([xx,yy,.315],[.027,.027,.315], METAL)
            decor([xx,yy,.014],[.049,.049,.014], DARK)
    if qc:
        for j in range(14):
            decor([-.68+j*.042,-.255,Z+.00025],[.001,.008 if j%5 else .017,.00025],SILVER)
        for xx in (-.672,.56):
            decor([xx,.235,.861],[.014,.014,.16],DARK)
            decor([xx,.235,1.036],[.015,.015,.015],GREEN)

    def patch(pt, color, sx=.094, sy=.079):
        u, v = pt
        for s in (-1,1):
            decor([u+sx*s,v,Z+.0005],[.002,sy,.0005],color)
            decor([u,v+sy*s,Z+.0005],[sx,.002,.0005],color)

    def part(name, px, py, color=ORANGE, width=.046, length=.085, z=Z+H+.00025, angle=0., mass=.105):
        if name in items:
            z += items[name]["span_m"][2]/2-H
        b = L.elem(w,"body",name=name,pos=[px,py,z],euler=[0,0,angle])
        L.elem(b,"freejoint",name=name+"_free")
        if name in items:
            install(assets,b,name,items[name],color)
            return b
        block(name,[0,0,0],[length/2,width/2,H],color,b,mass=mass)
        decor([length*.32,0,H+.0001],[.004,width*.42,.0001],DARK,b)
        return b

    def slide(name, xyz, half, color, axis, limits, spring=0, damp=5., friction=0., mass=.075):
        b=L.elem(w,"body",name=name,pos=xyz)
        L.elem(b,"joint",name=name,type="slide",axis=axis,range=limits,
               stiffness=spring,damping=damp,frictionloss=friction)
        block(name,[0,0,0],half,color,b,mass=mass)
        return b

    if k == "A01":
        part("part",x,y,angle=a)
        for n in (-1,1):
            part("neighbor"+str(n),x+n*.151,y-.02*n,BLUE,angle=-a)
        patch(OUT,GREEN)
    elif k == "A02":
        part("part",x,y,length=.074)
        block("fence",[-.175,.045,Z+.014],[.006,.143,.014],DARK)
        block("fence_y",[-.256,.145,Z+.014],[.074,.006,.014],DARK)
        decor([-.175,.045,Z+.029],[.006,.143,.001],ORANGE)
    elif k == "A03":
        part("bottom",x,y,width=.076,length=.147,angle=a)
        part("top",x,y,BLUE,z=Z+3*H+.00055,angle=a)
        patch(OUT,GREEN)
        patch(ALT,BLUE)
    elif k in ("A04","H04"):
        for j, u in enumerate((-.34+offset,.274+offset) if not qc else (-.52+offset,-.249+offset)):
            name="switch"+str(j)
            block("frame"+str(j),[u,y,Z+.017],[.067,.058,.017],DARK)
            stiff = (5000 if bit==j else 520) if qc else 880
            slide(name,[u,y,Z+.068],[.038,.038,.011],ORANGE if qc else (BLUE,GREEN)[j],
                  [0,0,-1],[0,.021],stiff,9)
    elif k == "A05":
        part("part",x,y,length=.158,width=.035,angle=a)
        patch((-.149,-.02),GREEN,.033,.095)
    elif k == "A06":
        part("part",x,y,angle=a)
        for j in (-1,1):
            block("rail"+str(j),[x+.09,y+j*.103,Z+.038],[.205,.006,.038],METAL)
        b=slide("cover",[x,y,Z+.078],[.098,.094,.008],BLUE,[1,0,0],[0,.2],friction=1.6)
        block("tab",[-.072,0,.024],[.012,.038,.018],DARK,b,mass=.03)
        patch((-.389,-.216),GREEN,sy=.053)
    elif k == "H01":
        part("part",x,y,width=.041+.022*bit,angle=a)
        patch(OUT,GREEN)
        patch(ALT,RED)
    elif k == "H02":
        for j in range(2):
            u=x+(j-.5)*.222
            block("scale"+str(j),[u,y,Z+.012],[.078,.077,.012],DARK)
            part("load"+str(j),u,y,BLUE,z=Z+.024+H+.0003,angle=a,mass=.078 if bit==j else .151)
        patch(OUT,RED)
    elif k == "H03":
        b=part("part",x,y,angle=a)
        length,width,height=items["part"]["span_m"]
        L.box(b,[length/2+.0001,0,0],[.0002,.013,min(.012,height*.35)],(GREEN,RED)[bit],name="tag",mass=0,contype=0,conaffinity=0)
        block("reader",[-.357,-.231,Z+.073],[.05,.026,.073],DARK)
        decor([-.357,-.203,Z+.124],[.032,.002,.01],".01 .94 .88 1")
        patch(OUT,GREEN)
        patch(ALT,RED)
    elif k == "H05":
        for j in range(3):
            u=x+(j-1)*.137
            block("sleeve"+str(j),[u,y,Z+.022],[.053,.057,.022],METAL)
            dist=.002 if j==seed%3 else .022+abs(a)*.022
            slide("pin"+str(j),[u,y,Z+.052+dist],[.024,.024,.008],ORANGE,[0,0,-1],[0,dist],friction=2.2)
    elif k == "H06":
        for j,s in enumerate((-1,1)):
            u=s*.247+offset
            block("runner"+str(j),[u+s*.026,y,Z+.018],[.134,.077,.018],DARK)
            slide("shoe"+str(j),[u,y,Z+.078],[.022,.042,.034],(BLUE,ORANGE)[j],
                  [s,0,0],[0,.070],120,4)
        decor([offset,y,Z+.014],[.184,.009,.014],METAL)
    if k=="A02":
        # Low-friction fixturing nest so that the datum slide translates
        # without rocking when the jaws push on its side.
        w.find("geom[@name='bench']").attrib.update(priority="2",friction=".24 .002 .0001")
        for n in ("fence","fence_y"):
            w.find("geom[@name='"+n+"']").attrib.update(priority="1",friction=".25 .001 .0001")
    # Relocate the physical bench, its fixed equipment and initial free bodies
    # relative to the two fixed bases. Control and measurements use bench frame.
    for node in list(w)[first:]:
        node.set("pos",vec(np.fromstring(node.get("pos","0 0 0"),sep=" ")+shift))
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

class Bench:
    def __init__(self, k, index, seed):
        self.k = k
        self.seed = seed
        self.cfg = layout(k, seed)
        self.shift=transform(index,seed)
        self.items=assignment(k,seed,self.cfg["side"])
        m = self.m = model(k,index,seed)
        d = self.d = mj.MjData(m)
        self.events, self.frames, self.metrics = [], [], {}
        self.p=np.array([[-.41,-.05,.944,0,L.OPEN],[.307,-.035,.943,0,L.OPEN]])
        if k in ("A04","H04","H05","H06"):
            rng = np.random.default_rng([seed, int(k[-1]), 715])
            active = 2 if "i5H" in TASKS[k]["arms"] else 1
            self.p[:active,:3] += rng.uniform([-.026,-.032,-.023],[.026,.032,.023], (active,3))
        self.home = self.p.copy()
        self.q=np.concatenate([np.r_[L.ik(i,p[:3]+self.shift),p[4],p[4]] for i,p in enumerate(self.p)])
        self.kv=-m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]
        d.qpos[:16]=self.q
        d.ctrl[:]=self.q
        mj.mj_forward(m,d)
        self.strokes = {}
        self.gates = {}
        self.marks = {}
        self.sensors = []
        self.contacts = set()
        self.grips = []
        self.pads = {m.geom(a+"_jaw"+str(n)+"_pad").id for a in L.ARMS for n in range(2)}
        self.index = {m.geom(i).id:m.geom(i).name.split("_slice")[0] for i in range(m.ngeom)}
        self.start = d.qpos.copy()
        self.frame()
        self.stage("工位复位与测量")
        self.wait(.28)

    def stage(self,text):
        self.events.append([round(self.d.time,4), text])

    def frame(self):
        self.frames.append((self.d.time,self.d.qpos.copy(),self.d.ctrl.copy()))

    def tick(self,u):
        d=self.d
        d.ctrl[:]=u
        mj.mj_step(self.m,d)
        if round(d.time/DT)%10 == 0:
            self.frame()
        for g,h in d.contact.geom:
            if h in self.pads:
                g,h=h,g
            if g in self.pads:
                self.contacts.add(self.index[h])
        if self.k in ("A04","H04","H05","H06","A06"):
            self.sensors.append(d.qpos[16:].copy())

    def move(self,t=.60,**changes):
        n=round(t/DT)
        alpha=(np.arange(1,n+1)/n)[:,None]
        alpha=alpha**3*(10-15*alpha+6*alpha*alpha)
        cmd=np.tile(self.q,(n,1))
        for which, args in changes.items():
            i=int(which=="r")
            old=self.p[i].copy()
            new=self.p[i]
            for j,val in enumerate(args):
                if val is not None:
                    new[j]=val
            path=old+(new-old)*alpha
            q=L.ik(i,path[:,:3]+self.shift,path[:,3])
            start=8*i
            bounds=self.m.jnt_range[start:start+6]
            if ((q<bounds[:,0])|(q>bounds[:,1])).any():
                raise ValueError("joint limit")
            cmd[:,start:start+6]=q
            cmd[:,start+6:start+8]=path[:,4,None]
        v=np.diff(cmd,axis=0,prepend=self.q[None,:])/DT
        self.q=cmd[-1].copy()
        for u in cmd+v*self.kv:
            self.tick(u)

    def wait(self,t):
        self.move(t)

    def pose(self,n):
        return self.d.body(n).xpos.copy()-self.shift

    def yaw(self,n):
        b=self.d.body(n).xmat
        return math.atan2(b[3],b[0])

    def grip(self,n,blind=False):
        m,d=self.m,self.d
        x,y,z=self.pose(n)
        a=self.yaw(n)
        floor=z
        if n in self.items:
            dx,dy,dz=self.items[n]["grip_m"]
            x+=math.cos(a)*dx-math.sin(a)*dy
            y+=math.sin(a)*dx+math.cos(a)*dy
            z+=dz+.009
            if n=="top":
                # Do not catch the stock below an uneven upper face.
                z=max(z,Z+2*H+.008+.009)
        self.move(.72,l=[x,y,.88,a,L.OPEN])
        self.move(.63,l=[x,y,z-.009,a])
        self.wait(.056)
        if blind:
            # Seek first contact in small increments without consulting
            # nominal part width. Apply preload relative to observed contact.
            for gap in np.arange(.044,.006,-.002):
                self.move(.032,l=[None,None,None,None,gap])
                if any((g in self.pads and self.index[h]==n) or
                       (h in self.pads and self.index[g]==n) for g,h in d.contact.geom):
                    break
            self.move(.16,l=[None,None,None,None,max(.005,gap-.003)])
        else:
            self.move(.34,l=[None,None,None,None,m.geom(n).size[1]+.0005])
        self.wait(.15)
        self.move(.7,l=[None,None,.881])
        self.wait(.10)
        touched=set()
        for g,h in self.d.contact.geom:
            if h in self.pads:
                g,h=h,g
            if g in self.pads and self.index[h]==n:
                touched.add(int(g))
        self.grips.append(dict(item=n,asset=self.items.get(n,{}).get("id"),
                               pads=len(touched), lift=float(self.pose(n)[2]-floor)))
        return float(d.qpos[6]+d.qpos[7]-2*L.FINGER)

    def put(self,n,at,angle=0):
        self.move(.86,l=[*at,.877,angle])
        self.wait(.06)
        offset=self.p[0,:3]-self.pose(n)
        h=self.items[n]["span_m"][2]/2 if n in self.items else H
        target=np.array([*at,Z+h+.0014])+offset
        self.move(.72,l=[*target, self.p[0,3]+angle-self.yaw(n)])
        self.wait(.076)
        self.move(.29,l=[None,None,None,None,L.OPEN])
        self.move(.53,l=[None,None,.89])
        self.wait(.12)

    def program(self):
        k, seed, e = self.k, self.seed, self.metrics
        x,y,a,bit,offset,span=self.cfg.values()
        if k=="A01":
            others=["neighbor-1","neighbor1"]
            before=[self.pose(n) for n in others]
            self.stage("识别橙件，避开两侧库存")
            self.grip("part")
            self.stage("取出指定件并移交绿区")
            self.put("part",OUT)
            e["displacement"]=max(np.linalg.norm(self.pose(n)-p) for n,p in zip(others,before))
            e["neighbors_touched"]=bool(set(others)&self.contacts)
        elif k=="A02":
            self.stage("合拢指爪，抵住工件左端")
            self.move(.68,l=[x-.086,y,Z+.012,0,.006])
            self.stage("沿台面推至机械挡块")
            self.move(1.80,l=[-.26735,y,Z+.012])
            self.wait(.15)
            self.move(.23,l=[-.296,y,Z+.012])
            self.move(.44,l=[-.352,y,.835])
            e["first_gap"]=abs(-.181-(self.pose("part")[0]+.037))
            self.stage("换侧沿基准边推至第二挡块")
            self.move(.53,l=[-.218,y-.073,.833])
            self.move(.40,l=[-.218,y-.073,Z+.012])
            self.move(1.66,l=[-.218,.139-.046-.0113,Z+.012])
            self.wait(.126)
            self.move(.23,l=[-.218,.054,Z+.012])
            self.move(.50,l=[-.218,.036,.828])
            e["second_gap"]=abs(self.pose("part")[1]+.023-.139)
            e["gap"]=abs(-.181-(self.pose("part")[0]+.037))
            e["lift"]=float(max(q[-5] for _,q,u in self.frames)-Z-H)
        elif k=="A03":
            self.stage("移除顶件，暂存至蓝区")
            base=self.pose("bottom")
            self.grip("top")
            e["under_lift_m"]=float(self.pose("bottom")[2]-base[2])
            self.put("top",ALT)
            e["clear_before_pick"]=np.linalg.norm(self.pose("top")[:2]-ALT)
            e["under_shift_m"]=np.linalg.norm(self.pose("bottom")-base)
            e["top_staged"]=any({self.index[g],self.index[h]}=={"top","bench"} for g,h in self.d.contact.geom)
            self.stage("解遮挡后取底件")
            self.grip("bottom")
            self.put("bottom",OUT)
        elif k=="A04":
            uv=[-.34+offset,.274+offset]
            self.stage("两臂闭爪，分别对准启动键")
            self.move(.73,l=[uv[0],y,.83,0,.006],r=[uv[1],y,.83,0,.006])
            self.stage("同时下压并保持解锁")
            self.move(.50,l=[None,None,.763],r=[None,None,.763])
            self.wait(.458)
            self.stage("同步释放，核实回弹")
            self.move(.45,l=[None,None,.88],r=[None,None,.88])
            periods=np.array(self.sensors)>.010
            e["overlap_s"]=np.all(periods,axis=1).sum()*DT
            e["skew_s"]=abs(np.argmax(periods[:,0])-np.argmax(periods[:,1]))*DT
        elif k=="A05":
            self.stage("夹持长条，识别长轴")
            self.grip("part")
            self.stage("旋转九十度，对齐窄框")
            self.put("part",(-.149,-.02),math.pi/2)
            e["yaw_error"]=abs(self.yaw("part")-math.pi/2)
        elif k=="A06":
            self.stage("接近滑盖推柄")
            self.move(.75,l=[x-.125,y,.797,0,.006])
            self.stage("开盖并清空抓取通道")
            self.move(1.20,l=[x+.098,y,.797])
            self.move(.44,l=[None,None,.89])
            e["open_before"]=self.d.joint("cover").qpos[0].copy()
            self.stage("伸入盖下区域取件")
            self.grip("part")
            self.put("part",(-.389,-.216))
        elif k=="H01":
            self.stage("合爪量测工件实际宽度")
            read=self.grip("part",True)
            e.update(read_m=read,nominal_m=2*self.m.geom("part").size[1],reject=read>.052)
            self.move(.23,l=[None,None,None,None,read/2+.0005])
            self.stage("判为超宽，隔离至红区" if e["reject"] else "宽度合格，放行至绿区")
            self.put("part",ALT if e["reject"] else OUT)
        elif k=="H02":
            self.stage("对比独立称台支撑力")
            self.wait(.4)
            force=np.zeros(2)
            for j,(g,h) in enumerate(self.d.contact.geom):
                for pos in range(2):
                    if {self.index[g],self.index[h]}=={"scale"+str(pos),"load"+str(pos)}:
                        f=np.zeros(6)
                        mj.mj_contactForce(self.m,self.d,j,f)
                        force[pos]+=f[0]
            e.update(support_N=force,light=int(np.argmin(force)),true_light=bit)
            keep="load"+str(1-bit)
            initial=self.pose(keep)
            self.stage("取出欠重件，保留合格件")
            n="load"+str(e["light"])
            self.grip(n)
            self.put(n,OUT)
            e["kept_delta"]=np.linalg.norm(self.pose(keep)-initial)
        elif k=="H03":
            self.stage("将侧标翻转至固定读头")
            self.grip("part")
            desc=self.items["part"]
            dx,dy,dz=desc["grip_m"]
            # Rotate around the grasp and align the marked end, not the centre
            # of a constant-size reference brick, with the fixed scan beam.
            y_scan=-.1336+desc["span_m"][0]/2+.0001
            self.move(1.28,l=[-.357+dy,y_scan-dx,.824+dz,-math.pi/2])
            self.wait(.26)
            e["scan_alignment"]=-self.d.body("part").xmat[3]
            tag=self.m.geom("tag").id
            e["scan_error"]=np.linalg.norm(self.d.geom_xpos[tag]-self.shift-[-.357,-.1336,.824])
            red=bool(self.m.geom_rgba[tag,0]>.5)
            e.update(red=red,expected=bool(bit))
            self.stage("读取红标，转至复检区" if red else "读取绿标，转至放行区")
            self.put("part",ALT if red else OUT)
        elif k=="H04":
            for j,u in enumerate([-.52+offset,-.249+offset]):
                self.stage("单独压测第"+str(j+1)+"枚弹簧键")
                self.move(.73,l=[u,y,.86,0,.006])
                self.move(.62,l=[u,y,.763])
                self.wait(.22)
                self.move(.50,l=[u,y,.86])
            e["travel_m"]=np.max(self.sensors,axis=0)
            e["hard"]=int(np.argmin(e["travel_m"]))
            e["expected"]=bit
            self.stage("核对两键行程差和回弹")
        elif k=="H05":
            heights=[self.pose("pin"+str(j))[2] for j in range(3)]
            e["inspection"]=heights
            for j,h in enumerate(heights):
                if h>Z+.060:
                    self.stage(f"补压第{j+1}号高销")
                    self.move(.66,l=[x+(j-1)*.137,y,.836,0,.006])
                    self.move(.49,l=[None,None,Z+.063])
                    self.wait(.13)
                    self.move(.40,l=[None,None,.83])
            self.stage("复查三个定位销齐平度")
            e["z"]=[self.pose("pin"+str(j))[2] for j in range(3)]
            e["untouched"]="pin"+str(seed%3)
        elif k=="H06":
            left,right=-.247+offset,.247+offset
            self.stage("双指从内侧接近弹性试块")
            self.move(.70,l=[left+.070,y,.88,0,.006],r=[right-.070,y,.88,0,.006])
            self.move(.53,l=[None,None,.767],r=[None,None,.767])
            self.stage("向两侧同步加载并保持")
            self.move(.75,l=[left+.034-span,y,.767],r=[right-.034+span,y,.767])
            self.wait(.43)
            e.update(target=span,hold_s=float(np.all(np.abs(np.array(self.sensors)-span)<.005,axis=1).sum()*DT))
            self.stage("撤载后检查两端残余位移")
            self.move(.63,l=[left+.085,y,.767],r=[right-.085,y,.767])
            self.move(.55,l=[None,None,.87],r=[None,None,.87])
        self.wait(.5)
        e.update(contacts=sorted(self.contacts), grips=self.grips, workpieces=self.items)
        if k in ("A04","H04","H06"):
            e["residual"]=self.d.qpos[16:].copy()
        parts=[self.m.body(i).name for i in range(self.m.nbody)
               if self.m.body_jntnum[i] and self.m.jnt_type[self.m.body_jntadr[i]]==0]
        e["final"]={n:self.pose(n) for n in parts}
        if self.items:
            # The stable pose of e.g. a tapered bell can differ from its
            # loading pose. Measure the actual lowest corner in world Z.
            e["support"]={}
            m,d=self.m,self.d
            for name in self.items:
                ids=[g for g,v in self.index.items() if v==name]
                gaps=[d.geom_xpos[g,2]-abs(d.geom_xmat[g,6:])@m.geom_size[g]-Z for g in ids]
                support=any({self.index[g],self.index[h]}=={"bench",name} for g,h in d.contact.geom)
                e["support"][name]=dict(bottom_gap_m=min(gaps),on_bench=support)
        e["max_speed"]=max((np.linalg.norm(self.d.joint(n+"_free").qvel) for n in parts),default=0.)
        if self.frames[-1][0] < self.d.time-1e-6:
            self.frame()
        t,q,u=map(np.asarray,zip(*self.frames))
        both="i5H" in TASKS[k]["arms"]
        cam=[-.05,-.02,.87,2.10,92,-27] if both else [-.37,.006,.854,1.50,82,-33]
        keys = {"H06": ["offset","y","span"], "A04":["offset","y"], "H04":["offset","y","side"], "H05":["x","y"], "A02":["x","y"]}.get(k,["x","y","yaw_rad"]+(["side"] if k in ("H01","H02","H03") else []))
        initial = {field:self.cfg[field] for field in keys}
        if k in ("A04","H04","H05","H06"):
            initial["start_tcp_m"]=self.home[:,:3]
        if k == "H05":
            initial["heights"]=e["inspection"]
        return dict(initial=initial, events=self.events, evidence=e,camera=cam,
                    layout_spec=dict(bench_translation_m=self.shift),assets=[d["id"] for d in self.items.values()],
                    time=t,qpos=q,ctrl=u)


def run(code,layout,seed):
    return Bench(code,layout,seed).program()

def judge(k, e):
    def near(n,xy):
        p=e["final"][n]
        if n in e["workpieces"]:
            contact=e["support"][n]
            stable=contact["on_bench"] and abs(contact["bottom_gap_m"])<.004
        else:
            stable=abs(p[2]-Z-H)<.004
        return bool(np.linalg.norm(np.array(p[:2])-xy)<.013 and stable)

    hit=set(e["contacts"])
    g=e["grips"]
    checks={"工件静止":e["max_speed"]<.04}
    if e["final"] and k!="A02":
        checks["双指持物离台"]=bool(g) and all(i["pads"]==2 and i["lift"]>.078 for i in g)
    if k=="A01":
        checks.update(目标交付=near("part",OUT), 邻件未动=e["displacement"]<.002 and not e["neighbors_touched"])
    elif k=="A02":
        checks.update(推料接触="part" in hit, 全程不抬起=e["lift"]<.003, 依次靠齐双基准=max(e["first_gap"],e["second_gap"],e["gap"])<.002)
    elif k=="A03":
        checks.update(底件未被连带夹起=e["top_staged"] and abs(e["under_lift_m"])<.002 and e["under_shift_m"]<.002,
                      先移走顶件=e["clear_before_pick"]<.012 and [p["item"] for p in g]==["top","bottom"],
                      双区落位=near("top",ALT) and near("bottom",OUT))
    elif k in ("A04","H04"):
        checks.update(确实触键={"switch0","switch1"}<=hit, 弹簧复位=max(map(abs,e["residual"]))<.002)
        if k=="A04":
            checks.update(同压时长=e["overlap_s"]>=.35, 同步偏差=e["skew_s"]<=.04)
        else:
            t=e["travel_m"]
            checks.update(行程区分=min(t)>.0009 and abs(t[0]-t[1])>.001, 识别硬键=e["hard"]==e["expected"])
    elif k=="A05":
        checks.update(窄框对中=near("part",(-.149,-.02)), 角度合格=e["yaw_error"]<.045)
    elif k=="A06":
        checks.update(先开盖=e["open_before"]>.161 and "tab" in hit, 盖下取出=near("part",(-.389,-.216)))
    elif k=="H01":
        checks.update(宽度准确=abs(e["read_m"]-e["nominal_m"])<.003,
                      尺寸分流=near("part",ALT if e["nominal_m"]>.052 else OUT))
    elif k=="H02":
        f=e["support_N"]
        checks.update(有效差重=min(f)>.5 and abs(f[0]-f[1])>.4, 欠料剔除=near("load"+str(e["true_light"]),OUT),
                      合格件保留=e["kept_delta"]<.002)
    elif k=="H03":
        checks.update(标签朝向=e["scan_alignment"]>.997, 读头距离=e["scan_error"]<.012,
                      读码分流=e["red"]==e["expected"] and near("part",ALT if e["expected"] else OUT))
    elif k=="H05":
        need={"pin"+str(i) for i,h in enumerate(e["inspection"]) if h>Z+.06}
        checks.update(仅补高销=len(need)==2 and need<=hit and e["untouched"] not in hit,
                      全部齐平=max(abs(h-Z-.054) for h in e["z"])<.004)
    elif k=="H06":
        checks.update(两端接触={"shoe0","shoe1"}<=hit, 保持跨距=e["hold_s"]>=.34,
                      撤载回位=max(map(abs,e["residual"]))<.002)
    if not e["final"]:
        del checks["工件静止"]
    return checks
