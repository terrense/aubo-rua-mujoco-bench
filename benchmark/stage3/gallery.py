"""Render referee-checked MuJoCo states, without hand-authored arm poses."""
import argparse
from pathlib import Path
import json
import os
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .run import DEST, load, pathof, digest, engine, episode, FAMILIES
from .parts import NAMES

SWATCHES=["#70eed2","#87bcfc","#ffc475","#93dced","#c09efa","#ffae87","#ddec86","#ffa0b8"]
BG, FG, FAINT, ACC = "#081823","#edf6ff","#9cbac9","#70eed2"


@lru_cache(None)
def font(size,b=True):
    return ImageFont.truetype(os.getenv("RUA_FONT","C:/Windows/Fonts/"+("msyhbd.ttc" if b else "msyh.ttc")),size)


def put(canvas,x,y,text,size,color=FG,b=True,anchor="lm"):
    ImageDraw.Draw(canvas).text((x,y),text,fill=color,font=font(size,b),anchor=anchor)


def view(m,d,target,dist,azimuth=95,elevation=-23,w=960,h=640):
    m.vis.global_.offwidth=max(w,m.vis.global_.offwidth)
    m.vis.global_.offheight=max(h,m.vis.global_.offheight)
    m.vis.quality.offsamples=4
    m.vis.quality.shadowsize=1024
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    cam.lookat[:]=target
    cam.distance=dist
    cam.azimuth=azimuth
    cam.elevation=elevation
    with mj.Renderer(m,h,w) as renderer:
        renderer.update_scene(d,camera=cam)
        return Image.fromarray(renderer.render())


def replay(cache,code,seed):
    i=(seed-1000)//10
    path=pathof(DEST,code,i,seed)
    r=load(path)
    f=cache/code/(path.name[:-8]+".npz")
    if f.is_file():
        with np.load(f,allow_pickle=False) as data:
            a=dict(data)
    else:
        rec,a=episode(code,i,seed)
        if rec!=r:
            raise ValueError((code,seed,"stale reference"))
        f.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(f,**a)
    if digest(a)!=r["trajectory_sha256"] or not r["passed"]:
        raise ValueError((code,seed,"not a qualified motion"))
    mod=engine(code)
    m=mod.model(code,i,seed)
    d=mj.MjData(m)
    def seek(when):
        ix=np.argmin(abs(a["time"]-when))
        d.time=a["time"][ix]
        d.qpos[:]=a["qpos"][ix]
        mj.mj_forward(m,d)
        if hasattr(mod,"update"):
            mod.update(m,d,r,ix,a)
    return r,m,d,seek


def held(cache,code,seed):
    r,m,d,seek=replay(cache,code,seed)
    item=r["assets"][0]
    # First stationary lift immediately before the transfer.
    grip=r["evidence"]["grips"][0]
    if grip["pads"]!=2 or grip["lift"]<.078 or grip["asset"]!=item:
        raise ValueError((code,seed))
    name=grip["item"]
    size=max(r["evidence"]["workpieces"][name]["span_m"])
    seek(r["events"][1 if code=="A01" else 2][0]+2.69)
    pos=d.body(name).xpos.copy()
    if pos[2]<.841:
        raise ValueError((item,pos))
    pads={m.geom("i10H_jaw"+str(j)+"_pad").id for j in range(2)}
    hits={int(g) for pair in d.contact.geom for g,h in [pair,pair[::-1]]
          if g in pads and m.geom_bodyid[h]==m.body(name).id}
    if hits!=pads:
        raise ValueError((item,"archived frame lacks opposing contact"))
    p=pos.copy()
    p[2]+=size*.095
    img=view(m,d,p,max(.129,size*1.34),107,-27,480,352)
    img.save(cache/(item+".png"))


# Camera cuts are absolute simulation seconds or negative fractions of elapsed time.
DEMO={
    "A01":(1000,2.94,[-.44,0,.843,.47,113,-27]),
    "B01":(1000,8.84,[-.055,.02,.955,1.94,97,-23]),
    "C04":(1000,15.26,[-.55,-.085,.69,2.04,61,-28]),
    "D02":(1000,25.,[0.,-.09,.858,2.75,79,-21]),
    "E02":(1000,4.95,[-.35,.01,.897,1.26,111,-29]),
    "F01":(1000,6.32,[.01,0,.88,1.89,76,-24]),
    "G03":(1000,-.53,[-.29,.0,.794,.73,109,-33]),
    "H06":(1000,2.48,[0,0,.799,1.55,105,-25]),
}


def demos(cache):
    for code,(seed,t,v) in DEMO.items():
        r,m,d,seek=replay(cache,code,seed)
        seek(t if t>=0 else r["t0"]-r["duration_s"]*t)
        print(code,d.time,r["events"][:6],flush=True)
        img=view(m,d,v[:3],*v[3:],w=1200,h=780)
        img.save(cache/(code+".png"))
        if code=="B01":
            print(d.body("payload").xpos,r["evidence"].get("events"),flush=True)
            view(m,d,d.body("payload").xpos+[0,0,.021],.408,102,-34,1200,780).save(cache/"joint.png")
    grid=Image.new("RGB",(4*384,500),BG)
    for i,c in enumerate(DEMO):
        grid.paste(Image.open(cache/(c+".png")).resize((384,250)),((i%4)*384,(i//4)*250))
    grid.save(cache/"test.jpg",quality=92)

def compose(cache):
    from PIL import ImageOps

    def photo(name,width,height):
        return ImageOps.fit(Image.open(cache/(name+".png")).convert("RGB"),(width,height),
                            method=Image.Resampling.LANCZOS)

    def save(img,key):
        img.save(DEST/(key+".jpg"),quality=94,subsampling=0,optimize=True)
        img.thumbnail((1110,920))
        img.save(cache/(key+"-thumb.jpg"),quality=93)

    # The panels are solely rendered simulation frames. Graphics stay outside
    # the contact area, so a thumbnail never hides the physical grasp.
    hero=Image.new("RGB",(1920,906),BG)
    hero.paste(photo("B01",988,614),(932,0))
    d=ImageDraw.Draw(hero)
    for j,c in enumerate([ACC,"#439bd4","#fbad60"]):
        x=57+j*28
        d.polygon([(x,74),(x+12,46),(x+30,46),(x+18,74)],fill=c)
    put(hero,167,59,"MUJOCO    /    INDUSTRIAL ROBOTICS",25,ACC)
    put(hero,49,164,"RUA-FactoryBench",87)
    put(hero,57,266,"工业协作操作、故障恢复与实时决策评测",39,FG,False)
    put(hero,58,342,"AUBO   i10H   +   i5H         /         RULE-BASED QUALIFICATION",22,FAINT)
    d.line([58,401,866,401],fill="#365262",width=2)
    for x,n,tag in [(55,"48","工艺任务"),(301,"100","直接抓取物体"),(579,"2,400","基础初态")]:
        put(hero,x,473,n,66,ACC)
        put(hero,x+2,548,tag,29,FG,False)
    d.rectangle([960,533,1352,588],fill=BG)
    put(hero,982,560,"B01     /     麦克风空中交接",26,FG)
    selected=["001","018","040","020","035","093"]
    for i,num in enumerate(selected):
        x=i*321
        name=next(n for n in NAMES if n[:3]==num)
        hero.paste(photo(name,315,232),(x,620))
        put(hero,x+13,877,name.replace("_","    ").upper(),21,FAINT)
    save(hero,"rua-factorybench")

    # All eight families are from seed 1000. Include the exact time in the label.
    sheet=Image.new("RGB",(2400,944),BG)
    for i,(code,(seed,t,v)) in enumerate(DEMO.items()):
        x=6+600*(i%4)
        y=6+472*(i//4)
        sheet.paste(photo(code,588,382),(x,y))
        put(sheet,x+8,y+421,code,33,SWATCHES[i])
        put(sheet,x+97,y+421,engine(code).TASKS[code]["title"],30)
        r=load(pathof(DEST,code,0,seed))
        sec=t if t>=0 else r["t0"]-r["duration_s"]*t
        put(sheet,x+573,y+421,f"{sec:.2f} s",22,FAINT,False,"rm")
    save(sheet,"scenes")
    split=Image.new("RGB",(2000,733),BG)
    for i,name in enumerate(("B01","joint")):
        split.paste(photo(name,990,640),(5+i*1000,5))
    put(split,33,688,"B01   /   i10H + i5H      •      018_microphone",33,ACC)
    put(split,1967,688,"L0      /      SEED  1000      /      8.84 s",31,FG,True,"rm")
    save(split,"handover")

    atlas=Image.new("RGB",(3400,3120),BG)
    put(atlas,21,77,"RUA-FactoryBench     /     DIRECT GRASPS",56)
    put(atlas,3375,77,"100  OBJECTS       •       A01   +   H02       /       MUJOCO",36,ACC,True,"rm")
    for i,name in enumerate(NAMES):
        x,y=7+(i%10)*340,151+(i//10)*296
        atlas.paste(photo(name,326,239),(x,y))
        code=("A01","H02")[i%2]
        title=name.replace("_","  ",1)
        n=24
        while font(n).getlength(title)>311:
            n-=1
        put(atlas,x+5,y+264,title,n,ACC if code=="A01" else "#99cfff")
    save(atlas,"objects")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--objects",action="store_true")
    p.add_argument("--demos",action="store_true")
    p.add_argument("--compose",action="store_true")
    a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    if a.demos:
        demos(a.cache)
    if a.objects:
        for s in range(1000,1050):
            for co in ("A01","H02"):
                held(a.cache,co,s)
            print(s,flush=True)
    if a.compose:
        compose(a.cache)
