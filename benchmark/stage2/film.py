"""Record the complete, uninterrupted seed-11 motion at simulation speed."""
import argparse
import bisect
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from .run import CODES, DEST, engine, load, record_path, digest
from ..workshop.film import free, font

EXE = imageio_ffmpeg.get_ffmpeg_exe()
W,H,FPS = 1600,900,15
WHITE,DIM,TEAL,GOLD,BG,PANEL = "#f4f8ff","#a4b8cd","#63e6c0","#ffbd65","#081724","#112638"
COLORS = ["#59ddba","#6abcff","#ffd078","#51d9de","#b8a4f7","#f8b183","#8cd2a2","#ef95ad"]


def paint(draw,x,y,txt,n=24,c=WHITE,b=False,anc="lm",limit=None):
    while limit and n>12 and font(n,b).getlength(txt)>limit:
        n-=1
    draw.text((x,y),txt,font=font(n,b),fill=c,anchor=anc)


def camera(v):
    return free(v[:3], v[4], v[5], v[3])


def render(args):
    root, code = args
    start=time.perf_counter()
    recpath=record_path(root,code,11)
    rec=load(recpath)
    with np.load(recpath.with_suffix(".npz")) as f:
        a=dict(f)
    if digest(a)!=rec["trajectory_sha256"]:
        raise ValueError(f"{code} motion mismatch")
    t,q=a["time"],a["qpos"]
    module=engine(code)
    m=module.model(code,11)
    m.vis.global_.offwidth=max(1152,m.vis.global_.offwidth)
    m.vis.global_.offheight=max(648,m.vis.global_.offheight)
    m.vis.quality.offsamples=2
    m.vis.quality.shadowsize=1024
    d=mj.MjData(m)
    task=rec["task"]
    color=COLORS[ord(code[0])-65]
    still=root/"posters"/(code+".jpg")
    movie=root/"videos"/(code+".mp4")
    temp=movie.with_suffix(".tmp.mp4")
    main=mj.Renderer(m,648,1152)
    detail=mj.Renderer(m,276,400)
    events=sorted(rec["events"],key=lambda x:x[0])
    cuts=rec.get("shots",[])
    dual="i5H" in task["arms"]
    dur=float(t[-1]-t[0])
    nav=code[0] in "CD"
    if nav:
        wide=rec["camera"]
    elif dual:
        wide=[-.055,0,.915,2.28,94,-26]
    else:
        wide=[-.38,0,.915,1.77,100,-31]
    base=Image.new("RGB",(W,H),BG)
    p=ImageDraw.Draw(base)
    p.rectangle([1170,98,1586,746],fill=PANEL)
    p.rounded_rectangle([22,22,116,72],8,fill=color)
    paint(p,69,46,code,28,BG,True,"mm")
    paint(p,144,46,rec["family"]+"    /    "+task["title"],32,WHITE,True)
    paint(p,1577,46,"RUA-FactoryBench    /    01     +     MUJOCO",22,color,True,"rm")
    paint(p,1191,408,"现场特写     /     DETAIL",20,color,True)
    paint(p,1191,474,"参与设备",20,DIM)
    paint(p,1191,514,task["arms"]+("   +   AGV" if task["agv"] else ""),27,WHITE,True,limit=365)
    p.line([1191,557,1561,557],fill="#2e4559",width=2)
    paint(p,1191,598,"规则专家     /     SEED   11",20,DIM)
    paint(p,1191,704,"完整轨迹   ·   仿真时间 1×",19,DIM)
    paint(p,22,853,task["goal"],24,DIM,limit=1302)
    paint(p,1572,853,"接触仿真  500 Hz",20,DIM,False,"rm")
    n=max(2,int(np.ceil(dur*FPS))+1)
    frames=n+FPS
    # Fixed-size piped frames, with one second of the verified final state.
    cmd=[EXE,"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),
         "-i","-","-an","-vcodec","libx264","-threads","2","-preset","veryfast","-crf","21",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    pads=[]
    for arm in ("i10H","i5H"):
        try:
            pads.append([m.geom(arm+"_jaw"+str(j)+"_pad").id for j in range(2)])
        except KeyError:
            pass
    try:
        for j in range(n):
            sec=min(dur,j/FPS)
            when=t[0]+sec
            idx=min(len(t)-1,np.searchsorted(t,when))
            if idx and when-t[idx-1]<t[idx]-when:
                idx-=1
            d.time=t[idx]
            d.qpos[:]=q[idx]
            mj.mj_forward(m,d)
            if hasattr(module,"update"):
                module.update(m,d,rec,idx,a)
            at=max(0,bisect.bisect_right([z[0] for z in events],when+1.e-6)-1)
            text=events[at][1]
            v=wide
            if cuts:
                shot=max(0,bisect.bisect_right([z[0] for z in cuts],when+1.e-6)-1)
                v=cuts[shot][1]
            if nav and v[3]>3.55:
                center=[d.qpos[16],d.qpos[17],.36]
                focus=free(center,89,-34,1.40)
            elif dual or nav:
                if "payload" in [m.body(b).name for b in range(m.nbody)]:
                    pos=d.body("payload").xpos
                    focus=free(pos+[0,0,.033],106,-35,.61)
                else:
                    focus=camera(rec["camera"])
            elif pads:
                pos=np.mean(d.geom_xpos[pads[0]],axis=0)
                focus=free([pos[0],pos[1],max(.74,.50*pos[2]+.373)],112,-35,.585)
            else:
                focus=camera(rec["camera"])
            main.update_scene(d,camera=camera(v))
            detail.update_scene(d,camera=focus)
            img=base.copy()
            img.paste(Image.fromarray(main.render()),(10,98))
            img.paste(Image.fromarray(detail.render()),(1178,106))
            p=ImageDraw.Draw(img)
            done=j==n-1
            paint(p,1191,647,("物理验收通过" if rec["passed"] else "未通过") if done
                  else f"阶段  {at+1:02d}  /  {len(events):02d}",28,
                  color if not done or rec["passed"] else GOLD,True)
            paint(p,22,801,("验收完成" if rec["passed"] else "任务未通过") if done else text,28,WHITE,True,limit=1170)
            paint(p,1576,801,f"{sec:05.2f}   /   {dur:05.2f} s",23,color,True,"rm")
            p.rectangle([10,751,1586,755],fill="#344759")
            p.rectangle([10,751,10+round(1576*sec/dur),755],fill=color)
            if j==int(n*.53):
                img.save(still,quality=90)
            frame=img.tobytes()
            proc.stdin.write(frame)
        for j in range(FPS):
            proc.stdin.write(frame)
    finally:
        main.close()
        detail.close()
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("ffmpeg")
    temp.replace(movie)
    return code,round(dur,2),frames,round(time.perf_counter()-start,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--families",default="ABCDEFGH")
    p.add_argument("--codes",nargs="+",choices=CODES)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    for f in ["videos","posters"]:
        (a.root/f).mkdir(parents=True,exist_ok=True)
    jobs=[]
    for c in a.codes or [x for x in CODES if x[0] in a.families]:
        dst=a.root/"videos"/(c+".mp4")
        if a.force or not dst.exists() or dst.stat().st_mtime_ns<record_path(a.root,c,11).stat().st_mtime_ns:
            jobs.append((a.root,c))
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(render,jobs):
            print(*r,flush=True)


if __name__=="__main__":
    main()
