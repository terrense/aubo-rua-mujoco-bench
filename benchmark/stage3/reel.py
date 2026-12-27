"""Short contact reel of all 100 inventory grasps from the archived references."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw

from .parts import NAMES
from .gallery import replay, put, BG, FG, ACC, FAINT, DEST

FPS=15
N=30
WIDTH,HEIGHT=1600,984
W,H=780,368


def segment(cache,j):
    code=("A01","H02")[j%2]
    seed=1000+j//2
    r,m,d,seek=replay(cache,code,seed)
    item=NAMES[j]
    assert r["assets"]==[item]
    g=r["evidence"]["grips"][0]
    name=g["item"]
    meta=r["evidence"]["workpieces"][name]
    length=max(meta["span_m"])
    start=r["events"][1 if code=="A01" else 2][0]+.96
    frames=[]
    m.vis.global_.offwidth=max(W,m.vis.global_.offwidth)
    m.vis.global_.offheight=max(H,m.vis.global_.offheight)
    m.vis.quality.offsamples=2
    m.vis.quality.shadowsize=512
    with mj.Renderer(m,H,W) as renderer:
        camera=mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m,camera)
        camera.elevation=-23
        camera.azimuth=109
        camera.distance=max(.204,length*1.87)
        for k in range(N):
            seek(start+min(1.72,k/FPS))
            pos=d.body(name).xpos.copy()
            camera.lookat[:]=pos+[0,0,camera.distance*.071]
            renderer.update_scene(d,camera=camera)
            frames.append(Image.fromarray(renderer.render()))
    return dict(code=code,seed=seed,item=item,lift_mm=round(g["lift"]*1000,1),
                width_mm=round(1000*meta["jaw_width_m"],1),
                clip_start=round(start,3),clip_end=round(start+1.72,3)),frames


def render(cache):
    target=DEST/"grasps.mp4"
    tmp=cache/"grasps.tmp.mp4"
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    args=[ff,"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}",
          "-r",str(FPS),"-i","-","-an","-vcodec","libx264","-threads","2","-preset","veryfast",
          "-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    refs=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for page in range(25):
            slide=Image.new("RGB",(WIDTH,HEIGHT),BG)
            put(slide,20,43,"RUA-FactoryBench",37)
            put(slide,411,43,"100 个物体的双指抓取  /  MuJoCo",26,ACC)
            put(slide,1580,43,f"{4*page+1:03d}  –  {4*page+4:03d}    /    100",27,FG,True,"rm")
            clips=[]
            for j in range(4):
                ref,series=segment(cache,4*page+j)
                x,y=13+(j%2)*794,86+(j//2)*430
                put(slide,x+3,y+395,ref["item"],26,ACC if j%2==0 else "#9bccff")
                put(slide,x+774,y+395,f'{ref["code"]}    ·    {ref["seed"]}     /     抬升 {ref["lift_mm"]} mm',22,FG,False,"rm")
                clips.append((x,y,series))
                refs.append(dict(clip_s=page*2,**ref))
            put(slide,20,962,"A01   邻件保护拣选      /      H02   差重剔料      •      物体跟随视角，抬升量取自完整执行日志",20,FAINT,False)
            put(slide,1579,962,"1×    ·    15 FPS    /    RULE EXPERT",20,FAINT,True,"rm")
            for k in range(N):
                for x,y,series in clips:
                    slide.paste(series[k],(x,y))
                proc.stdin.write(slide.tobytes())
            print(page+1,flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoding failed")
    check=imageio_ffmpeg.count_frames_and_secs(str(tmp))
    if check[0]!=25*N:
        raise ValueError(check)
    subprocess.run([ff,"-v","error","-xerror","-i",str(tmp),"-f","null","-"],check=True)
    tmp.replace(target)
    (DEST/"clips.json").write_bytes((json.dumps(refs,indent=1)+"\n").encode())
    print(check)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    render(p.parse_args().cache)
