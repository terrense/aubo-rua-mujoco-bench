"""Replay recorded states. No controller, inverse kinematics or simulated time advances here."""
import argparse, json, math, os, subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from cell import ITEMS, model_for, mj

BG='#0d1927'
CARD='#1a2d40'
WHITE='#f0f6ff'
MUTED='#a8bed0'
BLUE='#70bdff'
GOLD='#ffb859'
TEAL='#6ce1bf'
RED='#ff9281'
FPS=20
VERB={'observe':'观测定位','pick':'执行抓取','verify_grasp':'核验夹持','retreat':'张爪并撤离','release':'松手并撤回',
      'stage':'放到桌面 A 并撤回','present':'移至空中交接位','deliver':'送到桌面 B 并释放','verify_delivery':'核验交付','finish':'回合结束'}
@lru_cache(None)
def font(sz,bold=False):
    name='msyhbd.ttc' if bold else 'msyh.ttc'
    return ImageFont.truetype(os.getenv('RUA_FONT',str(Path('C:/Windows/Fonts')/name)),sz)
def txt(draw,xy,s,sz,fill=WHITE,bold=False,anchor='lm'):
    draw.text(xy,s,fill,font(sz,bold),anchor=anchor)
def lines(draw,x,y,s,sz,w):
    row=''
    for c in s+' ':
        if draw.textlength(row+c,font(sz))>w:
            txt(draw,(x,y),row,sz)
            y+=sz+9
            row=''
        row+=c
    txt(draw,(x,y),row,sz)
def follow(m):
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth=69
    cam.elevation=-23
    cam.distance=.331
    return cam
def view(r,d,camera):
    r.update_scene(d,camera=camera)
    return Image.fromarray(r.render())
def make_frames(root,row,samples=None):
    item=next(it for it in ITEMS if it['object_id']==row['object_id'])
    model=model_for(item)
    model.vis.rgba.fog[:3]=(.12,.18,.24)
    d=mj.MjData(model)
    cam=follow(model)
    cam.distance=max(.351,item['extents'][0]*1.53)
    with np.load(root/'motion'/(row['id']+'.npz')) as npz:
        time,q,flags=(npz[key] for key in ['time','qpos','flags'])
    events=[json.loads(line) for line in (root/row['log']).read_text(encoding='utf8').splitlines()]
    route='空中交接' if row['route']=='direct' else '桌面中转'
    duration=row['sim_s']
    starts=[e['t0'] for e in events]
    missed=next((e['t1'] for e in events if e['result'].get('held') is False),math.inf)
    verified=next((e['t1'] for e in events if e['result'].get('held') is True and e['t1']>missed),math.inf)
    if samples is None:samples=np.arange(math.ceil((duration+1.25)*FPS))/FPS
    with mj.Renderer(model,640,912) as renderer:
        for t in samples:
            t=min(t,duration)
            k=int(np.clip(np.searchsorted(time,t+.005,side='right')-1,0,len(q)-1))
            d.qpos[:]=q[k]
            mj.mj_forward(model,d)
            frame=Image.new('RGB',(1440,810),BG)
            frame.paste(view(renderer,d,'wide').crop((0,39,912,639)),(24,90))
            cam.lookat[:]=d.qpos[-7:-4]+np.array([0,-.027,.021])
            detail=view(renderer,d,cam).crop((0,22,912,618)).resize((456,298),Image.Resampling.LANCZOS)
            frame.paste(detail,(960,90))
            dr=ImageDraw.Draw(frame)
            i=max(0,int(np.searchsorted(starts,t,side='right'))-1)
            e=events[i]
            a=e['action']
            skill,arm=a['skill'],a['arm']
            ga,gb,surface,stage=flags[k]
            txt(dr,(26,42),route,36,WHITE,True)
            subtitle={'fault':'接取抓空后恢复','clean':'正常递送','persistent':'两次抓空后停止'}[row['condition']]
            txt(dr,(207,45),item['label']+'   /   '+subtitle,23,MUTED)
            txt(dr,(1414,45),'MuJoCo    /    RUA  专家轨迹',23,TEAL,True,'rm')
            # Text labels are screen overlays, not interaction targets.
            for x,label,color in [(60,'i10H   递出',BLUE),(758,'i5H   接收',GOLD)]:
                dr.rounded_rectangle((x-11,112,x+132,154),8,BG)
                txt(dr,(x+60,132),label,21,color,True,'mm')
            for x,name,color in [(348,'小车料筐',BLUE),(518,'桌面 A',GOLD),(655,'桌面 B',TEAL)]:
                dr.rounded_rectangle((x-55,487,x+55,524),6,BG)
                txt(dr,(x,505),name,18,color,True,'mm')
            dr.rounded_rectangle((960,401,1416,690),10,CARD)
            tint=BLUE if arm=='i10H' else GOLD if arm=='i5H' else TEAL
            txt(dr,(983,432),f'决策  {i+1:02d} / {len(events):02d}',19,MUTED)
            txt(dr,(1392,432),skill,19,tint,True,'rm')
            label=('系统' if arm=='system' else arm)+'   '+VERB[skill]
            txt(dr,(983,480),label,28,WHITE,True)
            lines(dr,983,530,a['reason'],21,404)
            dr.line((983,598,1392,598),'#365067',1)
            if skill=='finish':
                msg,color=('核验通过  ·  交付完成',TEAL) if row['success'] else ('未完成交付  ·  回合停止',RED)
            elif t>=verified:
                msg,color='重新抓取已核验  ·  held = true',TEAL
            elif t>=missed:
                msg,color='首次接取抓空  ·  held = false',RED
            elif (e['observation'].get('last_result') or {}).get('held') is True:
                msg,color='递出臂夹持已核验',TEAL
            elif arm=='i5H' and skill in ('pick','verify_grasp') and row['condition']!='clean':
                msg,color='首轮观测偏差  ·  Y −117 mm',GOLD
            elif skill=='verify_grasp':
                msg,color='已执行闭合  ·  等待接触核验',GOLD
            else:
                msg,color='等待本次技能回执',MUTED
            txt(dr,(983,640),msg,22,color,True)
            hold='双臂共同夹持' if ga and gb else 'i10H 夹持' if ga else 'i5H 夹持' if gb else '双臂均未夹持'
            base=['悬空','小车料筐','桌面 A','桌面 B','地面'][surface]
            txt(dr,(26,739),'双指接触',19,MUTED)
            txt(dr,(133,739),hold,23,WHITE,True)
            txt(dr,(401,739),'物体支撑',19,MUTED)
            txt(dr,(511,739),base,23,WHITE,True)
            txt(dr,(1415,739),f'{t:05.2f}  /  {duration:05.2f} s',24,WHITE,True,'rm')
            dr.rounded_rectangle((25,777,1415,785),4,'#30475e')
            dr.rounded_rectangle((25,777,25+max(5,1390*t/duration),785),4,TEAL)
            yield frame

def video(root,row,name):
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','1440x810','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(name)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for frame in make_frames(root,row):
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError('ffmpeg encoding failed')
    print(name,flush=True)

def batch(job):
    global FPS
    root,row,name,FPS=job
    video(root,row,name)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--item',default='018')
    p.add_argument('--route',choices=['direct','relay','all'],default='all')
    p.add_argument('--condition',choices=['clean','fault','persistent','all'],default='fault')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--fps',type=int,choices=[10,20,25],default=20)
    p.add_argument('--skip-existing',action='store_true')
    p.add_argument('--sample',nargs='+',type=float)
    a=p.parse_args()
    root=a.folder
    rows=json.loads((root/'results.json').read_text(encoding='utf8'))
    target=root/'videos'
    target.mkdir(exist_ok=True)
    found=False
    jobs=[]
    for row in rows:
        if (a.item!='all' and a.item not in row['object_id']) or a.condition not in ('all',row['condition']) or a.route not in ['all',row['route']]:continue
        found=True
        if a.sample:
            for s,frame in zip(a.sample,make_frames(root,row,a.sample)):
                frame.save(target/(row['id']+'_'+str(s)+'.png'))
        else:
            stem=row['route'] if row['object_id']=='018_microphone' and row['condition']=='fault' else row['id']
            dest=target/(stem+'.mp4')
            if a.skip_existing and dest.exists():continue
            jobs.append((root,row,dest,a.fps))
    if not found:p.error('no matching episodes')
    if a.jobs>1 and jobs:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(batch,jobs))
    else:
        for job in jobs:batch(job)
if __name__=='__main__':main()

