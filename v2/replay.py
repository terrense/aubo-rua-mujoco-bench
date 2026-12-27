"""Render a recorded 50 Hz state trajectory. No simulation or rerouting on replay."""
from pathlib import Path
import json, os, argparse, math, subprocess
from functools import lru_cache
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
import line_cell as line, oldcell as base

BG='#0c1b2b'; PANEL='#162b3e'; SUB='#a4becf'; WHITE='#f3f9ff'; OK='#55dfb6'
AMBER='#ffbf57'; BLUE='#6ebffd'; RED='#ff9184'
TITLES=dict(direct='空中交接',relay='桌面中转',conveyor='过窗输送')
CODES=dict(clean='正常递送',miss='接取抓空',uncertain='闭合回执丢失',occluded='检测缺失',parking='停车越界',
           start_miss='启动按空',stop_miss='停止按空',camera='到位通知丢失',jam='输送卡滞')
VERBS=dict(dock='驶入停车区',check_dock='核验停车',repark='纠正停车位置',observe='观测与定位',pick='执行抓取',
           verify_grasp='夹持核验',load='装入输送盒',check_load='核验装载',press_start='按下左侧按钮',
           check_run='核验启动',watch='等待到位信号',query_camera='主动查相机',press_stop='按下右侧按钮',
           check_stop='核验停带',deliver='放到桌面 B',verify_delivery='最终交付核验',finish='结束回合',
           present='递到交接位',stage='中转放置',retreat='张爪撤离',switch_view='切换相机',query_gripper='查询夹爪',
           release='松手并撤离')
@lru_cache(None)
def font(sz,b):
    return ImageFont.truetype(os.getenv('RUA_FONT','C:/Windows/Fonts/'+('msyhbd.ttc' if b else 'msyh.ttc')),sz)
def put(dr,x,y,s,sz,c=WHITE,b=False,an='lm'):
    dr.text((x,y),str(s),fill=c,font=font(sz,b),anchor=an)
def multiline(dr,x,y,s,sz,w,c):
    while s:
        n=len(s)
        while n>1 and dr.textlength(s[:n],font(sz,False))>w:n-=1
        if len(s)-n in (1,2,3):n=max(1,n-4)
        if n<len(s) and s[n] in '，。、。；':n-=1
        put(dr,x,y,s[:n],sz,c)
        s=s[n:];y+=sz+8
def pic(renderer,d,cam):
    renderer.update_scene(d,camera=cam)
    return Image.fromarray(renderer.render())
def cosmetics(m,d,green):
    # Repeated belt ribs, wheel indicators and both lamps follow measured positions.
    for i in range(2):m.geom('lamp'+str(i)).rgba[:]=[.06,1,.18,1] if green else [1,.78,.015,1]
    for i in range(22):d.geom('rib'+str(i)).xpos[0]=-.475+i*.05+(d.qpos[17]%.05)
    t=d.qpos[16]/.076
    c,s=math.cos(t),math.sin(t)
    for i in (-1,1):
        for j in (-1,1):d.geom(f'spoke{i}_{j}').xmat[:]=[c,0,s,0,1,0,-s,0,c]
def detail(cam,skill,arm,d,isline,length):
    cam.lookat[:]=d.qpos[-7:-4]+[0,-.016,.026]
    cam.azimuth=71;cam.elevation=-30;cam.distance=max(.363,length*1.44)
    if isline and skill in ('dock','repark','check_dock'):
        cam.lookat[:]=[-.958,-.135,.30];cam.azimuth=90;cam.elevation=-86;cam.distance=1.41
        return cam,'整车入框检查'
    if isline and skill in ('press_start','check_run','press_stop','check_stop'):
        i=int(skill in ('press_stop','check_stop'))
        cam.lookat[:]=np.array(line.BTN[i])+[.028*(2*i-1),0,.037]
        cam.distance=.369;cam.elevation=-20;cam.azimuth=92
        return cam,('右侧' if i else '左侧')+'按钮与状态灯'
    if isline and skill in ('watch','query_camera'):
        return 'global_cam','全局相机  /  到位检测'
    if isline and d.qpos[-7]<-.54:cam.elevation=-46
    return cam,'夹爪与物体'
def frames(root,sub,row,fps,samples=None):
    route,cond=row['route'],row['condition']
    isline=route=='conveyor'
    item=next(i for i in line.ITEMS if i['object_id']==row['object_id'])
    m=(line if isline else base).model_for(item)
    m.vis.rgba.fog[:3]=(.105,.16,.23)
    d=mj.MjData(m)
    logs=[json.loads(t) for t in (root/sub/row['log']).read_text(encoding='utf8').splitlines()]
    starts=[s['t0'] for s in logs]
    total=row['sim_s']
    with np.load(root/sub/'motion'/(row['id']+'.npz')) as z:qt,q,flags=[z[k] for k in ['time','qpos','flags']]
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    if samples is None:samples=np.arange(math.ceil((total+1)*fps))/fps
    issue=next((l for l in logs if 'symptom' in l),None)
    with mj.Renderer(m,640,968) as r:
        for t in samples:
            t=min(t,total)
            idx=max(0,int(np.searchsorted(qt,t+.01,side='right'))-1)
            d.qpos[:]=q[idx];mj.mj_forward(m,d)
            f=flags[idx]
            if isline:cosmetics(m,d,f[3])
            i=max(0,int(np.searchsorted(starts,t,side='right'))-1)
            step=logs[i];a=step['action'];k,arm=a['skill'],a['arm']
            image=Image.new('RGB',(1504,856),BG)
            wide=pic(r,d,'wide')
            if not isline:wide=wide.crop((0,40,968,640)).resize((968,640))
            image.paste(wide,(24,88))
            cam2,subtitle=detail(cam,k,arm,d,isline,item['extents'][0])
            crop=pic(r,d,cam2).resize((464,306),Image.Resampling.LANCZOS)
            image.paste(crop,(1016,88))
            dr=ImageDraw.Draw(image)
            put(dr,26,43,TITLES[route],34,WHITE,True)
            put(dr,205,45,item['label']+'    /    '+CODES[cond],24,SUB)
            put(dr,1478,44,'AUBO    /    MuJoCo     ·     RUA  决策回放',22,OK,True,'rm')
            if cam2=='global_cam':
                px=1016+232+int((.424-.33)*153/(.981*np.tan(np.deg2rad(26))))
                for h in range(135,364,15):dr.line((px,h,px,h+7),OK,3)
            dr.rounded_rectangle((1026,98,1026+20+dr.textlength(subtitle,font(17,True)),132),5,BG)
            put(dr,1036,114,subtitle,17,WHITE,True)
            dr.rounded_rectangle((1016,407,1480,728),9,PANEL)
            put(dr,1039,439,f'决策   {i+1:02d} / {len(logs):02d}',19,SUB)
            put(dr,1457,439,k,19,OK,True,'rm')
            who={'system':'系统','AGV':'小车'}.get(arm,arm)
            put(dr,1039,485,who+'   '+VERBS.get(k,k),27,WHITE,True)
            multiline(dr,1039,538,a['reason'],21,416,WHITE)
            dr.line((1039,619,1457,619),'#355069',1)
            active=issue is not None and t>=issue['t1']
            if k=='finish':
                msg,tint=('交付成功  ·  已核验恢复' if row['recovered'] else '交付成功  ·  全程通过',OK) if row['success'] else ('任务未完成  ·  已停止',RED)
            elif active and t<issue['t1']+1.3:msg,tint='此前反馈  /  '+issue['symptom'],RED
            elif active:msg,tint='已选动作  /  '+row['recovery'],AMBER
            elif isline:
                msg,tint=('绿灯  ·  输送带运行指令',OK) if f[3] else ('黄灯  ·  输送带停止指令',AMBER)
            else:msg,tint='初始偏航   %+.1f°'%row['initial_pose'][2],BLUE
            multiline(dr,1039,655,msg,20,415,tint)
            for j,(label,x,c) in enumerate([('i10H   递出',42,BLUE),('i5H   接收',824,AMBER)]):
                dr.rounded_rectangle((x,105,x+141,146),7,BG)
                put(dr,x+71,124,label,20,c,True,'mm')
            ga,gb,support=f[:3]
            holder='双臂共持' if ga and gb else 'i10H 夹持' if ga else 'i5H 夹持' if gb else '未夹持'
            surf=['悬空','小车料筐','输送盒' if isline else '桌面 A','桌面 B','地面'][support]
            put(dr,25,773,'双指接触',18,SUB);put(dr,129,774,holder,22,WHITE,True)
            put(dr,333,773,'物体支撑',18,SUB);put(dr,439,774,surf,22,WHITE,True)
            if isline:
                speed=(q[idx,17]-q[max(0,idx-2),17])/.04
                put(dr,648,773,'带速',18,SUB);put(dr,714,774,'%.3f m/s'%abs(speed),21,OK if f[3] else AMBER,True)
                put(dr,932,773,'触发次数',18,SUB);put(dr,1034,774,f'左 {f[4]}    右 {f[5]}',21,WHITE,True)
            put(dr,1478,774,f'{t:05.2f}  /  {total:05.2f} s',22,WHITE,True,'rm')
            dr.rounded_rectangle((25,815,1479,823),4,'#32485c')
            dr.rounded_rectangle((25,815,25+max(6,int(1454*t/total)),823),4,OK)
            yield image
def video(job):
    root,sub,row,fps,samples=job
    name=root/'videos'/(row['id']+'.mp4')
    if samples:
        for t,image in zip(samples,frames(root,sub,row,fps,samples)):image.save(name.with_suffix('.'+str(t)+'.png'))
        return
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1504x856',
          '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',
          '-movflags','+faststart',str(name)]
    p=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for image in frames(root,sub,row,fps):p.stdin.write(image.tobytes())
    finally:
        p.stdin.close()
        if p.wait():raise RuntimeError('encode failed')
    print(name,flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--id')
    p.add_argument('--samples',nargs='+',type=float)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--fps',type=int,default=15)
    p.add_argument('--skip-existing',action='store_true')
    a=p.parse_args()
    root=a.folder
    queue=[]
    (root/'videos').mkdir(exist_ok=True)
    for sub in ['line','base']:
        if not (root/sub/'results.json').exists():continue
        for row in json.loads((root/sub/'results.json').read_text(encoding='utf8')):
            if a.id:
                if a.id!=row['id']:continue
            elif row['object_id']!='018_microphone' or row['seed']!=(0 if sub=='line' else 2):continue
            if a.skip_existing and (root/'videos'/(row['id']+'.mp4')).exists():continue
            queue.append((root,sub,row,a.fps,a.samples))
    if not queue and not a.skip_existing:p.error('episode not found')
    if a.jobs>1 and len(queue)>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(video,queue))
    else:
        for job in queue:video(job)
if __name__=='__main__':main()
