"""Render a recorded 50 Hz state trajectory. No simulation or rerouting on replay."""
from pathlib import Path
import json, os, argparse, math, subprocess
from functools import lru_cache
import sys
from bridge import V2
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
CODES.update(compound='多重故障',stall_pair='按空与卡滞',read_gap='复合故障与过期读数')
VERBS=dict(panel='核验灯色与带速',press='按下开关',dock='驶入停车区',check_dock='核验停车',repark='纠正停车位置',observe='观测与定位',pick='执行抓取',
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
def feedback(step):
    if not step:return '公开任务与工位状态'
    r=step['result']
    if r.get('sample_valid') is False:return '读数过期，当前状态未核实'
    if r.get('status')=='rejected':return '拒绝执行  /  '+r['detail']
    if r.get('status')=='unknown':return '执行结果未知，回合中止'
    if 'held' in r:return '已确认双指持续接触' if r['held'] else '未夹住物体'
    if 'visible' in r:return '检测到目标' if r['visible'] else '当前视角未检测到物体'
    if 'stalled' in r:return '输送卡滞  /  带速接近零' if r['stalled'] else ('收到到位信号' if r['signal'] else '到位通知超时')
    if 'green' in r:return ('绿灯' if r['green'] else '黄灯')+'   /   带速 %.3f m/s'%r['speed_mps']
    if 'in_zone' in r:return '盒子已到接取区' if r['in_zone'] else '未在接取区看到盒子'
    if 'ready' in r:return '小车已在蓝框内停稳' if r['ready'] else '车身越界'
    if 'stroke_mm' in r:return '按键行程 %.2f mm'%r['stroke_mm']
    if 'loaded' in r:return '确认装载完成' if r['loaded'] else '装载未确认'
    if 'success' in r:return '交付核验通过' if r['success'] else '交付未通过'
    return step['capability']+'  已执行'
def frames(root,sub,row,fps,samples=None):
    route,cond=row['route'],row['condition']
    isline=route=='conveyor'
    item=next(i for i in line.ITEMS if i['object_id']==row['object_id'])
    m=(line if isline else base).model_for(item)
    m.vis.rgba.fog[:3]=(.105,.16,.23)
    d=mj.MjData(m)
    folder=root/sub/row['id']
    logs=json.loads((folder/'steps.json').read_text(encoding='utf8'))
    for step in logs:
        who,k=step['capability'].split('.')
        if k=='press':k='press_start' if who=='i10h' else 'press_stop'
        if k=='panel':k=step['result'].get('skill','panel')
        step['action']=dict(skill=k,arm={'i5h':'i5H','i10h':'i10H','agv':'AGV','station':'system'}[who])
    logs.append(dict(t0=row['sim_s'],action=dict(skill='finish',arm='system')))
    starts=[s['t0'] for s in logs]
    total=row['sim_s']
    with np.load(folder/'motion.npz') as z:qt,q,flags=[z[k] for k in ['time','qpos','flags']]
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    if samples is None:samples=np.arange(math.ceil((total+1)*fps))/fps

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
            put(dr,1478,44,'DeepSeek Flash    /    RUA  闭环实测',22,OK,True,'rm')
            if cam2=='global_cam':
                px=1016+232+int((.424-.33)*153/(.981*np.tan(np.deg2rad(26))))
                for h in range(135,364,15):dr.line((px,h,px,h+7),OK,3)
            dr.rounded_rectangle((1026,98,1026+20+dr.textlength(subtitle,font(17,True)),132),5,BG)
            put(dr,1036,114,subtitle,17,WHITE,True)
            dr.rounded_rectangle((1016,407,1480,728),9,PANEL)
            put(dr,1039,439,f'动作   {i+1:02d} / {len(logs)-1:02d}' if k!='finish' else '框架判分',19,SUB)
            put(dr,1457,439,step.get('capability','END'),17,OK,True,'rm')
            who={'system':'系统','AGV':'小车'}.get(arm,arm)
            put(dr,1039,485,who+'   '+VERBS.get(k,k),27,WHITE,True)
            info=feedback(logs[i-1] if i else None)
            multiline(dr,1039,538,'上步反馈   '+info,20,416,WHITE)
            dr.line((1039,619,1457,619),'#355069',1)
            if k=='finish':
                msg,tint=('确认交付成功',OK) if row['delivered'] else ({'unknown_outcome':'回执未知  /  框架中止','budget_turns':'已用完动作预算','interrupted':'输出格式不符  /  中断'}.get(row['loop_failure'],'未通过交付核验'),RED)
            else:
                msg,tint='仿真回放  /  模型思考时物理暂停',SUB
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
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--fps',type=int,default=10)
    p.add_argument('--id')
    p.add_argument('--samples',nargs='+',type=float)
    a=p.parse_args()
    (a.root/'videos').mkdir(exist_ok=True)
    queue=[]
    for sub in ('probe','deepseek'):
        for row in json.loads((a.root/sub/'episodes.json').read_text(encoding='utf8')):
            row['id']=row['route']+'__'+row['condition']
            if a.id and row['id']!=a.id:continue
            if not a.id and (a.root/'videos'/(row['id']+'.mp4')).is_file():continue
            row['object_id']=next(i['object_id'] for i in line.ITEMS if row['item'] in
                                  (i['object_id'], i['object_id'].split('_')[0]))
            queue.append((a.root,sub,row,a.fps,a.samples))
    queue.sort(key=lambda v:v[2]['condition'] not in ('compound','read_gap','jam'))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(video,queue))
if __name__=='__main__':main()
