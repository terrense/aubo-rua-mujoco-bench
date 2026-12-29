"""Physical prerequisites and public sensors. This adapter never selects an action."""
from line_run import Line, model_for, BTN, TRAY, SPEED, GOAL, Z
import numpy as np

TOOLS={
 'agv.dock':('dock','AGV','小车驶入左侧停车区'),
 'agv.repark':('repark','AGV','按车载定位的停车误差重新泊车'),
 'station.check_dock':('check_dock','system','检查整车入框和停稳状态'),
 'i10h.observe':('observe','i10H','定位小车筐内目标'),
 'i5h.observe':('observe','i5H','定位右侧输送盒内物体'),
 'i10h.pick':('pick','i10H','用该臂最新观测执行夹取'),
 'i5h.pick':('pick','i5H','用该臂最新观测执行夹取'),
 'i10h.verify_grasp':('verify_grasp','i10H','检查双指接触是否持续'),
 'i5h.verify_grasp':('verify_grasp','i5H','检查双指接触是否持续'),
 'i10h.load':('load','i10H','把夹持物放入左侧输送盒，松手撤离'),
 'station.check_load':('check_load','system','核验盒内物体稳定、夹爪脱离'),
 'i10h.press':('press_start','i10H','压一下左侧黑色开关，触发即翻转当前运行状态'),
 'i5h.press':('press_stop','i5H','压一下右侧黑色开关，触发即翻转当前运行状态'),
 'station.panel':('panel','system','读取双灯、带速与按钮回弹；停止时检查接收位置是否合格'),
 'station.watch':('watch','system','等待全局相机的到位通知或传送异常，期间输送带继续前进'),
 'station.query_camera':('query_camera','system','主动扫描接收区，返回到位布尔值'),
 'i5h.deliver':('deliver','i5H','把从输送盒取出的物体放到桌面 B 并撤回'),
 'station.verify_delivery':('verify_delivery','system','核验完整的搬运过程和 B 的持续稳放状态')}
PACKS={'compound':{'parking','start_miss','camera','stop_miss'},'stall_pair':{'start_miss','jam'},
       'blind_pair':{'camera','stop_miss'},'entry_pair':{'parking','start_miss'}}
class LineAdapter:
    def __init__(self,route,item,seed,condition):
        self.sim=s=Line(model_for(item),item,seed,'clean')
        # Never invoke Line.run or the V2 expert.
        s.expert=None
        s.attempt=[0,0]
        self.conditions=PACKS.get(condition,{condition})
        self.caps={k:v[2] for k,v in TOOLS.items()}
        self.task=('在双臂工位把小车筐里的'+item['label']+'送到桌面 B。小车起初在蓝框外。左侧 i10H 把物体装入输送盒，'
          '经带和隔墙窗口送往右侧 i5H。按键是切换开关，正常工艺为左臂启动、右臂按停。双黄灯对应停止指令，'
          '双绿灯对应运行指令；指令与实际运动有可能不同。整车入框并停稳、夹持、装载、启动、到位、停带与最终交付都须核验。'
          '接收区必须有光学到位依据。禁止在运动中取物。不能完成时优先使设备停稳并报告未完成。')
        self.faults=[];self.done=set();self.grasp=set()
        self.sensed=None;self.pending=None;self.checked=False
        self.correction=None;self.last_pressed=None;self.mode_confirmed=None
        self.was_seen=False;self.delivery=False
    def public(self):
        return {'lamp_pair':'green' if self.sim.running else 'yellow'}
    def apply(self,name):
        s=self.sim
        if name not in TOOLS:raise ValueError('未知能力')
        k,a,_=TOOLS[name]
        args={}
        def gate(ok,why):
            if not ok:raise ValueError(why)
        if k=='dock':gate(k not in self.done,'车道行程已执行，不得重复驶入')
        if k=='repark':
            gate(self.correction is not None and not s.ready and 'dock' in self.done,'无有效的偏差观测')
            args['correction_m']=self.correction
        if k=='observe' or k=='pick':
            if a=='i10H':gate(s.ready and s.parked()[0] and 'lift_cart' not in s.events,'车未确认停妥或原料已移走')
            else:gate(s.safe and not s.running and self.was_seen and abs(s.d.qvel[17])<.004 and 'lift_tray' not in s.events,'无有效的到位及静止确认，或物料已移走')
            if k=='pick':gate(self.sensed==a and self.pending is None and not s.touch,'没有本臂的有效抓姿或夹爪未释放')
        if k=='verify_grasp':gate(self.pending==a,'本臂无夹持命令可核验')
        if k in ('load','deliver'):
            i=int(a=='i5H')
            gate(a in self.grasp and s.grip[i] and not s.running,'未确认本臂持物，或输送未停')
            if k=='load':gate(abs(s.d.qpos[17])<.01,'输送盒不在装载处')
        if k in ('press_start','press_stop'):
            gate('loaded' in s.events and not s.touch and self.pending is None and not self.grasp and not s.safe,'装载无证据、夹具占用或接收位已锁定')
            gate(self.last_pressed is None or self.mode_confirmed is not None,'缺少本次按压后的独立设备状态核验')
            if a=='i10H':gate(not s.running and s.travel<.01 and s.armed[0],'左侧工位不满足按压条件')
            if a=='i5H':gate(s.running and s.armed[1],'右侧停机开关尚未使能')
        if k=='panel':
            k='check_stop' if self.last_pressed=='i5H' else 'check_run'
        if k=='watch':gate(s.running and self.mode_confirmed=='moving','未经核验的运行状态')
        s.issue=None
        fault={'dock':'parking','press_start':'start_miss','press_stop':'stop_miss','watch':'camera'}.get(k,'clean')
        if 'jam' in self.conditions and s.running:fault='jam'
        s.condition=fault if fault in self.conditions else 'clean'
        if k=='query_camera':
            # Multi-pixel optical scan. A negative scan does not mark the equipment as jammed.
            s.wait(.082)
            seen=any(s.camera_hits(x) for x in np.arange(.41,.584,.004))
            if seen:s.stamp('camera_query')
            r=dict(arm=a,skill=k,status='completed',in_zone=bool(seen))
        else:r=s.perform(dict(skill=k,arm=a,args=args))
        self.done.add(k)
        verified=None
        if k=='check_dock':
            verified=r['ready']
            self.correction=r['correction_m'] if 'dock' in self.done else None
            if not verified and 'dock' in self.done:self.faults.append('parking')
        if k=='repark':self.correction=None
        if k=='observe':self.sensed=a
        if k=='pick':self.pending=a;self.sensed=None
        if k=='verify_grasp':
            verified=r['held']
            if verified:self.grasp.add(a)
        if k in ('load','deliver'):
            self.grasp.discard(a);self.pending=None;self.sensed=None
        if k=='check_load':verified=r['loaded']
        if k in ('press_start','press_stop'):
            self.mode_confirmed=None
            self.last_pressed=a
            if r['stroke_mm']<4:self.faults.append('start_miss' if a=='i10H' else 'stop_miss')
        if k in ('check_run','check_stop'):
            self.mode_confirmed='moving' if r['green'] and r['moving'] else ('stopped' if not r['green'] and r['stopped'] else 'conflict')
            if self.last_pressed:verified=self.mode_confirmed==('moving' if self.last_pressed=='i10H' else 'stopped')
        if k=='watch':
            if not r['signal']:
                if r['stalled']:self.faults.append('jam')
                elif s.cam_time is not None:self.faults.append('camera')
            else:self.was_seen=True
        if k=='query_camera' and r['in_zone']:self.was_seen=True
        if k=='verify_delivery':
            verified=r['success']
            self.delivery=bool(verified)
        return r,verified
    def success(self):
        s=self.sim
        return bool(self.delivery and not s.errors and s.count[3]>=250 and s.presses==[1,1] and
                    self.was_seen and not s.running and abs(s.d.qvel[17])<.004 and s.surf==3 and not s.touch)

