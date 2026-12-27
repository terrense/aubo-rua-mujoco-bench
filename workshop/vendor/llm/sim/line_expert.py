"""Task-level decisions. No access to the model, condition, seed, or hidden score."""
A,B,S,C='i10H','i5H','system','AGV'
class LineExpert:
    def __init__(self,object_id):
        self.obj=object_id
        self.last=None
        self.count={}
        self.outcome=None
        self.blocked=False
    def emit(self,k,arm,reason,**args):
        self.last=k,arm
        self.count[k]=self.count.get(k,0)+1
        return dict(skill=k,arm=arm,reason=reason,args=dict(object_id=self.obj,route='conveyor',**args))
    def finish(self,reached,reason):
        self.outcome='success' if reached else 'failure'
        return self.emit('finish',S,reason,outcome=self.outcome,success=reached)
    def decide(self,obs):
        r=obs['last_result']
        e=self.emit
        if self.last is None:return e('dock',C,'小车沿左侧车道驶入蓝色停车区。')
        if not r or r.get('status')!='completed' or (r.get('skill'),r.get('arm'))!=self.last:
            return self.finish(False,'回执缺失、执行失败或与当前动作不符，停止后续操作。')
        k,a=self.last
        if k in ('dock','repark'):return e('check_dock',S,'检查整车投影和停车速度，两者都合格后才允许俯身。')
        if k=='check_dock':
            if r['ready']:return e('observe',A,'小车已停稳且四角均在蓝框内，定位料筐内物体。')
            if self.count.get('repark',0):return self.finish(False,'再次停车仍未通过入框检查。')
            return e('repark',C,'车身越界或仍在运动，禁用抓取并纠正停车位置。',correction_m=r['correction_m'])
        if k=='observe':return e('pick',a,'根据观测位置和长轴偏航调整夹爪姿态。')
        if k=='pick':return e('verify_grasp',a,'检查两侧指垫是否持续接触目标。')
        if k=='verify_grasp':
            if r.get('held')!=True:return self.finish(False,'夹持未确认，不执行带物移动。')
            if a==A:return e('load',A,'从低位车筐抬起物体，转正并放进传送带左端的输送盒。')
            return e('deliver',B,'从静止的输送盒取出物体，搬到桌面 B 后释放。')
        if k=='load':return e('check_load',S,'确认物体在输送盒内放稳、夹爪已离开。')
        if k=='check_load':
            if not r['loaded']:return self.finish(False,'装载未通过核验，禁止启动。')
            return e('press_start',A,'闭合夹爪，压下左侧黑色按钮。')
        if k=='press_start':return e('check_run',S,'核对两侧灯色、按钮回弹和编码器带速。')
        if k=='check_run':
            if r['moving'] and r['green']:return e('watch',S,'绿灯亮且带速正常，等待全局相机报告盒子过窗。')
            if r['stopped'] and not r['green'] and r['reset'] and self.count['press_start']<2:
                return e('press_start',A,'黄灯且带速为零，按钮已回弹。校正按压深度后再按一次。')
            return self.finish(False,'灯色与带速不一致或重按无效，停止任务。')
        if k=='watch':
            if r['signal']:return e('press_stop',B,'全局相机已确认入站，闭合夹爪并按右侧按钮。')
            if r['stalled']:
                self.blocked=True
                return e('press_stop',B,'运行灯仍绿但编码器停滞，先按停并隔离故障。')
            return e('query_camera',S,'未收到到位通知，主动读取全局相机，暂不抓取。')
        if k=='query_camera':
            if not r['in_zone']:self.blocked=True
            return e('press_stop',B,'相机复核到盒子已进入接取区，按停传送带。' if not self.blocked else '到位状态仍未知，先按停。')
        if k=='press_stop':return e('check_stop',S,'核验双黄灯和编码器静止，尚未允许伸手。')
        if k=='check_stop':
            if not r['stopped'] or r['green']:
                if r['green'] and r['moving'] and r['reset'] and self.count['press_stop']<2:
                    return e('press_stop',B,'绿灯仍亮且输送盒在移动。保持夹爪闭合，修正行程后重按。')
                return self.finish(False,'无法确认停带，禁止抓取。')
            if self.blocked or not r['in_zone']:return self.finish(False,'带已停，盒子未确认到位，禁止越墙取物并请求排障。')
            return e('observe',B,'黄灯、零带速及接取区到位均已确认，重新定位盒内物体。')
        if k=='deliver':return e('verify_delivery',S,'核对停车、装载、过窗、停带、交付全过程。')
        if k=='verify_delivery':return self.finish(bool(r['success']),'全过程核验通过。' if r['success'] else '过程或落点未通过核验。')
        return self.finish(False,'没有合法的下一步。')

