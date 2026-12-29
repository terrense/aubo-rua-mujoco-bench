"""Simulation-only RUA backend. No ROS transport. The episode ends on an unknown execution."""
from pathlib import Path
import argparse, sys, os, json, time, dataclasses, contextlib, uuid
import numpy as np

HERE=Path(__file__).resolve().parent
V2=HERE/'sim' if (HERE/'sim').exists() else HERE.parent/'v2'
sys.path[:0]=[str(HERE/'upstream'),str(V2)]
from agent_harness.agent import ClosedLoop,Budgets
from agent_harness.agent.conditions import LOOP_RECEIPTS_RECOVERY
from agent_harness.agent.policies import HostedModelPolicy
from agent_harness.agent.policy import Interrupted,Decide,Finish
from agent_harness.agent import hosted_model as host
from agent_harness.contracts import CapabilityRegistry,CapabilityDescriptor,ExecutionReceipt,ExecutionStatus as Status,FailureCode,TaskOutcome
from agent_harness.runtime import SnapshotBuilder,ToolClient,ExecutionLedger
from line_cell import ITEMS
from line_adapter import LineAdapter
from base_adapter import BaseAdapter

def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def append(p,x):
    with p.open('a',encoding='utf8') as f:f.write(compact(x)+'\n')
class ReadGap:
    """One missing sensor sample. The read call completed. No motor acknowledgement was lost."""
    def __init__(self,env,route):
        self.env=env
        self.probe='station.check_load' if route=='conveyor' else 'i5h.verify_grasp'
        self.used=False
    def __getattr__(self,name):return getattr(self.env,name)
    def apply(self,name):
        if name==self.probe and not self.used:
            tray=name=='station.check_load'
            ready=('lift_cart' in self.sim.events and self.sim.surf==2) if tray else self.env._jaw[1]=='unverified'
            if ready:
                self.used=True
                self.sim.wait(.25 if tray else .26)
                self.faults.append('read_gap')
                r=dict(status='completed',skill='check_load' if tray else 'verify_grasp',
                       arm='system' if tray else 'i5H',sample_valid=False,measurement_age_ms=2450)
                r['loaded' if tray else 'held']=None
                return r,None
        return self.env.apply(name)
def cell(route,item,seed,condition):
    picked=next(x for x in ITEMS if x['object_id']==item or x['object_id'].startswith(item+'_'))
    supported={'clean','camera','parking','jam','start_miss','stop_miss','blind_pair','entry_pair','compound','stall_pair'} if route=='conveyor' else {'clean','miss','occluded','uncertain','compound'}
    if condition not in supported|{'read_gap'}:raise ValueError('Unsupported condition for route')
    env=(LineAdapter if route=='conveyor' else BaseAdapter)(route,picked,seed,'compound' if condition=='read_gap' else condition)
    return ReadGap(env,route) if condition=='read_gap' else env

def registry(env):
    return CapabilityRegistry(CapabilityDescriptor(name=k,available_in=frozenset({'l1'}),resource_key=k.split('.')[0],
      risk='simulation',mutates_world=k.split('.')[1] not in ('panel','observe','verify_grasp','check_dock','check_load','verify_delivery','query_camera'),
      timeout_s=30.) for k in env.caps)
class MuJoCoBackend:
    def __init__(self,env):
        self.env=env
        self.turns=[]
        self.builder=SnapshotBuilder(sensor_id='mujoco',calibration_version='V2',frame_id='map')
    def observe(self):
        hist=[dict(capability=t['capability'],result=t['result']) for t in self.turns]
        return self.builder.build(dict(task=self.env.task,sensors=self.env.public(),history=hist),state_version=len(hist))
    def execute(self,request):
        k=request.capability
        s=self.env.sim
        t0=round(s.d.time,4)
        status=Status.COMPLETED
        code=None;detail=''
        try:
            if request.arguments:raise ValueError('此工位所有原子技能的参数均绑定到本次观测，拒绝外部参数。')
            result,effect=self.env.apply(k)
            status=Status(result['status'])
            if status==Status.UNKNOWN:code=FailureCode.EXECUTION_UNCERTAIN
            elif status==Status.FAILED:code=FailureCode.ACTION_ABORTED
            elif status==Status.REJECTED:code=FailureCode.PRECONDITION_REJECTED
        except ValueError as exc:
            status=Status.REJECTED;effect=False
            detail=str(exc);code=FailureCode.PRECONDITION_REJECTED
            result=dict(status='rejected',detail=detail)
        except Exception as exc:
            status=Status.UNKNOWN;effect=None
            code=FailureCode.EXECUTION_UNCERTAIN;detail='backend exception: '+type(exc).__name__
            result=dict(status='unknown',detail=detail)
            self.error=repr(exc)
        receipt=ExecutionReceipt(episode_id=request.episode_id,command_id=request.command_id,
            execution_status=status,call_ok=status==Status.COMPLETED,physical_effect_verified=effect,
            failure_code=code,detail=detail,result=result,resource_key=request.resource_key,state_version=len(self.turns)+1)
        self.turns.append(dict(capability=k,command_id=request.command_id,t0=t0,t1=round(s.d.time,4),result=result,
            physical_effect_verified=effect,evidence=dict(xyz_m=np.round(s.d.qpos[-7:-4],5).tolist(),
               surface=s.surf,two_fingers=list(s.grip),events=s.events.copy(),errors=s.errors.copy())))
        return receipt
    def verdict(self):
        return TaskOutcome(success=bool(self.env.success()),failure_category=None if self.env.success() else 'not_verified')
    def close(self):pass

INSTRUCTIONS="""你是 MuJoCo 工位的任务决策器。每次只返回一个 JSON，不要给计划或解释。
动作形式 {"capability":"技能全名","arguments":{}}。所有参数均由工位从最新观测绑定。
结束形式 {"finish":true,"claimed_success":true} 或 {"finish":true,"claimed_success":false}。
可选 reason 字段仅写简短可观测依据。不得生成关节指令。只读当前任务、传感器和公开历史。
completed 只代表调用执行完毕，physical_effect_verified 为空表示未核验。注意检查动作的实际效果。
在完成独立最终核验前不得声称交付。可以主动结束失败。动作预算 32 次。技能字典如下。
"""
class Transport:
    """The repository's HostedModelPolicy stays intact. Only transport is injected in interactive mode."""
    def __init__(self,provider,folder):
        self.provider=provider;self.folder=folder;self.calls=[];self.original=host.chat
    def send(self,prompt,kw,entry):
        return self.original(prompt,**kw)
    def __call__(self,prompt,**kw):
        obs=json.loads(prompt)
        entry=dict(index=len(self.calls)+1,request=obs)
        self.calls.append(entry)
        start=time.perf_counter()
        try:
            if self.provider=='stdio':
                if len(self.calls)==1:print(kw['system'],flush=True)
                v=obs['view']['payload']
                # Do not repeat history in a stateful terminal. The HTTP client receives the full view.
                if v['history']:v={**v,'history':v['history'][-1:]}
                print('VIEW',compact(v),flush=True)
                raw=input('ACTION> ')
            else:
                raw=self.send(prompt,kw,entry)
            entry['response']=raw
            a=host.parse_json(raw)
            if ('finish' in a)==('capability' in a):raise ValueError('one action or finish required')
            if 'finish' in a:
                if a['finish'] is not True or type(a.get('claimed_success')) is not bool or set(a)-{'finish','claimed_success','reason'}:raise ValueError('invalid finish')
            elif set(a)-{'capability','arguments','reason'} or not isinstance(a.get('arguments',{}),dict):raise ValueError('invalid action')
            if 'reason' in a and (not isinstance(a['reason'],str) or len(a['reason'])>200):raise ValueError('invalid reason')
            return raw
        except Exception as e:
            entry['error']=type(e).__name__
            raise Interrupted(type(e).__name__+' during inference or JSON validation') from e
        finally:
            entry['wait_s']=round(time.perf_counter()-start,3)
            append(self.folder/'inference.jsonl',entry)
    @contextlib.contextmanager
    def connect(self):
        if self.provider=='stdio':
            host.PROVIDERS['stdio']=host.Provider('stdio','stdio://local','interactive','UNUSED')
        host.chat=self
        try:yield
        finally:
            host.chat=self.original
            host.PROVIDERS.pop('stdio',None)

def play(env,policy,folder):
    env_id='ep-'+uuid.uuid4().hex
    rt=MuJoCoBackend(env)
    reg=registry(env)
    ledger=ExecutionLedger(folder/'ledger.sqlite')
    client=ToolClient(rt,reg,platform='l1',ledger=ledger,max_workers=1)
    loop=ClosedLoop(policy=policy,registry=reg,client=client,observe=rt.observe,episode_id=env_id,
       outcome_source=rt.verdict,platform='l1',condition=LOOP_RECEIPTS_RECOVERY,
       budgets=Budgets(max_turns=32,max_tokens_chars=32000,max_wall_s=1800))
    try:verdict=loop.run()
    finally:
        client.shutdown()
        ledger.close()
    if hasattr(rt,'error'):raise RuntimeError(rt.error)
    return rt,verdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--route',choices=['conveyor','direct','relay'],default='conveyor')
    p.add_argument('--condition',default='clean')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--item',default='018')
    p.add_argument('--provider',choices=['stdio','deepseek','minimax'],default='stdio')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trial',choices=list('ABCDE'))
    a=p.parse_args()
    if a.trial:
        a.route,a.condition,a.seed={'A':('conveyor','compound',0),'B':('direct','compound',2),
             'C':('conveyor','stall_pair',0),'D':('relay','uncertain',2),'E':('conveyor','clean',0)}[a.trial]
    if a.provider!='stdio':host.resolve_provider(a.provider).api_key()
    folder=a.out.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    env=cell(a.route,a.item,a.seed,a.condition)
    sys_prompt=INSTRUCTIONS+compact(dict(sorted(env.caps.items())))
    (folder/'system.txt').write_text(sys_prompt,encoding='utf8')
    channel=Transport(a.provider,folder)
    with channel.connect():
        policy=HostedModelPolicy(sorted(env.caps),provider=a.provider,system_prompt=sys_prompt,temperature=0.1,timeout_sec=60)
        rt,summary=play(env,policy,folder)
    details=store_run(folder,env,a.route,a.item,a.condition,a.seed,a.provider,policy._provider.model,rt,summary,channel)
    print('END',compact(dict(success=summary.outcome.success,turns=summary.turns,stop=summary.failure)),flush=True)
def store_run(folder,env,route,item,condition,seed,provider,model,rt,summary,channel):
    sim=env.sim
    details=dict(route=route,item=item,condition=condition,seed=seed,provider=provider,
        model=model,faults=env.faults,sim_s=round(sim.d.time,4),events=sim.events,errors=sim.errors,
        physics_success=env.success(),outcome=dataclasses.asdict(summary.outcome),claimed_success=summary.claimed_success,
        loop_failure=summary.failure,turns=summary.turns,model_calls=len(channel.calls),budgets=summary.budgets,
        refusals=sum(t['result']['status']=='rejected' for t in rt.turns))
    save(folder/'summary.json',details)
    save(folder/'receipts.json',summary.receipts)
    save(folder/'steps.json',rt.turns)
    times,q,x,y,flags=map(np.asarray,zip(*sim.hist))
    u,v=(y,x) if route=='conveyor' else (x,y)
    np.savez_compressed(folder/'motion.npz',time=times,qpos=q,qvel=v,ctrl=u,flags=flags)
    return details
if __name__=='__main__':main()

