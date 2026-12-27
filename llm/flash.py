"""Closed loop with DeepSeek Flash. Fixed HTTPS endpoint, no key stored, no tool execution from text."""
import argparse, contextvars, os, getpass, time, threading, json, urllib.request, urllib.error, concurrent.futures as futures
from pathlib import Path
import sys
from bridge import Transport,cell,save,compact,store_run,host,INSTRUCTIONS,HostedModelPolicy,play

V2={'direct':['clean','miss','occluded','uncertain'],'relay':['clean','miss','occluded','uncertain'],
    'conveyor':['clean','parking','start_miss','stop_miss','camera','jam']}
EXTRA={'direct':['compound'],'relay':['compound'],'conveyor':['compound','stall_pair']}
PRIMARY=[(route,c) for route,cs in V2.items() for c in cs]
PAIRS=[(route,c) for route,cs in EXTRA.items() for c in cs]
PILOT=[('conveyor','compound'),('direct','compound'),('relay','compound'),('conveyor','stall_pair')]
URL='https://api.deepseek.com/v1/chat/completions'
router=contextvars.ContextVar('one_transport_per_worker')
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):return None
class Limit:
    def __init__(self,n):self.left=n;self.lock=threading.Lock();self.halt=False
    def reserve(self):
        with self.lock:
            if self.halt or self.left<=0:raise RuntimeError('call cap or provider error')
            self.left-=1
class Flash(Transport):
    def __init__(self,folder,key,limit):
        super().__init__('deepseek',folder)
        self._key=key
        self.limit=limit
        self.opener=urllib.request.build_opener(NoRedirect)
    def send(self,prompt,kw,entry):
        self.limit.reserve()
        model=kw['provider'].model
        if model!='deepseek-flash':raise ValueError('unexpected model')
        payload={'model':model,'messages':[dict(role='system',content=kw['system']),dict(role='user',content=prompt)],
                 'temperature':0.1,'max_tokens':180,'thinking':{'type':'disabled'},'response_format':{'type':'json_object'}}
        req=urllib.request.Request(URL,data=compact(payload).encode('utf8'),headers={'Authorization':'Bearer '+self._key,'Content-Type':'application/json'})
        try:
            with self.opener.open(req,timeout=kw['timeout_sec']) as res:data=json.load(res)
        except urllib.error.HTTPError as e:
            entry['http_status']=e.code
            if e.code in {400,401,402,403,404,429}:self.limit.halt=True
            print('API error',e.code,flush=True)
            raise
        except urllib.error.URLError as e:
            self.limit.halt=True
            print('Network failure',type(e.reason).__name__,flush=True)
            raise
        choice=data['choices'][0]
        entry.update(model_returned=data.get('model'),response_id=data.get('id'),usage=data.get('usage'),finish_reason=choice.get('finish_reason'))
        if len(self.calls)==1:print('Model:',entry['model_returned'],' / ',self.folder.name,flush=True)
        return choice['message']['content']
def one(root,route,condition,item,seed,key,limit):
    if limit.halt:return None
    folder=root/(route+'__'+condition)
    folder.mkdir(parents=True,exist_ok=False)
    env=cell(route,item,seed,condition)
    channel=Flash(folder,key,limit)
    router.set(channel)
    prompt=INSTRUCTIONS+compact(dict(sorted(env.caps.items())))
    (folder/'system.txt').write_text(prompt,encoding='utf8')
    policy=HostedModelPolicy(sorted(env.caps),provider='deepseek',system_prompt=prompt,temperature=.1,timeout_sec=50)
    rt,out=play(env,policy,folder)
    row=store_run(folder,env,route,item,condition,seed,'deepseek','deepseek-flash',rt,out,channel)
    row['response_models']=sorted({x['model_returned'] for x in channel.calls if x.get('model_returned')})
    row['api_ok']=sum('response_id' in x for x in channel.calls)
    row['elapsed_inference_s']=round(sum(x['wait_s'] for x in channel.calls),3)
    row['usage']={k:sum((x.get('usage') or {}).get(k,0) for x in channel.calls) for k in ('prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens')}
    row['delivered']=bool(row['physics_success'] and out.outcome.success is True and out.claimed_success is True)
    row['recovered']=bool(row['delivered'] and row['faults'])
    row['stopped_on_stall']=bool(route=='conveyor' and 'jam' in row['faults'] and not env.sim.running and abs(env.sim.d.qvel[17])<.004 and env.sim.presses[1]==1)
    save(folder/'summary.json',row)
    print(folder.name,row['delivered'],row['loop_failure'],row['faults'],row['refusals'],row['model_calls'],flush=True)
    return row
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['pilot','v2','all','single','probe'],default='single')
    p.add_argument('--route',choices=list(V2),default='conveyor')
    p.add_argument('--condition',default='compound')
    p.add_argument('--item',default='018')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cap',type=int,default=36)
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    manifest=dict(pilot=PILOT,v2=PRIMARY,all=PRIMARY+PAIRS,single=[(a.route,a.condition)],probe=[(r,'read_gap') for r in ('direct','conveyor')])[a.suite]
    if a.out.exists():p.error('choose a fresh folder')
    if a.jobs<1 or a.jobs>5 or a.cap<1:p.error('jobs must be 1..5 and cap positive')
    if not os.getenv('DEEPSEEK_API_KEY') and not sys.stdin.isatty():
        p.error('Set DEEPSEEK_API_KEY in the process environment or use an interactive terminal.')
    key=os.getenv('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    if not key.strip():raise RuntimeError('missing API key')
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/'manifest.json',dict(route_condition=manifest,seed=a.seed,item=a.item,max_calls=a.cap,jobs=a.jobs,
        api_url=URL,model='deepseek-flash',thinking='disabled',temperature=.1,max_tokens=180))
    old=host.chat
    host.chat=lambda *a,**kw:router.get()(*a,**kw)
    try:
        budget=Limit(a.cap)
        with futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            res=list(ex.map(lambda pair:one(a.out,*pair,a.item,a.seed,key.strip(),budget),manifest))
    finally:host.chat=old
    rows=[r for r in res if r]
    save(a.out/'episodes.json',rows)
    print('episodes',len(rows),'completed',sum(r['delivered'] for r in rows),'requests',a.cap-budget.left,flush=True)
if __name__=='__main__':main()

