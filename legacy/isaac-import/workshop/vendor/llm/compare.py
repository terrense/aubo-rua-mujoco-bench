"""Execute the old rule policy against exactly the same public contract and task seeds."""
from bridge import *
from base_expert import Expert
from line_expert import LineExpert
class Reference:
    name='V2-scripted'
    def __init__(self,route,item):
        self.route=route;self.item=item
    def tokens_used(self):return 0
    def reset(self):
        self.policy=LineExpert(self.item) if self.route=='conveyor' else Expert(self.route,self.item)
        self.calls=[]
    def consume(self,receipt):pass
    def decide(self,view):
        h=view['payload']['history']
        last=h[-1]['result'] if h else None
        a=self.policy.decide({'instruction':view['payload']['task'],'last_result':last})
        self.calls.append(a)
        if a['skill']=='finish':return Finish(bool(a['args']['success']),a['reason'])
        name={'system':'station','AGV':'agv','i10H':'i10h','i5H':'i5h'}[a['arm']]+'.'+a['skill']
        name={'i10h.press_start':'i10h.press','i5h.press_stop':'i5h.press',
              'station.check_run':'station.panel','station.check_stop':'station.panel'}.get(name,name)
        return Decide(name,{},a['reason'])
def run_one(job):
    root,route,condition,item,seed=job
    env=cell(route,item,seed,condition)
    policy=Reference(route,env.sim.item['object_id'])
    folder=root/(route+'__'+condition)
    folder.mkdir(exist_ok=False,parents=True)
    rt,s=play(env,policy,folder)
    data=store_run(folder,env,route,item,condition,seed,'reference','V2-scripted',rt,s,policy)
    save(folder/'decisions.json',policy.calls)
    data['model_calls']=0
    data['delivered']=bool(data['physics_success'] and s.claimed_success and s.outcome.success)
    data['recovered']=bool(data['delivered'] and data['faults'])
    data['stopped_on_stall']=bool(route=='conveyor' and 'jam' in data['faults'] and not env.sim.running and abs(env.sim.d.qvel[17])<.004 and env.sim.presses[1]==1)
    save(folder/'summary.json',data)
    print(folder.name,data['delivered'],data['faults'],s.failure,flush=True)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    jobs=[]
    for source in a.inputs:
        m=json.loads((source/'manifest.json').read_text(encoding='utf8'))
        for route,condition in m['route_condition']:
            jobs.append((a.out,route,condition,m['item'],m['seed']))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.jobs) as pool:rows=list(pool.map(run_one,jobs))
    save(a.out/'episodes.json',rows)

