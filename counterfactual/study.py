"""Offline MuJoCo study. No hosted requests and no robot transport.

Learn *one-step observations* from archived model proposals. Restore and
score each branch independently. Freeze memory before testing other objects.
"""
import argparse, collections, copy, hashlib, json, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'llm'))
from bridge import cell, play, Decide, Finish, ReadGap, ITEMS, compact, save
from compare import Reference

SPEC = mj.mjtState.mjSTATE_INTEGRATION
READS = frozenset({'i5h.verify_grasp', 'station.check_load'})
SOURCE = '018_microphone'
MAX_ACTIONS = 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def write_lines(f, rows):
    f.write_text(''.join(compact(r) + '\n' for r in rows), encoding='utf8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(x):
    if isinstance(x, np.ndarray):
        return [str(x.dtype), list(x.shape), digest(x.tobytes())]
    if isinstance(x, np.generic):
        return canonical(x.item())
    if isinstance(x, (set, frozenset)):
        return sorted(canonical(v) for v in x)
    if isinstance(x, (tuple, list)):
        return [canonical(v) for v in x]
    if isinstance(x, dict):
        return {str(k):canonical(v) for k,v in sorted(x.items(),key=lambda pair:str(pair[0]))}
    if hasattr(x, '__dict__'):
        return canonical(vars(x))
    return x


def state(sim):
    v = np.empty(mj.mj_stateSize(sim.m, SPEC), dtype=np.float64)
    mj.mj_getState(sim.m, sim.d, v, SPEC)
    return v


def signature(env, ref, history):
    """Integrator state, controller, sensor injector, reference and public view."""
    sim = env.sim
    model_state = {k:v for k,v in vars(sim).items() if k not in ('m','d','hist','traces','log')}
    adapter = {k:v for k,v in vars(env.env).items() if k != 'sim'}
    context = [env.used,env.probe,model_state,adapter,ref,history,env.public()]
    return dict(integration=digest(state(sim).tobytes()),controller=digest(compact(canonical(context)).encode()))


def fork(env, ref, history, route):
    """The model is shared read-only. Every branch gets fresh MjData and its own Python state."""
    s = env.sim
    before = signature(env,ref,history)
    d = mj.MjData(s.m)
    mj.mj_setState(s.m, d, state(s), SPEC)
    cloned = copy.deepcopy(env.env, {id(s.m):s.m,id(s.d):d})
    other = type(env)(cloned,route)
    other.used = env.used
    policy, prior = copy.deepcopy((ref,history))
    require(signature(other,policy,prior)==before,'restore mismatch')
    require(not np.shares_memory(d.qpos,s.d.qpos),'aliased physics state')
    return other,policy,prior


def public_view(env,history):
    return {'payload':dict(task=env.task,sensors=env.public(),history=history)}


def key(view):
    """Use public effect type, role and observed symptom. Never inspect the fixture or private labels."""
    h = view['payload']['history']
    if not h:
        return None
    name = h[-1]['capability']
    r = h[-1]['result']
    if name not in READS or r.get('status')!='completed' or r.get('sample_valid') is not False:
        return None
    if not isinstance(r.get('measurement_age_ms'),(int,float)) or r['measurement_age_ms']<=0:
        return None
    if r.get('held' if name=='i5h.verify_grasp' else 'loaded') is not None:
        return None
    return name+'|completed|invalid_sample|no_verdict'


def recall(view,memory,allowed):
    k=key(view)
    if k is None or k not in memory:
        return None
    record=memory[k]
    candidate=record['skill']
    # Never replay an actuator. Require an explicit matched gain and the same kind of read.
    if candidate not in READS or candidate not in allowed or candidate!=view['payload']['history'][-1]['capability']:
        return None
    if record.get('verified_gain')!=1 or not record.get('matched'):
        return None
    return candidate


def as_request(action):
    if isinstance(action,Finish):
        return {'finish':True,'claimed_success':action.claimed_success}
    return {'capability':action.capability,'arguments':action.arguments}


class Continuation:
    """One substitution, then exactly the same controller, preserving its pending receipt."""
    name='branch'
    def __init__(self,prior,policy,proposal):
        self.prior=prior
        self.resume=policy
        self.proposal=proposal
    def tokens_used(self):return 0
    def consume(self,r):pass
    def reset(self):self.decisions=[]
    def decide(self,view):
        full=copy.deepcopy(view)
        full['payload']['history']=self.prior+full['payload']['history']
        if not self.decisions and self.proposal:
            d=Decide(self.proposal,{})
        else:
            d=self.resume.decide(full)
        self.decisions.append(as_request(d))
        return d


class WithMemory(Reference):
    def __init__(self,route,obj,memory,allowed):
        super().__init__(route,obj)
        self.memory=memory
        self.allowed=allowed
    def reset(self):
        super().reset()
        self.hits=[]
    def decide(self,view):
        candidate=recall(view,self.memory,self.allowed)
        if candidate and not self.hits:
            self.hits.append(dict(turn=len(view['payload']['history'])+1,skill=candidate))
            return Decide(candidate,{})
        return super().decide(view)


def compact_steps(rt):
    return [{k:v for k,v in step.items() if k!='command_id'} for step in rt.turns]


def evaluate_run(env,policy,out,offset=0):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        rt,result=play(env,policy,Path(tmp))
    rejected=sum(s['result']['status']=='rejected' for s in rt.turns)
    steps=offset+len(rt.turns)
    delivered=bool(env.success() and result.outcome.success is True and result.claimed_success is True
                   and steps<MAX_ACTIONS and not env.sim.errors and not rejected)
    return dict(success=delivered,turns=steps,terminal=result.failure,claimed=result.claimed_success,
                rejected=rejected,errors=list(env.sim.errors),physical_events=dict(env.sim.events),
                final_position=np.round(env.sim.d.qpos[-7:-4],6).tolist(),steps=compact_steps(rt))


def mine(route,out):
    """Diverge at a public symptom. Proposals are from historical inference, never generated from truth."""
    source=ROOT/'llm'/'probe'/(route+'__read_gap')
    requests=[json.loads(l) for l in (source/'inference.jsonl').read_text(encoding='utf8').splitlines()]
    summary=read(source/'summary.json')
    env=cell(route,SOURCE,summary['seed'],'read_gap')
    controller=Reference(route,SOURCE)
    controller.reset()
    history=[]
    for _ in range(MAX_ACTIONS):
        view=public_view(env,history)
        if key(view):break
        decision=controller.decide(view)
        require(isinstance(decision,Decide),'did not reach a fork')
        result,_=env.apply(decision.capability)
        require(result['status']=='completed','non-terminal receipt before fork')
        history.append(dict(capability=decision.capability,result=result))
    view=public_view(env,history)
    require(key(view) is not None,'no public symptom')
    n=len(history)
    call=requests[n]
    request=call['request']
    require(call['model_returned']=='deepseek-flash','unexpected proposal source')
    for k in ('task','sensors','history'):
        require(request['view']['payload'][k]==view['payload'][k],'archived view mismatch: '+k)
    proposal=json.loads(call['response'])
    skill=proposal['capability']
    require(skill in READS and not proposal.get('arguments'),'unsafe candidate')
    require(skill in env.caps,'unavailable')
    # Agreement with the historical physical prefix is checked before using its local candidate.
    with np.load(source/'motion.npz') as z:
        q=np.array([row[1] for row in env.sim.hist])
        require(np.array_equal(q,z['qpos'][:len(q)]),'archived trajectory prefix mismatch')
    start=signature(env,controller,history)
    checkpoint=out/('state_'+route+'.npz')
    np.savez_compressed(checkpoint,integration=state(env.sim))
    alternatives={}
    # Include a harmless information-gathering alternative; it may be refused by the interlock.
    alternate='i5h.observe' if route=='direct' else 'station.panel'
    for label,act in [('reference',None),('recorded_candidate',skill),('other_read',alternate),('repeat_for_check',skill)]:
        alt,continuation,visible=fork(env,controller,history,route)
        policy=Continuation(visible,continuation,act)
        score=evaluate_run(alt,policy,out,n)
        score['first_decision']=policy.decisions[0]
        score['end_state']=digest(state(alt.sim).tobytes())
        score['start']=start
        alternatives[label]=score
        require(signature(env,controller,history)==start,'branch modified source')
    base=alternatives['reference']
    winner=alternatives['recorded_candidate']
    require(winner==alternatives['repeat_for_check'],'non-deterministic repeated candidate')
    gain=int(winner['success'])-int(base['success'])
    record=dict(route=route,object_id=SOURCE,seed=summary['seed'],prefix_steps=n,public=view['payload'],
                matched_state=start,archived_call=n+1,model=call['model_returned'],
                original_full_model_success=summary['delivered'],skill=skill,gain=gain,branches=alternatives)
    save(out/('fork_'+route+'.json'),record)
    if gain!=1 or winner['rejected'] or winner['errors']:
        return None,None
    memory=dict(key=key(view),skill=skill,verified_gain=gain,matched=True,max_uses_per_episode=1,
                source='llm/probe/'+source.name+'/inference.jsonl',call=n+1,proof='fork_'+route+'.json')
    preference=dict(prompt=view['payload'],chosen=winner['first_decision'],rejected=base['first_decision'],
                    criterion='verified_delivery_with_no_interlock_rejections')
    return memory,preference


def paired(job):
    out,item,route,seed,condition=job
    memory=read(out/'memory.json')
    ident=f'{item}__{route}__{condition}__s{seed}'
    recorded={}
    for label,table in [('without',{}),('with',memory)]:
        env=cell(route,item,seed,condition)
        start=digest(state(env.sim).tobytes())
        policy=WithMemory(route,item,table,env.caps)
        score=evaluate_run(env,policy,out)
        score.update(start_state=start,hits=policy.hits)
        recorded[label]=score
    a,b=recorded['without'],recorded['with']
    require(a['start_state']==b['start_state'],'unpaired initialization')
    idx=b['hits'][0]['turn']-1 if b['hits'] else len(a['steps'])
    require(a['steps'][:idx]==b['steps'][:idx],'different evidence before retrieval')
    if condition!='read_gap':
        require(not b['hits'] and a==b,'negative control changed')
    save(out/'pairs'/(ident+'.json'),recorded)
    return dict(id=ident,route=route,item=item,seed=seed,condition=condition,baseline=a['success'],
                memory=b['success'],hits=len(b['hits']),rejects=b['rejected'],terminal=b['terminal'])


def run(out,seeds,jobs):
    out.mkdir(parents=True,exist_ok=False)
    (out/'pairs').mkdir()
    accepted=[];preferences=[]
    for route in ('direct','conveyor'):
        record,preference=mine(route,out)
        print(route,'accepted' if record else 'discarded',flush=True)
        if record:accepted.append(record);preferences.append(preference)
    save(out/'memory.json',{r['key']:r for r in accepted})
    write_lines(out/'preferences.jsonl',preferences)
    frozen=digest((out/'memory.json').read_bytes())
    tasks=[(out,item['object_id'],route,seed,'read_gap') for item in ITEMS if item['object_id']!=SOURCE
           for route in ('direct','relay','conveyor') for seed in seeds]
    tasks+=[(out,'001_bottle',route,1,c) for route,c in [('direct','clean'),('relay','uncertain'),('conveyor','jam')]]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=list(pool.map(paired,tasks))
    require(frozen==digest((out/'memory.json').read_bytes()),'memory changed during test')
    report=dict(training_objects=[SOURCE],held_out_objects=sorted(set(j[1] for j in tasks)),test_seeds=seeds,
                memory_sha256=frozen,verified_entries=len(accepted),main={},controls=[])
    for r in ('direct','relay','conveyor'):
        selected=[p for p in rows if p['route']==r and p['condition']=='read_gap']
        report['main'][r]=dict(pairs=len(selected),**{k:sum(int(x[k]) for x in selected) for k in ['baseline','memory','hits','rejects']})
    report['controls']=[p for p in rows if p['condition']!='read_gap']
    write_lines(out/'pairs.jsonl',rows)
    save(out/'summary.json',report)
    print(json.dumps(report['main']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2])
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    require(len(set(args.seeds))==len(args.seeds) and 0 not in args.seeds,'use distinct held-out seeds')
    output=args.out.resolve()
    os.chdir(ROOT/'llm')
    run(output,args.seeds,args.jobs)

