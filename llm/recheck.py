"""Offline deterministic replay of the recorded actions in fresh MuJoCo worlds. Sends no requests."""
import sys, json, tempfile, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from bridge import cell,play,HostedModelPolicy,Transport,host,save,np,HERE

def read(f):return json.loads(f.read_text(encoding='utf8'))

class Archived(Transport):
    def __init__(self,folder,record):
        super().__init__('deepseek',folder)
        self.source=[json.loads(x) for x in (record/'inference.jsonl').read_text(encoding='utf8').splitlines()]
        self.diffs=[]
    def send(self,prompt,kw,entry):
        i=entry['index']-1
        original=self.source[i]
        expected=original['request']
        received=entry['request']
        if (expected['capabilities']!=received['capabilities'] or
            expected['view']['payload']!=received['view']['payload']):
            self.diffs.append(i+1)
        return original['response']
def check(rec):
    summary=read(rec/'summary.json')
    env=cell(summary['route'],summary['item'],summary['seed'],summary['condition'])
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tape=Archived(Path(tmp),rec)
        with tape.connect():
            pol=HostedModelPolicy(sorted(env.caps),provider='deepseek',system_prompt=(rec/'system.txt').read_text(encoding='utf8'))
            rt,result=play(env,pol,Path(tmp))
    actual=[{k:v for k,v in step.items() if k!='command_id'} for step in rt.turns]
    expected=[{k:v for k,v in step.items() if k!='command_id'} for step in read(rec/'steps.json')]
    arr=np.array([h[1] for h in env.sim.hist])
    with np.load(rec/'motion.npz') as m:same=np.array_equal(arr,m['qpos'])
    return dict(case=rec.name,public_history_matches=not tape.diffs and len(tape.calls)==len(tape.source),
                steps_match=actual==expected,positions_match=same,stop_matches=summary['loop_failure']==result.failure,
                verdict_matches=summary['physics_success']==env.success() and summary['claimed_success']==result.claimed_success)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    records=sorted([s.parent for part in ('deepseek','probe') for s in (HERE/part).glob('*/summary.json')])
    with ProcessPoolExecutor(a.jobs) as pool:out=list(pool.map(check,records))
    good=[r for r in out if all(v for k,v in r.items() if k!='case')]
    print('Exact offline replay:',len(good),'/',len(out))
    if a.save:save(HERE/'replay_audit.json',out)
    for r in out:
        if r not in good:print(r)
    sys.exit(0 if len(good)==len(out) and len(out)>0 else 1)
