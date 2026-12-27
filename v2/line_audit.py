"""Read-only independent replay of feedback decisions and sampled interlocks."""
from pathlib import Path
import numpy as np
import json, argparse
from line_expert import LineExpert

def check(x,msg):
    if not x:raise ValueError(msg)

def validate(row,log,z):
    t,q,f,u,v=(z[key] for key in ('time','qpos','flags','ctrl','qvel'))
    check(q.shape==(len(t),27) and np.isfinite(q).all() and np.allclose(np.diff(t),.020),'bad archiving')
    check(not row['errors'],'simulator violation')
    pl=LineExpert(row['object_id'])
    previous=None
    for s in log:
        obs=s['observation']
        check(set(obs)=={'instruction','last_result'} and obs['last_result']==previous,'observation contains hidden data or breaks chain')
        check(pl.decide(obs)==s['action'],'expert replay differs')
        previous=s['result']
    check(bool(row['success'])==(pl.outcome=='success'),'incorrect outcome')
    edges=np.flatnonzero(np.diff(f[:,3].astype(int)))+1
    check(len(edges)==2 and f[0,3]==0 and f[-1,3]==0,'drive must enter and exit RUN once')
    on,off=edges
    for i,k in enumerate(edges):
        check(max(q[k-1:k+4,18+i])>.004,'no physical button stroke at transition')
        check(f[k,i+4]==1 and f[-1,i+4]==1,'wrong button or double toggle')
        check(max(q[k,i*8+6:i*8+8])<.008,'button pressed with open fingers')
    check(abs(q[0,16]-q[-1,16])>.45,'no vehicle displacement')
    ga,gb=f[:,0].astype(bool),f[:,1].astype(bool)
    check(ga.any() and np.all(np.abs(q[ga,16]-.512)<.051) and np.max(np.abs(v[ga,16]))<.005,'pickup outside parked footprint')
    check(not ga[on:].any() and not gb[:off+1].any(),'grasp during transfer')
    check(np.all(f[on:off,2]==2),'lost support on carrier')
    check(np.max(np.abs(q[on:off,-7]-q[on:off,17]+.242))<.020,'slipped out of tray')
    check(abs(v[-1,17])<.004,'drive still moving')
    if row['condition']=='jam':
        check(not row['success'] and row['triggered'] and not row['recovered'],'jam counted as success')
        check(not gb.any() and q[-1,-7]<0 and f[-1,2]==2,'jam crossed the wall')
        check(log[-1]['action']['args']['outcome']=='failure','no jam abort')
    else:
        check(gb.any() and min(q[gb,17]-.242)>.253 and np.max(abs(v[gb,17]))<.004,'receiver before full stop')
        check(np.all(f[-25:,2]==3) and not (ga|gb)[-25:].any(),'B unstable')
        check(np.max(np.linalg.norm(v[-25:,-6:-3],axis=1))<.015 and np.max(np.linalg.norm(v[-25:,-3:],axis=1))<.13,'final velocity')
        check(abs(q[-1,-7]-.825)<.026 and abs(q[-1,-6])<.022,'final position')
        check(row['success'],'delivery failed')
        if row['condition']=='camera':
            check(not f[:,6].any() and any(s['action']['skill']=='query_camera' and s['result']['in_zone'] for s in log),'no optical fallback')
        else:check(f[off-1,6],'missing arrival signal')
    labels=[s['action']['skill'] for s in log]
    if row['condition']=='parking':
        check('repark' in labels and labels.index('repark')<labels.index('pick'),'unverified parking')
    for key in ('start','stop'):
        if row['condition']==key+'_miss':
            strokes=[s['result']['stroke_mm'] for s in log if s['action']['skill']=='press_'+key]
            check(len(strokes)==2 and strokes[0]<1 and strokes[1]>4,'button retry')
    return len(t)

def audit(root):
    rows=json.loads((root/'results.json').read_text(encoding='utf8'))
    n=0;errors=[];groups={}
    for row in rows:
        try:
            log=[json.loads(line) for line in (root/row['log']).read_text(encoding='utf8').splitlines()]
            with np.load(root/'motion'/(row['id']+'.npz')) as data:
                prefix=data['qpos'][:8]
                previous=groups.setdefault((row['object_id'],row['seed']),prefix)
                check(np.array_equal(previous,prefix),'different initial states')
                n+=validate(row,log,data)
        except Exception as e:errors.append([row['id'],str(e)])
    return dict(episodes=len(rows),unique_initials=len(groups),success=sum(r['success'] for r in rows),
                decisions=sum(r['steps'] for r in rows),samples=n,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    out=audit(p.parse_args().root)
    print(json.dumps(out,ensure_ascii=False,indent=2))
    raise SystemExit(int(bool(out['errors'])))
