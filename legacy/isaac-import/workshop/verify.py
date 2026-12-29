"""Audit recorded physics, then feed it back to the original skill and process judge.
Does not rerun physics and does not infer success from video or policy replies.
"""
from pathlib import Path
import argparse,json,sys,subprocess,struct,tempfile
import numpy as np
from witness import audit_points
HERE=Path(__file__).resolve().parent
from inventory import fingerprint
sys.path.insert(0,str(HERE/'vendor'))
from benchmark.workshop.judge import grade, ORDER
read=lambda path:json.loads(path.read_bytes())
def check(ok,reason):
    if not ok:raise ValueError(reason)

def check_data(p,*,quick=False):
    meta=read(p/'backend.json')
    report=read(p/'case.json')
    check(meta['seed']==report['seed']==0 and meta['condition']==report['condition'],'trial identity')
    check(meta['device']==meta['line_device']==meta['dof_device']=='cuda:0' and meta['gpu_dynamics']
          and meta['pipeline'] and meta['broadphase'].lower()=='gpu' and abs(meta['physics_dt_s']-.002)<1.e-8,'GPU required')
    with np.load(p/'physics.npz',allow_pickle=False) as z:
        q,v,cmd,rate,flags=(z[name] for name in ('q','v','cmd','rate','flags'))
    n=len(q)
    check(bool(meta.get('quick',False))==quick,'smoke/full mismatch')
    if meta.get('track')=='historical_workshop_1_1':
        check(meta['sha256']==fingerprint(),'runtime source digest mismatch')
    else:
        # Only the three pinned pre-port recordings have no local runtime fingerprint.
        from inventory import sha
        name=report['condition']
        check(name in ('clean','compound','jam'),'unknown recording')
        archive=read(HERE/'examples'/(name+'.json'))
        check(sha(p/'case.json')==archive['physx']['source_sha256'] and
              sha(p/'backend.json')==archive['artifacts']['backend.json'],'unknown runtime')
        for file in ('physics.npz','contacts.npy','wide.mp4','frame_ticks.txt'):
            check(sha(p/file)==archive['artifacts'][file],'archived '+file)
    for a,w in ((q,31),(v,30),(cmd,20),(rate,20),(flags,10)):
        check(a.shape==(n,w) and np.isfinite(a).all(),'sensor matrix incomplete')
    check((n==80 if quick else n>80) and abs(n*.002-report['sim_s'])<.00001,'invalid clock')
    check(np.abs(np.linalg.norm(q[:,-4:],axis=1)-1).max()<1.e-4,'quaternion')
    ds=np.linalg.norm(np.diff(q[:,-7:-4],axis=0),axis=1)
    check(np.all(ds<.002+np.linalg.norm(v[1:,-6:-3],axis=1)*.002),'payload discontinuity')
    contacts=np.load(p/'contacts.npy',allow_pickle=False)
    check(contacts.ndim==2 and contacts.shape[1]==20 and np.isfinite(contacts).all(),'contact rows')
    check(np.all(contacts[1:,0]>=contacts[:-1,0]) and np.all(contacts[:,0]>=1)
          and np.all(contacts[:,0]<=n),'contact clock')
    ids=read(p/'ids.json')
    active=audit_points(contacts,ids,read(p/'geometry.json'),q)
    if meta['render']:
        ticks=np.loadtxt(p/'frame_ticks.txt',dtype=int)
        check(np.array_equal(ticks,np.arange(1,n+1,50)),'incomplete camera clock')
        check((p/'camera.txt').read_text().splitlines()==
              ['line' if q[k-1,16]>2.7 else 'aisle' for k in ticks],'camera map')
        import imageio_ffmpeg as ff
        count,t=ff.count_frames_and_secs(str(p/'wide.mp4'))
        check(count==len(ticks) and abs(count/10.-t)<.01,'missing camera frames')
    return report,q,v,cmd,rate,flags,active

def audit(p,*,quick=False):
    report,q,v,cmd,rate,flags,contacts=check_data(p,quick=quick)
    check(bool(report['steps'])!=quick,'empty run or non-empty probe')
    with tempfile.TemporaryDirectory(prefix='workshop_recheck_') as where:
        target=Path(where)
        call=[sys.executable,'-E','-s','-B','-u','-X','utf8',str(HERE/'controller.py'),str(target),report['condition'],str(int(quick))]
        with subprocess.Popen(call,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            try:
                check(proc.stdout.read(1)==b'G','no geometry')
                check(read(p/'geometry.json')==read(target/'geometry.json'),'geometry mismatch')
                for k in range(len(q)):
                    check(proc.stdout.read(1)==b'S',f'early end at step {k}')
                    outputs=np.frombuffer(proc.stdout.read(42*8),dtype='<f8')
                    check(np.array_equal(outputs[:20],cmd[k]) and np.array_equal(outputs[20:40],rate[k]),
                          f'unexplained command {k+1}')
                    pairs=sorted(contacts.get(k+1,()))
                    proc.stdin.write(np.r_[q[k],v[k]].astype('<f8').tobytes()+struct.pack('<H',len(pairs))+
                                     np.asarray(pairs,dtype='<i2').tobytes())
                    proc.stdin.flush()
                check(proc.stdout.read(1)==b'E' and proc.wait(timeout=15)==0,'truncated episode')
            finally:
                if proc.poll() is None:proc.terminate()
        check(read(target/'case.json')==report,'report disagrees with witness replay')
        with np.load(target/'physics.npz') as z:check(np.array_equal(flags,z['flags']),'contact flags')
    score=grade([r['truth'] for r in report['steps']])
    check(all(x==report['score'][k] for k,x in score.items()),'original judge mismatch')
    return report['score']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--quick',action='store_true',help='only accept 80-step startup probes')
    args=parser.parse_args()
    for folder in args.folders:
        score=audit(folder,quick=args.quick)
        if args.quick:print(folder,'smoke only · 80 steps · no grade')
        else:print(folder,json.dumps(score),flush=True)

