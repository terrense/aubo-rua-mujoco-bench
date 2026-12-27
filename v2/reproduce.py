"""Run a new benchmark without changing the included reference run."""
import datetime, subprocess, json, sys, os, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def invoke(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],check=True,cwd=ROOT)
def verify(root):
    import base_audit,line_audit
    result={}
    for name,module in [('base',base_audit),('line',line_audit)]:
        if not (root/name/'results.json').exists():continue
        result[name]=module.audit(root/name)
        print(json.dumps(result[name],ensure_ascii=False))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['demo','all'],default='demo')
    p.add_argument('--videos',action='store_true',help='render the 14 microphone examples')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--audit',type=Path)
    a=p.parse_args()
    os.chdir(ROOT)
    if a.audit:
        out=verify(a.audit)
        if not out:raise ValueError('no runs in this folder')
        raise SystemExit(int(any(r['errors'] for r in out.values())))
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root=Path('reruns')/stamp
    root.mkdir(parents=True,exist_ok=False)
    print('Saving to',root.resolve(),flush=True)
    for sub,script,seed in [('base','baseline.py','2'),('line','line_run.py','0')]:
        arg=[] if a.suite=='all' else ['--item','018','--seed',seed]
        invoke(script,'--jobs',a.jobs,'--out',root/sub,*arg)
    invoke('export_data.py',root)
    invoke('web_report.py',root)
    audit=verify(root)
    (root/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    if a.videos:
        invoke('replay.py',root,'--jobs',min(a.jobs,3))
        invoke('web_report.py',root)
    print('Report:',(root/'index.html').resolve(),flush=True)
    if any(s['errors'] for s in audit.values()):print('Some sampled trajectories did not meet the reference checks. Inspect audit.json.')
