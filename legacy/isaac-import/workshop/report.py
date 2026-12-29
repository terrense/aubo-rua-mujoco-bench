"""Create local audited workshop comparison from the completed sources."""
from pathlib import Path
import argparse,json,shutil,hashlib
from verify import audit,read,HERE,ORDER,grade,check
from metrology import pair,grip_evidence

CASES=('clean','compound','jam')
LABEL=['调度 AGV','整车入框','左臂抬离车厢','托盘装载确认','实体键正送','工件完全过窗','相机看到盘沿','实体键停带','光学与停带确认','右臂抬离托盘','B 台放稳','交付复核','左臂回程待命','空盘反送','空盘过窗','接近原位','实体键停回程','托盘归位','全程验收']

def summary(folder):
    row=read(folder/'case.json')
    last=row['final']
    checks=[s for s in row['steps'] if s['capability']=='station.panel' and s['result'].get('skill')=='check_stop']
    check(all(v==row['score'][k] for k,v in grade([r['truth'] for r in row['steps']]).items()),'grade mismatch')
    off=next((s['truth']['tray_m'] for s in checks if s['result']['stopped']),None)
    return dict(steps=len(row['steps']),duration=row['sim_s'],events=last['events'],score=row['score'],
                strokes=last['strokes_mm'],clearance=last['min_clearance_m'],z=last['xyz_m'][2],stop=off,
                tray=last['tray_m'],final=last['xyz_m'],warnings=row['faults'],
                actions=[dict(t=s['t0'],to=s['t1'],a=s['capability'],result=s['result']) for s in row['steps']])

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1048576):h.update(block)
    return h.hexdigest()

def make(source,base,out):
    """Validate and copy fresh results. Archive failed trials without replacing any."""
    if any(out.resolve().is_relative_to(x.resolve()) for x in [source,base]):
        raise ValueError('Choose a report directory outside the input folders')
    dest=out/'results'
    check(not out.exists(),'Destination already exists')
    signatures=[]
    report={}
    for name in CASES:
        folder=source/name
        print(name,audit(folder),flush=True)
        meta=read(folder/'backend.json')
        check(meta['render'] and meta['condition']==name,'missing video or wrong case')
        signatures.append(meta['sha256'])
        report[name]=dict(physx=summary(folder),mujoco=summary(base/name),comparison=pair(folder,base/name),grip=grip_evidence(folder))
    check(all(s==signatures[0] for s in signatures),'inconsistent code')
    # audit already checks original, pre-port recordings by exact archival file digest.
    if meta.get('track')=='historical_workshop_1_1':
        from inventory import fingerprint
        check(fingerprint()==signatures[0],'source changed after run')
    for name in CASES:
        shutil.copytree(source/name,dest/name)
        shutil.copyfile(base/name/'case.json',dest/name/'mujoco.json')
        shutil.copyfile(base/name/'motion.npz',dest/name/'mujoco.npz')
        (dest/name/'comparison.json').write_text(json.dumps(report[name]['comparison'],indent=2),encoding='utf8')
    (dest/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    hashes={f.relative_to(dest).as_posix():digest(f) for f in sorted(dest.rglob('*')) if f.is_file()}
    (dest/'files.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
    publish(out)

def publish(out):
    result=read(out/'results/comparison.json')
    evidence=json.dumps(dict(cases=result,stages=list(zip(ORDER,LABEL))),ensure_ascii=False).replace('<',r'\u003C')
    html=(HERE/'template.html').read_text(encoding='utf-8-sig').replace('__AUDITED__',evidence)
    (out/'index.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='directory of three complete RTX GPU runs')
    p.add_argument('--base',type=Path,required=True,help='directory of three independent CPU runs')
    p.add_argument('--out',type=Path,required=True,help='new report directory')
    a=p.parse_args()
    make(a.source,a.base,a.out)
