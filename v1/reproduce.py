"""Fresh, isolated replay of the simulation pipeline. Never overwrites the shipped run."""
import argparse, datetime, os, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def call(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=HERE,check=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=['demo','all'],default='demo')
    parser.add_argument('--videos',choices=['none','demo','all'],default='demo')
    parser.add_argument('--jobs',type=int,default=2)
    a=parser.parse_args()
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root=Path('reruns')/stamp
    (HERE/root).mkdir(parents=True,exist_ok=False)
    print('New run:',HERE/root,flush=True)
    call('run.py','--item','018' if a.suite=='demo' else 'all','--jobs',a.jobs,'--out',root)
    call('controls.py',root)
    call('export_rua.py',root)
    call('report.py',root)
    call('audit.py',root,'--save')
    if a.videos!='none':
        if a.suite=='all':call('gallery.py',root)
        if a.videos=='demo':
            call('render.py',root,'--jobs',min(2,a.jobs))
        else:
            call('render.py',root,'--item','all','--condition','all','--fps','10','--jobs',min(3,a.jobs))
            call('render.py',root/'controls','--condition','persistent','--jobs',min(2,a.jobs))
    call('report.py',root)
    print('Open',HERE/root/'index.html')
if __name__=='__main__':main()
