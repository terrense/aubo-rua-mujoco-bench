"""Run the original, unmodified workshop and compare the independent process scores."""
import argparse,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
from benchmark.workshop.__main__ import run
from benchmark.workshop.judge import grade
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('cases',nargs='*',default=['clean','compound','jam'],help='clean compound jam return_miss')
    a=p.parse_args()
    if any(c not in ('clean','compound','jam','return_miss') for c in a.cases):
        p.error('Unknown workshop condition')
    for c in a.cases:
        r=run(c,'018_microphone',0,a.out/c)
        g=grade([s['truth'] for s in r['steps']])
        assert all(v==r['score'][k] for k,v in g.items())
        print(c,r['final']['events'],g,flush=True)

