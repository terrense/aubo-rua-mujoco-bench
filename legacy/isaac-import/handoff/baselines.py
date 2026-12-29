"""Two observation-only clients. Only Fixed-7 belongs to the blind comparison."""
import sys
from interface import *
def decide(obs,name):
    h=obs['history']
    action=SKILLS[len(h)] if len(h)<len(SKILLS) else 'abort'
    if name=='feedback':
        if h and h[-1] in ('pick','close_receiver'):
            i=int(h[-1]=='close_receiver')
            if max(obs['load_N'][2*i:2*i+2])<.2 and h.count(h[-1])==1:return h[-1]
        seen=list(dict.fromkeys(h))
        return SKILLS[len(seen)] if len(seen)<len(SKILLS) else 'abort'
    if name!='fixed':raise ValueError('unknown policy')
    return action
def answer(raw,name):
    x=json.loads(raw)
    return dict(request_id=x['request_id'],action=decide(x,name),evidence=dict(input_sha256=sha(raw),inference_ms=0.,algorithm=name))
if __name__=='__main__':
    for line in sys.stdin.buffer:
        sys.stdout.buffer.write(wire(answer(line.rstrip(b'\r\n'),sys.argv[1]))+b'\n')
        sys.stdout.buffer.flush()
