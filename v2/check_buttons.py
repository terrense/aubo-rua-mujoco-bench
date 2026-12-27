"""Bench test only. Load once, press the same side twice, then the other side twice."""
from line_run import Line, ITEMS, model_for
import json

def check():
    item=next(x for x in ITEMS if x['object_id']=='018_microphone')
    e=Line(model_for(item),item,0,'clean')
    e.attempt=[0,0]
    result=None
    for _ in range(12):
        a=e.expert.decide(dict(last_result=result))
        if a['skill']=='press_start':break
        e.issue=None
        result=e.perform(a)
    assert e.unloaded
    out=[]
    for i in [0,0,1,1]:
        depth=e.press(i)
        s=e.status(i)
        assert depth>4 and s['reset']
        out.append(dict(side=['left','right'][i],stroke_mm=depth,**s))
    assert [x['green'] for x in out]==[True,False,True,False]
    assert [x['moving'] for x in out]==[True,False,True,False]
    assert e.presses==[2,2] and not e.errors
    return out
if __name__=='__main__':print(json.dumps(check(),indent=2))
