"""Unrecoverable sensor error, kept separate from the transient-error matrix."""
import argparse, json
from pathlib import Path
from run import Episode, ITEMS, model_for

def main(root):
    dest=root/'controls'
    dest.mkdir(exist_ok=True)
    rows=[]
    for route in ['direct','relay']:
        eid='018_microphone__'+route+'__fault'
        if not (root/'logs'/(eid+'.jsonl')).exists():continue
        transient=[json.loads(s) for s in (root/'logs'/(eid+'.jsonl')).read_text(encoding='utf8').splitlines()]
        item=next(it for it in ITEMS if it['object_id']=='018_microphone')
        bad=Episode(model_for(item),item,route,'persistent')
        row=bad.run(dest)
        # Both runs have the same observed history through retreat. The second
        # sensor reading differs. The controller never reads the condition.
        assert [s['action'] for s in bad.traces[:9]]==[s['action'] for s in transient[:9]]
        assert [s['result'] for s in bad.traces[:8]]==[s['result'] for s in transient[:8]]
        misses=[s for s in bad.traces if s['result'].get('held') is False]
        assert len(misses)==2 and bad.expert.outcome=='failure' and not row['success']
        assert not any(s['action']['skill'] in ('release','deliver') for s in bad.traces)
        if route=='direct':assert bad.grip==(True,False) and bad.surf=='air'
        else:assert bad.grip==(False,False) and bad.surf=='table_A'
        row['expected_stop']=True
        rows.append(row)
        print(row['id'],len(misses),'misses, stopped as expected.',bad.grip,bad.surf)
    if rows:(dest/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    else:print('No microphone fault trial available for pairing.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
