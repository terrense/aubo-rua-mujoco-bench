"""Cross-check the two policies' start states, public views, decisions and receipts, without a network call."""
from pathlib import Path
import json, hashlib, csv, re, argparse, sqlite3
import numpy as np

def read(f):return json.loads(f.read_text(encoding='utf8'))
def ensure(v,why):
    if not v:raise ValueError(why)
def check_files(root):
    original=root/'upstream'
    manifest=read(original/'sources.json')
    for p,expected in manifest['files'].items():
        b=(original/p).read_bytes()
        ensure(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected,p)
    return len(manifest['files'])
def main(root, check_only=False):
    source_count=check_files(root)
    ids=set()
    total_in=total_out=total_actions=initial_matches=0
    waits=[];stops=[];rows=[]
    rules={(r['route'],r['condition']):r for r in read(root/'rules/episodes.json')}
    for group in ['deepseek','probe']:
        data=read(root/group/'episodes.json')
        for r in data:
            route,c=r['route'],r['condition']
            ref=rules[route,c]
            slug=route+'__'+c
            d,reference=root/group/slug,root/'rules'/slug
            log=read(d/'steps.json')
            receipts=read(d/'receipts.json')
            calls=[json.loads(l) for l in (d/'inference.jsonl').read_text(encoding='utf8').splitlines()]
            ensure(len(log)==len(receipts)==r['turns'],slug)
            ensure(len(calls)==r['api_ok']==r['model_calls'],slug)
            with np.load(d/'motion.npz') as z,np.load(reference/'motion.npz') as base:
                ensure(np.array_equal(z['qpos'][:8],base['qpos'][:8]),slug+' reset mismatch')
                initial_matches+=1
                if r['delivered']:
                    ensure(np.all(z['flags'][-24:,2]==3) and not z['flags'][-24:,:2].any(),slug+' not released on B')
                    goal=.825 if route=='conveyor' else .385
                    ensure(abs(float(z['qpos'][-1,-7])-goal)<.026 and abs(z['qpos'][-1,-6])<.022,slug+' target')
                    ensure(r['claimed_success'] and r['physics_success'] and not r['errors'] and r['outcome']['success'] is True,slug+' verdict')
            for i,call in enumerate(calls):
                ensure(call['model_returned']=='deepseek-flash' and call['response_id'] not in ids,slug+' response mismatch')
                ids.add(call['response_id'])
                req=call['request']
                ensure(not re.search(r'"(condition|seed|faults|oracle|ground_truth|suggested_action|evidence|symptom|reward|hidden|score)"\s*:',json.dumps(req)),slug+' hidden data')
                ensure(req['view']['payload']['history']==[dict(capability=s['capability'],result=s['result']) for s in log[:i]],slug+' history')
                waits.append(call['wait_s'])
                total_in+=call['usage']['prompt_tokens'];total_out+=call['usage']['completion_tokens']
                if i>=len(log):continue
                step=log[i]
                answer=json.loads(call['response'])
                ensure(answer['capability']==step['capability'] and not answer.get('arguments'),slug+' wrong action')
                ensure(receipts[i]['result']==step['result'] and receipts[i]['command_id']==step['command_id'],slug+' receipt')
                ensure(step['result']['status']!='unknown' or i==len(log)-1,slug+' unknown proceeded')
                total_actions+=1
                if step['capability']=='i5h.press' and not any(x['capability']=='i5h.press' for x in log[:i]):
                    arrived=r['events'].get('camera_seen')
                    if arrived is not None:
                        after=next((j for j,s in enumerate(log) if s['t1']>=arrived),None)
                        if after is not None and after<i:
                            stops.append({'id':slug,'wait_s':round(sum(x['wait_s'] for x in calls[after+1:i+1]),3)})
            rows.append(dict(batch=group,case=slug,deepseek=int(r['delivered']),script=int(ref['delivered']),
                observations=' + '.join(dict.fromkeys(r['faults'])),executions=r['turns'],script_executions=ref['turns'],
                refused=r['refusals'],api_calls=r['model_calls'],inference_s=r['elapsed_inference_s'],
                end=r['loop_failure'] or ('delivered' if r['delivered'] else 'unfinished'),
                stall_stopped=r['stopped_on_stall'],script_stall_stopped=ref['stopped_on_stall']))
    stats=dict(upstream_git_blobs=source_count,paired_initial_states=initial_matches,model_calls=len(ids),
               submitted_actions=total_actions,rejections=sum(x['refused'] for x in rows),prompt_tokens=total_in,
               completion_tokens=total_out,median_api_s=round(float(np.median(waits)),3),p95_api_s=round(float(np.percentile(waits,95)),3),
               decision_wait_to_first_stop=stops)
    print(json.dumps(stats,ensure_ascii=False))
    if check_only:
        ensure(stats == read(root/'audit.json'), 'archived statistics changed')
        with (root/'comparison.csv').open(encoding='utf-8-sig',newline='') as f:
            ensure(list(csv.DictReader(f))==[{k:('' if v is None else str(v)) for k,v in row.items()} for row in rows], 'archived comparison changed')
        return
    (root/'audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    with (root/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    p.add_argument('--check-only', action='store_true',help='Compare, never write to the archive.')
    args=p.parse_args()
    main(args.root, args.check_only)

