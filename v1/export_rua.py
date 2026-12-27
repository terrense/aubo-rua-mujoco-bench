"""Build one supervised skill decision per line. Keep scenario / scoring metadata separate."""
import argparse, json
from pathlib import Path
from rua import Expert

EFFECT={
'observe':'观测物体并计算本次抓点', 'pick':'按上一次定位闭合夹爪', 'verify_grasp':'核验双指持续接触',
'present':'递至空中交接位置并保持', 'stage':'放在桌面 A 并撤离', 'retreat':'空抓后张爪并撤离',
'release':'确认接收臂夹稳后释放并撤离','deliver':'送到桌面 B 并放开',
'verify_delivery':'核验交接顺序和最终放置','finish':'停止回合并报告结果'}
SYSTEM=('你控制仿真中的 i10H（递出）和 i5H（接收）。每步只输出一个 JSON 对象，包含 skill、action、args、reason。'
        'skill 为 aubo。args 包含 arm（i10H、i5H 或 system）、object_id、route、retry（该臂已开始的重试次数）。'
        'finish 另需 outcome 和 success。reason 为简短的动作依据。完成回执不代表物理成功。'
        '最多重试一次。状态未知时停止，只有核验交付通过才能报告成功。可用动作如下。'
        + '。'.join(f'{k} {v}' for k,v in EFFECT.items())+'。')
def compact(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def action(raw):
    return dict(skill='aubo',action=raw['skill'],args=dict(arm=raw['arm'],**raw['args']),reason=raw['reason'])
def registry():
    specs={}
    for name,effect in EFFECT.items():
        args={'arm':'i10H | i5H | system','object_id':'string','route':'direct | relay','retry':'integer'}
        if name=='finish':args.update(outcome='success | failure | unknown',success='boolean | null')
        specs['aubo.'+name]=dict(required=list(args),args=args,risk='simulation_only',requires_confirmation=False,effect=effect)
    return dict(version='1.0.0',description='MuJoCo 双臂仿真技能，仅供离线决策训练和验证。',actions=specs)
def build(root,dest,reg):
    if not (root/'results.json').exists():return 0
    n=0
    rows=json.loads((root/'results.json').read_text(encoding='utf8'))
    with dest.open('w',encoding='utf8') as out, dest.with_suffix('.index.jsonl').open('w',encoding='utf8') as meta:
        for row in rows:
            expert=Expert(row['route'],row['object_id'])
            history=[]
            for line in (root/row['log']).read_text(encoding='utf8').splitlines():
                step=json.loads(line)
                obs=step['observation']
                if set(obs)!={'instruction','last_result'} or expert.decide(obs)!=step['action']:
                    raise ValueError('observation or replay mismatch')
                # Nothing from the current result, simulator evidence, or condition enters the prompt.
                x=dict(instruction=obs['instruction'],object_id=row['object_id'],route=row['route'],
                       previous=history)
                if (history[-1]['result'] if history else None)!=obs['last_result']:raise ValueError('bad history')
                y=action(step['action'])
                assert set(y['args'])==set(reg['actions']['aubo.'+y['action']]['required'])
                msgs=[dict(role='system',content=SYSTEM),dict(role='user',content=compact(x)),
                      dict(role='assistant',content=compact(y))]
                out.write(compact(dict(messages=msgs))+'\n')
                n+=1
                meta.write(compact(dict(line=n,episode_id=row['id'],step=step['step'],t0=step['t0'],t1=step['t1']))+'\n')
                history.append(dict(action=y,result=step['result']))
    return n

def main(root):
    dest=root/'rua'
    dest.mkdir(exist_ok=True)
    reg=registry()
    (dest/'aubo_skills.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2),encoding='utf8')
    print('matrix decisions:',build(root,dest/'sft.jsonl',reg))
    print('control decisions:',build(root/'controls',dest/'stops.jsonl',reg))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
