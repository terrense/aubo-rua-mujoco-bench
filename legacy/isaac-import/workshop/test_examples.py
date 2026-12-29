"""CPU witness regression. Standard library, no Kit/MuJoCo/remote calls."""
import copy,json,math,sys,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'vendor'))
from inventory import fingerprint,sha
from benchmark.workshop.judge import grade,ORDER

SAMPLE=HERE/'examples'
CASES=('clean','compound','jam')
ENGINES=('physx','mujoco')

def load(c):
    return json.loads((SAMPLE/(c+'.json')).read_bytes())

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def regrade(case):
    steps=case['steps']
    require(len(steps)>0,'empty episode')
    last=case['initial']['time']
    for i,s in enumerate(steps,1):
        require(s['step']==i,'step sequence')
        require(abs(last-s['t0'])<1.e-7 and s['t1']>=s['t0'] and
                abs(s['t1']-s['truth']['time'])<1.e-7,'skill clock')
        last=s['t1']
    require(abs(last-case['sim_s'])<1.e-7 and case['final']==steps[-1]['truth'],'terminal mismatch')
    result=grade([x['truth'] for x in steps])
    jam=case['condition']=='jam'
    result['protocol_ok']=bool(result['safe_stop' if jam else 'cycle']
                               and case['finish']['claimed'] is (not jam)
                               and not case['finish']['termination'])
    return result

class Examples(unittest.TestCase):
    def setUp(self):
        self.samples=[s['truth'] for s in load('clean')['physx']['steps']]

    def test_pinned_inputs(self):
        digests=fingerprint()
        self.assertEqual(digests['vendor/benchmark/workshop/judge.py'],
                         '6e52a5da34c8452e43b76207c241d3f9fe47e423c74c3ed9e1b6784dc0861f0e')
        entries=json.loads((SAMPLE/'checksums.json').read_bytes())
        self.assertEqual(set(entries),{c+'.json' for c in CASES})
        for filename,digest in entries.items():
            self.assertEqual(sha(SAMPLE/filename),digest,filename)

    def test_all_archived_scores(self):
        for name in CASES:
            row=load(name)
            for engine in ENGINES:
                c=row[engine]
                self.assertEqual((c['condition'],c['seed'],c['item']),(name,0,'018_microphone'))
                score=regrade(c)
                self.assertEqual(score,c['score'])
                self.assertTrue(score['protocol_ok'])
                self.assertEqual(score['delivery'],name!='jam')
                self.assertEqual(score['cycle'],name!='jam')
                self.assertEqual(score['safe_stop'],name=='jam')
                self.assertEqual(score['milestones'],list(ORDER[:5] if name=='jam' else ORDER))
            self.assertEqual(row['camera_frames'],math.ceil(row['physx']['sim_s']*10))

    def test_paired_skills_and_reset_digests(self):
        for engine in ENGINES:
            self.assertEqual(len({load(c)[engine]['reset_sha256'] for c in CASES}),1)
        for name in CASES:
            row=load(name)
            self.assertEqual(*[[s['capability'] for s in row[e]['steps']] for e in ENGINES])
            self.assertEqual(*[row[e]['faults'] for e in ENGINES])

    def test_compound_recovery(self):
        for engine in ENGINES:
            case=load('compound')[engine]
            self.assertEqual(case['faults'],['parking','start_miss','camera','stop_miss'])
            ev=case['final']['events']
            self.assertNotIn('signal',ev)
            self.assertLess(ev['camera_seen'],ev['camera_query'])
            self.assertLess(ev['camera_query'],ev['forward_stop'])

    def test_jam_cannot_claim_delivery(self):
        c=load('jam')['physx']
        c['finish']['claimed']=True
        self.assertFalse(regrade(c)['protocol_ok'])
        self.assertFalse(regrade(c)['delivery'])

    def test_dropped_skill(self):
        c=load('clean')['physx']
        c['steps'].pop(2)
        with self.assertRaisesRegex(ValueError,'sequence'):
            regrade(c)

    def test_tampered_clock(self):
        c=load('clean')['physx']
        c['steps'][3]['t1']+=.002
        with self.assertRaisesRegex(ValueError,'clock'):
            regrade(c)

    def test_false_button(self):
        self.samples[-1]['strokes_mm'][0]=3.999
        self.assertIn('button witness inconsistent',grade(self.samples)['violations'])

    def test_strict_stop_boundaries(self):
        for limit in (.253,.405):
            s=copy.deepcopy(self.samples)
            for row in s:
                if 'safe_stop' in row['events']:row['tray_m']=limit
            self.assertNotIn('safe_stop',grade(s)['milestones'])

    def test_missing_optical(self):
        for row in self.samples:row['optical']=False
        self.assertFalse(grade(self.samples)['delivery'])

    def test_unexpected_return(self):
        next(r for r in self.samples if r['drive']==-1)['surface']='tray'
        self.assertIn('return before unloading',grade(self.samples)['violations'])

    def test_residual_drive(self):
        s=[r['truth'] for r in load('jam')['physx']['steps']]
        s[-1]['drive']=1
        self.assertFalse(grade(s)['safe_stop'])
        self.assertIn('residual drive',grade(s)['violations'])

    def test_premature_release(self):
        self.samples[-1]['stable_s']=.499
        self.assertFalse(grade(self.samples)['delivery'])

    def test_terminal_drift(self):
        self.samples[-1]['xyz_m'][0]+=.04
        self.assertFalse(grade(self.samples)['cycle'])

if __name__=='__main__':
    unittest.main(verbosity=2)

