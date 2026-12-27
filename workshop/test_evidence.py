"""Regression checks using the committed CPU/GPU records, no live simulator.

python -B workshop/test_evidence.py runs/workshop-clean
Optionally pass one completed release case or current run directory as argv[1].
"""
from pathlib import Path
import copy,sys,unittest
import numpy as np
from verify import HERE,ORDER,grade,read,audit_points,check_data
from inventory import fingerprint,sha

folder=Path(sys.argv.pop(1)) if __name__=='__main__' and len(sys.argv)>1 else None
if __name__=='__main__' and folder is None:
    raise SystemExit('Provide the directory of a completed clean run')

@unittest.skipIf(folder is None,'requires an independently recorded clean run')
class Clean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=read(folder/'case.json')
        cls.samples=[s['truth'] for s in cls.case['steps']]
        cls.ids=read(folder/'ids.json')
        cls.geom=read(folder/'geometry.json')
        q=np.load(folder/'physics.npz')['q']
        cls.q=q
        cls.contact=np.load(folder/'contacts.npy',mmap_mode='r')
        cls.names=cls.ids['geom']

    def one(self,a,b):
        c=self.contact
        i=np.flatnonzero((c[:,3]==self.names.index(a))&(c[:,4]==self.names.index(b)))[0]
        return c[i:i+1].copy()

    def test_original(self):
        self.assertEqual(self.case['condition'],'clean')
        self.assertEqual(grade(self.samples)['milestones'],list(ORDER))
        self.assertTrue(grade(self.samples)['cycle'])
        check_data(folder)

    def test_missing_stage(self):
        s=copy.deepcopy(self.samples)
        for row in s:row['events'].pop('camera_seen',None)
        self.assertFalse(grade(s)['delivery'])

    def test_button_stroke(self):
        s=copy.deepcopy(self.samples)
        s[-1]['strokes_mm'][0]=3.9999
        self.assertIn('button witness inconsistent',grade(s)['violations'])

    def test_stop_limits(self):
        for value in (.253,.405):
            s=copy.deepcopy(self.samples)
            for x in s:
                if 'safe_stop' in x['events']:x['tray_m']=value
            self.assertNotIn('safe_stop',grade(s)['milestones'])

    def test_forged_pad(self):
        row=self.one('slice0','i10H_jaw0_pad')
        audit_points(row,self.ids,self.geom,self.q)
        row[0,4]-=1
        with self.assertRaisesRegex(ValueError,'projection'):
            audit_points(row,self.ids,self.geom,self.q)

    def test_forged_tray(self):
        row=self.one('slice0','tray')
        audit_points(row,self.ids,self.geom,self.q)
        row[0,7]+=.025
        with self.assertRaisesRegex(ValueError,'projection'):
            audit_points(row,self.ids,self.geom,self.q)

    def test_speculative_contact(self):
        row=self.one('slice0','tray')
        row[0,11:13]=.00025,0.
        self.assertEqual(audit_points(row,self.ids,self.geom,self.q),{})

    def test_invalid_normal(self):
        row=self.one('slice0','tray')
        row[0,8:11]=0.
        with self.assertRaisesRegex(ValueError,'normal'):
            audit_points(row,self.ids,self.geom,self.q)

    def test_invalid_sensor(self):
        row=self.one('slice0','tray')
        row[0,1]=-1
        with self.assertRaisesRegex(ValueError,'sensor index'):
            audit_points(row,self.ids,self.geom,self.q)

    def test_gap_in_history(self):
        s=copy.deepcopy(self.samples)
        s[-1]['events']['loaded']+=.001
        self.assertIn('event timeline inconsistent',grade(s)['violations'])

    def test_braking_without_optical(self):
        s=copy.deepcopy(self.samples)
        for x in s:x['optical']=False
        self.assertFalse(grade(s)['delivery'])

    def test_drift_after_placement(self):
        s=copy.deepcopy(self.samples)
        s[-1]['xyz_m'][0]+=.04
        self.assertFalse(grade(s)['delivery'])

    def test_unexpected_return(self):
        s=copy.deepcopy(self.samples)
        next(x for x in s if x['drive']==-1)['surface']='tray'
        self.assertIn('return before unloading',grade(s)['violations'])

    def test_source_files(self):
        m=read(folder/'backend.json')
        if m.get('track')=='historical_workshop_1_1':
            self.assertEqual(fingerprint(),m['sha256'])
        else:
            archived=read(HERE/'examples/clean.json')
            self.assertEqual(sha(folder/'backend.json'),archived['artifacts']['backend.json'])

if __name__=='__main__':
    unittest.main(verbosity=2)

