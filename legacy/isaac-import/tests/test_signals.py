"""Public CPU regressions using only frozen traces and in-memory copies."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from paired_isaac.signals import check, evaluate
from paired_isaac.signals.core import ROOT, Tape, first, runs, tail, longest, validate_clock
from paired_isaac.signals.bench import hold
from paired_isaac.signals.logistics import scan_counts, switch_edges
from paired_isaac.signals.transfer import is_pad, ownership
from paired_isaac.signals.packaging import dwell
from paired_isaac.signals.negative import test_copy as run_copy

LIVE=ROOT/"qualification/live08"


def synthetic(overlap=40):
    k=1+50+overlap+50+250
    a=np.arange(k)
    g=(a>=1)&(a<51+overlap)
    r=(a>=51)&(a<k-250)
    false=np.zeros(k,bool)
    return dict(g=g,r=r,gt=g.copy(),rt=r.copy(),air=g|r,high=g|r,
                stable=a>=k-250,target=a>=k-250,cart=a==0,a=false.copy(),
                b=a>=k-250,other=false.copy(),collision=false.copy(),drop=false.copy())


class Boundaries(unittest.TestCase):
    def test_single_tick(self):
        pulse=[False,True,False,True]
        self.assertEqual((first(pulse),longest(pulse),tail(pulse)),(1,1,1))
        self.assertEqual(runs(pulse),[(1,2),(3,4)])
        self.assertEqual(dwell(pulse,1),1)
        self.assertIsNone(dwell(pulse,2))
        self.assertEqual(switch_edges([0,.004,.005,0,.004],[0,1,1,0,1]),[1,4])

    def test_100_gap_100(self):
        mask=np.repeat([True,False,True],100)
        for n in (170,175):
            h=hold(mask,mask,n)
            self.assertEqual((h["longest"],h["total"],h["accepted"]),(100,200,None))
            for dt in (-1,0,1):
                x=np.ones(n+dt,bool)
                self.assertEqual(hold(x,x,n)["accepted"] is not None,dt>=0)

    def test_onsets_and_second_attempt(self):
        for skew in (19,20,21):
            x=np.arange(200)
            self.assertEqual(bool(hold(x>=0,x>=skew,175,20)["accepted"]),skew<=20)
        x=np.arange(420)
        m=hold((x<200)|(x>=220),((x>=21)&(x<200))|(x>=230),175,20)
        self.assertEqual(m["attempts"],[(21,200,21),(230,420,10)])
        self.assertEqual(m["accepted"],(230,420,10))

    def test_scanning(self):
        split=np.arange(251)!=125
        self.assertEqual(scan_counts(split),dict(longest=125,total=250))
        for dt in (-1,0,1):
            self.assertEqual(scan_counts(np.ones(250+dt,bool))["longest"]>=250,dt>=0)

    def test_handoff_thresholds(self):
        valid=synthetic()
        done,ticks,bad=ownership(**valid)
        self.assertEqual(list(done),["giver","cohold","receiver","placed"])
        self.assertEqual(list(ticks.values()),[50,40,50,250])
        self.assertEqual(bad,[])
        for n in (39,40,41):
            d=ownership(**synthetic(n))[0]
            self.assertEqual("cohold" in d,n>=40)
        for name,index,value in (("r",70,False),("target",-120,False),("stable",-1,False),
                                 ("g",20,False),("a",40,True),("drop",70,True)):
            arr=synthetic()
            arr[name][index]=value
            stages,_,violations=ownership(**arr)
            self.assertTrue(bool(violations) or len(stages)<4,name)

    def test_pad_boundary_projection(self):
        boxes=tuple(np.array(x) for x in ((0,0,.1675),(.0125,.005,.0115),(0,0,.129),(.009,.004,.027)))
        for p,value in (((0,.00549,.17),True),((0,.00551,.17),False),
                        ((0,0,.156),False),((0,.004,.129),False)):
            self.assertEqual(is_pad(np.array(p),None,0,*boxes),value)
        p=np.array([-.01250255627,.00550750853,.17900732551])
        n=np.array([.00621208,-.99985965,-.01555664])
        self.assertTrue(is_pad(p,n,.00050703436,*boxes))
        self.assertFalse(is_pad(p,-n,.00050703436,*boxes))
        self.assertFalse(is_pad(p,n,.0011,*boxes))

    def test_axis(self):
        validate_clock({"tick":np.arange(4)},4,False)
        for a in ((1,2,3,4),(0,1,1,3),(0,1,3),(0,2,1,3),(0.,1.,2.,3.)):
            with self.assertRaises(ValueError):
                validate_clock({"tick":np.array(a)},4,False)
        with self.assertRaises(FileNotFoundError):
            validate_clock({},4,False)
        with self.assertRaises(ValueError):
            validate_clock({"tick":np.arange(3),"belt_drive":np.array([0,1,2])},3,False)


class Archive(unittest.TestCase):
    def test_handoff_labels(self):
        r=check(LIVE/"B01")
        self.assertTrue(r["passed"])
        self.assertEqual(r["metrics"]["cohold_ticks"],259)
        self.assertEqual(r["metrics"]["placed_ticks"],1227)
        old=check(ROOT/"qualification/live03/B01")
        self.assertTrue(old["flags"]["legacy_step_end"])
        self.assertTrue(old["passed"])
        self.assertGreater(old["metrics"]["jaw_changes"],0)
        self.assertFalse(old["metrics"]["archived_labels"]["checks"]["no_forbidden"])
        e=check(ROOT/"qualification/live05/E02")
        self.assertTrue(e["passed"])
        self.assertEqual(e["metrics"]["first_jaw_change"],(994,114,115))

    def test_hold_strict_thresholds(self):
        for code in ("A04","H06"):
            t=Tape(LIVE/code)
            r=evaluate(t)
            self.assertTrue(r["passed"])
            q=t.q[:,16:]
            if code=="A04":
                q[q>.010]=.010
            else:
                span=r["metrics"]["target_m"]
                q[abs(q-span)<.005]=np.nextafter(span+.005,np.inf)
            self.assertFalse(evaluate(t)["checks"]["continuous_hold"])

    def test_legacy_cameras(self):
        for code in ("B03","B04","B05","B06"):
            r=check(ROOT/"qualification/live03"/code)
            self.assertTrue(r["flags"]["legacy_camera"])
            self.assertTrue(all(r["metrics"]["overhead_visible_start_end"]))
            self.assertFalse(r["metrics"]["legacy_zero_matrix_visible"])
            self.assertFalse(r["checks"]["payload_grasped"])
        for code,k in (("D02",13524),("D03",4544)):
            r=check(ROOT/"qualification/live03"/code)
            self.assertEqual(r["metrics"]["reprojected_rim_first"],k)
            self.assertEqual((k+1)%5,0)
            self.assertIsNone(r["checks"]["observed_rim"])

    def test_hard_switch(self):
        old=check(ROOT/"qualification/live04/H04")
        self.assertFalse(old["checks"]["stroke_difference"])
        t=Tape(LIVE/"H04")
        self.assertIsNone(evaluate(t)["passed"])
        t.data["hard_side"]=np.array([1],np.int8)
        t.data["hard_tick"]=np.array([t.n-1],np.int64)
        self.assertTrue(evaluate(t)["passed"])
        t.data["hard_tick"][0]=1
        self.assertFalse(evaluate(t)["passed"])
        t.data["hard_tick"][0]=t.n-1
        t.data["hard_side"][0]=0
        self.assertFalse(evaluate(t)["passed"])

    def test_spring_lever(self):
        self.assertFalse(check(ROOT/"qualification/live06/F02")["checks"]["held_through_cross"])
        t=Tape(LIVE/"F02")
        self.assertTrue(evaluate(t)["passed"])
        now=evaluate(t)["metrics"]["completion_ticks"]["cross"]
        t.q[now,16]=np.radians(64.99)
        self.assertFalse(evaluate(t)["checks"]["held_through_cross"])

    def test_surface_pressure(self):
        r=check(LIVE/"F05")
        self.assertEqual(r["metrics"]["payload_src_contact_ticks"],41)
        self.assertEqual(r["metrics"]["payload_src_positive_load_ticks"],32)
        self.assertFalse(r["checks"]["payload_route"])

    def test_grip_zones_and_order(self):
        r=check(LIVE/"B03")
        self.assertTrue(r["checks"]["correct_halves"])
        self.assertTrue(check(LIVE/"B05")["checks"]["regrip"])
        self.assertTrue(check(LIVE/"B06")["checks"]["cross_together"])
        ordered=check(LIVE/"B04")
        self.assertIsNone(ordered["checks"]["order_read_after_transfer"])
        self.assertLess(abs(ordered["metrics"]["actual_degrees"]-ordered["metrics"]["expected_degrees"]),3.)

    def test_other_bench(self):
        for code in ("A01","A02","A03","A05","A06","H01","H03","H05"):
            with self.subTest(code=code):
                self.assertTrue(check(LIVE/code)["passed"])

    def test_semantics_and_integrity(self):
        for code,change,rule in (("B01","wrong_position_one_tick","placed"),
                                 ("A04","split_hold","continuous_hold"),
                                 ("C04","scale_bias","weight_accuracy"),
                                 ("H02","heavy_shift","heavy_retained")):
            row=run_copy(LIVE/code,change,rule)
            self.assertTrue(row["semantic_reject"] and row["integrity_reject"])

    def test_structure_without_expert(self):
        runs_dir=ROOT/"runs"
        runs_dir.mkdir(exist_ok=True)
        src=LIVE/"A04"
        with tempfile.TemporaryDirectory(dir=runs_dir,prefix="signals-") as tmp:
            p=Path(tmp)/"A04"
            p.mkdir()
            info=json.loads((src/"input.json").read_bytes())
            backend=json.loads((LIVE/"backend.json").read_bytes())
            (p/"end.json").write_bytes((src/"end.json").read_bytes())
            (p/"input.json").write_text(json.dumps(info))
            (p.parent/"backend.json").write_text(json.dumps(backend))
            with np.load(src/"physics.npz") as a:
                d={k:a[k] for k in a.files}
            d["tick"]=np.arange(len(d["q"]))
            np.savez(p/"physics.npz",**d)
            self.assertTrue(check(p)["passed"])
            for field,index,value in (("contacts",(0,1),9999),("q",(1,0),np.nan),
                                      ("tick",10,11),("detail",(0,4),0),
                                      ("contacts",(0,4),10)):
                x=d[field].copy()
                x[index]=value
                np.savez(p/"physics.npz",**{**d,field:x})
                self.assertEqual(check(p)["status"],"invalid")
            np.savez(p/"physics.npz",**d)
            (p/"backend.json").write_bytes((p.parent/"backend.json").read_bytes())
            (p.parent/"backend.json").unlink()
            self.assertTrue(check(p)["passed"])
            info["offset_m"][0]+=8.
            (p/"input.json").write_text(json.dumps(info))
            self.assertEqual(check(p)["status"],"invalid")
            (p/"input.json").write_bytes((src/"input.json").read_bytes())
            backend["pipeline"]=False
            (p.parent/"backend.json").write_text(json.dumps(backend))
            self.assertEqual(check(p)["status"],"invalid")


if __name__=="__main__":
    unittest.main()
