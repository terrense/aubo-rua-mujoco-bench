"""Structural and physics regressions for the phase-three qualification set."""
import unittest
from copy import deepcopy

import numpy as np
import mujoco as mj

from benchmark.stage3 import bench, parts
from benchmark.stage3.audit import inspect_group, coverage
from benchmark.stage3.run import CODES, DEST, VALID, ids, load, pathof, mark, episode


def reference(c,s):
    return load(pathof(DEST,c,(s-1000)//10,s))


class Qualification(unittest.TestCase):
    def test_matrix(self):
        keys=list(ids())
        self.assertEqual(len(CODES),48)
        self.assertEqual(len(set(keys)),2400)
        for code in CODES:
            for layout in range(5):
                self.assertEqual(sorted(s for c,l,s in keys if c==code and l==layout),
                                 list(range(1000+10*layout,1010+10*layout)))

    def test_inventory_all_held_and_released(self):
        refs=[load(pathof(DEST,*key)) for key in ids(["A01","H02","A06","H01"])]
        direct=coverage(refs)
        self.assertEqual({d["id"] for d in direct},VALID)
        self.assertEqual(len(direct),100)
        self.assertTrue(all(d["second_task"] in ("A06","H01") and d["second_lift_mm"]>78 for d in direct))
        self.assertGreater(len({d["section_mm"] for d in direct}),50)
        self.assertTrue(all(d["pads"]==2 and d["lift_mm"]>78 for d in direct))
        for rec in refs:
            evidence=deepcopy(rec["evidence"])
            name=evidence["grips"][0]["item"]
            evidence["support"][name]["on_bench"]=False
            self.assertFalse(all(mark(rec["code"],evidence).values()))
            evidence["support"][name]["on_bench"]=True
            evidence["grips"][0]["pads"]=1
            self.assertFalse(all(mark(rec["code"],evidence).values()))

    def test_different_layouts_and_physical_starts(self):
        group=[reference("A01",s) for s in range(1000,1050)]
        self.assertEqual(len(inspect_group(group)),5)
        group[1]["start_qpos"]=group[0]["start_qpos"]
        with self.assertRaises(ValueError):
            inspect_group(group)
        centers=[]
        for layout in range(5):
            m=bench.model("A01",layout,1000+layout*10)
            centers.append(tuple(m.geom("bench").pos))
        self.assertEqual(len(set(centers)),5)

    def test_collision_shapes_not_a_common_grip(self):
        profiles=[]
        for i in (0,17,19,32,93,99):
            item=parts.NAMES[i]
            kind=("A01","H02")[i%2]
            seed=1000+i//2
            m=bench.model(kind,(seed-1000)//10,seed)
            r=reference(kind,seed)
            body=r["evidence"]["grips"][0]["item"]
            self.assertEqual(m.neq,0)
            self.assertEqual(m.jnt_type[m.body(body).jntadr[0]],mj.mjtJoint.mjJNT_FREE)
            ids_=np.flatnonzero((m.geom_bodyid==m.body(body).id)&(m.geom_contype!=0))
            self.assertEqual(len(ids_),9)
            profiles.append(tuple(m.geom_size[ids_].ravel().round(6)))
            desc=parts.shape(item)[3]
            self.assertAlmostEqual(2*m.geom(body).size[1],desc["jaw_width_m"],places=6)
            self.assertTrue(np.allclose(np.sort(parts.SIZE[item])[::-1]*desc["scale"],desc["span_m"]))
        self.assertEqual(len(set(profiles)),len(profiles))

    def test_blind_measurement_and_scan(self):
        for code,seed in (("H01",1028),("H03",1031)):
            actual,_=episode(code,(seed-1000)//10,seed)
            self.assertTrue(actual["passed"])
            self.assertEqual(actual,reference(code,seed))
            e=actual["evidence"]
            if code=="H01":
                e["read_m"]+=.012
            else:
                e["scan_error"]=.05
            self.assertFalse(all(mark(code,e).values()))

    def test_destack_cannot_lift_both_parts(self):
        e=reference("A03",1008)["evidence"]
        self.assertTrue(all(mark("A03",e).values()))
        e["under_lift_m"]=.04
        self.assertFalse(all(mark("A03",e).values()))

    def test_rule_needs_process_evidence(self):
        # The final pose alone must not certify the handoff or the lid.
        for code in ("B01","A06"):
            e=reference(code,1000)["evidence"]
            if code=="B01":
                for row in e["samples"]:
                    row[1]=0
            else:
                e["open_before"]=0.
            self.assertFalse(all(mark(code,e).values()))


if __name__=="__main__":
    unittest.main()