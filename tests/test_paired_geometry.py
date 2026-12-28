import unittest
import math

import numpy as np

from benchmark.pairing.geometry_probe import (
    VARIANTS, build, inertia, parts, bench, tape_adjust, simulate,
)


class GeometryTests(unittest.TestCase):
    def test_cartesian_section_offset_is_local_only(self):
        initial=[[.2,{"l":[.1,.2,.8,math.pi/2,.04]}],[.12,{"l":[None,None,.9]}],[.2,{}]]
        shifted=tape_adjust(initial,.008)
        self.assertEqual(initial[0][1]["l"][1],.2)
        self.assertAlmostEqual(shifted[0][1]["l"][1],.208)
        self.assertEqual(initial[1:],shifted[1:])
        self.assertEqual(shifted[0][1]["l"][2:],initial[0][1]["l"][2:])

    def test_uniform_proxy_preserves_dynamics(self):
        key=("H02",0,1006)
        item=parts.assignment(key[0],key[2],bench.layout(key[0],key[2])["side"])
        name=next(iter(item))
        self.assertEqual(item[name]["id"],"018_microphone")
        m=build(key,name,{})
        ref=inertia(m,name)
        for count in (5,9,13):
            probe=build(key,name,{"bands":count},ref)
            count_actual=np.count_nonzero((probe.geom_bodyid==probe.body(name).id)&(probe.geom_contype>0))
            self.assertEqual(count_actual,count)
            for k,v in ref.items():
                np.testing.assert_allclose(inertia(probe,name)[k],v,atol=1e-11)
            self.assertEqual(probe.neq,0)

    def test_frozen_tape_contact_probe(self):
        item=dict(asset_id="018_microphone",task="H02",family="slender",layout=0,seed=1006,
                  scaled=False,scale=1.)
        ref,_,spec,plan,_=simulate(item,"nominal")
        self.assertTrue(ref["passed"])
        r,a,s,other,_=simulate(item,"yawL",plan,spec["inertial"])
        self.assertEqual(ref["ctrl_sha256"],r["ctrl_sha256"])
        self.assertEqual(plan,other)
        self.assertNotEqual(spec["start_qpos"],s["start_qpos"])
        self.assertEqual(r["number_of_pads"],int(a["pads"][s["stages"]["lift_end"]-1].sum()))
        self.assertEqual(len(VARIANTS),10)
        self.assertTrue(all(len(o)<=1 for o in VARIANTS.values()))


if __name__=="__main__":
    unittest.main()
