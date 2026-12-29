"""Purely synthetic boundary vectors. These are not benchmark episodes."""
import unittest
import numpy as np
from paired_isaac.recovery import (blocked_samples, failed_press, longest,
                                   _intervention, _stopped_by_protection)


class Boundaries(unittest.TestCase):
    def test_stall_must_be_continuous_and_powered(self):
        n = 170
        x = np.full(n,.155)
        v = np.zeros(n)
        on = np.ones(n,np.int8)
        force_target = np.full(n,.156)
        loaded = np.ones(n,bool)

        def length():
            return longest(blocked_samples(x,v,on,force_target,.155,loaded))

        self.assertEqual(length(),170)
        for array,value in [(x,.150),(v,.004),(on,0),(force_target,.155),(loaded,False)]:
            with self.subTest(value=value):
                old = array[100]
                array[100] = value
                self.assertEqual(length(),100)
                array[100] = old
        v[-1] = -.004
        self.assertEqual(length(),169)

    def test_schedule_requires_actuator_and_measured_physical_result(self):
        spec = dict(fault="short")
        measured = dict(attempts=0,short_start_tick=None)
        self.assertEqual(_intervention([],spec,measured)[1:],(False,"no_start_attempt"))
        measured.update(attempts=1)
        events = [dict(actor="device",kind="stroke_limited",tick=2)]
        self.assertEqual(_intervention(events,spec,measured)[1:],
                         (False,"actuation_without_physical_witness"))
        measured.update(short_start_tick=1)
        self.assertFalse(_intervention(events,spec,measured)[1])
        measured.update(short_start_tick=8)
        self.assertEqual(_intervention(events,spec,measured),(2,True,None))
        self.assertEqual(_intervention([],dict(fault="normal"),{}),(None,None,None))
        jam = [dict(actor="device",kind="feed_limited",tick=51)]
        self.assertTrue(_intervention(jam,dict(fault="jam"),dict(stall_tick=50))[1])

    def test_protection_needs_the_raw_continuous_prefix_and_stopped_tail(self):
        data = dict(q=np.full(1100,.155),velocity=np.zeros(1100),
                    drive=np.r_[np.ones(1017),np.zeros(83)])
        report = dict(termination="protection",protection=[
            dict(tick=900,reason="powered_stall_900",
                 before=dict(drive=1,speed=0.,travel_m=.155),
                 after=dict(drive=0,speed=0.,travel_m=.155,tick=1100))])
        self.assertTrue(_stopped_by_protection(data,report))
        data["velocity"][100] = .004
        self.assertFalse(_stopped_by_protection(data,report))
        data["velocity"][100] = 0.
        report["protection"][0]["after"]["drive"] = 1
        self.assertFalse(_stopped_by_protection(data,report))

    def test_first_attempt_below_4mm_and_rearmed_before_an_effective_start(self):
        drive = np.zeros(24,dtype=int)
        drive[18:] = 1
        depth = np.zeros(24)
        depth[3:9] = .002
        depth[18:] = .005
        self.assertEqual(failed_press([(3,9,.002),(18,24,.005)],18,drive,depth),(3,9))
        self.assertIsNone(failed_press([(3,9,.004)],18,drive,depth))
        self.assertIsNone(failed_press([],18,drive,depth))
        drive[8] = 1
        self.assertIsNone(failed_press([(3,9,.002)],18,drive,depth))
        drive[8] = 0
        depth[9:18] = .001
        self.assertIsNone(failed_press([(3,9,.002)],18,drive,depth))


if __name__ == "__main__":
    unittest.main()
