"""Public loading polls must spend actual simulator ticks."""
from types import SimpleNamespace as NS
from unittest import TestCase,mock
from paired_isaac.cadence import after,install,sample,skills
from paired_isaac.plans import validate
from paired_isaac.schedule import split

class Polling(TestCase):
    def test_arrival_charging(self):
        self.assertEqual(after(80,80),0)
        self.assertEqual(after(81,80),124)
        self.assertEqual(after(204,80),1)
        self.assertEqual(after(205,80),0)
        with self.assertRaises(ValueError):after(79,80)
        self.assertEqual(5615+after(5615,80),5605+after(5605,80))
        self.assertEqual(10554+after(10554,80),10555+after(10555,80))
    def test_physically_waits(self):
        calls=[]
        channel=NS(interactions=[dict(obs=dict(sampled_tick=80))],expert=NS(steps=80),
                   emit=lambda *a,**kw:calls.append(a))
        def tick(n):channel.expert.steps+=n
        cell=NS(code="C04",advance=tick)
        with mock.patch.object(skills.Logistics,"action",lambda self,name: tick(91)),install(channel):
            skills.Logistics.action(cell,"pick")
            self.assertEqual(channel.expert.steps,205)
            self.assertEqual(calls[0][0],171)
            self.assertEqual(calls[-1][0],205)
            skills.Logistics.action(cell,"start")
            self.assertEqual(channel.expert.steps,296)
    def test_station_matching(self):
        groups=sample()
        plan=validate(sum(groups,[]))
        self.assertEqual([42,42,2],list(map(len,split(plan,42))))
        self.assertEqual({tuple(g[0]["offset"]) for g in groups},{(0.,0.,0.)})
        self.assertEqual(len({r["episode_id"] for r in plan}),86)
        for a,b in zip(*groups[:2]):
            self.assertEqual(a["offset"],b["offset"])
            self.assertEqual(a["seed"],b["seed"])
            self.assertEqual(a["policy"],b["policy"])

