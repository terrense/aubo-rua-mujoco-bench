"""Cross-backend onset and wall-clock invariants, without Kit."""
from pathlib import Path
import json
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from paired_isaac.onset import first, aligned
from paired_isaac.channel import Channel, StopEpisode, decide_online
from paired_isaac.grading import valid_clock
from paired_isaac.gpu import packed_targets


class Onset(unittest.TestCase):
    def test_duration_diverges_at_first_missing_sample(self):
        a=[dict(start=12,end=32,kind="grip"),dict(start=5,end=50,kind="loaded")]
        b=[dict(start=5,end=50,kind="loaded"),dict(start=12,end=30,kind="grip")]
        self.assertEqual(first(a,b)["tick"],30)
        self.assertEqual(first(b,list(reversed(b)))["stage"],"no_difference_in_recorded_events")
        self.assertEqual(first(a,None)["stage"],"undetermined")
        self.assertEqual(first(a,[dict(kind="grip",start=12,end=12)])["stage"],"undetermined")

    def test_sensor_before_action_and_nonce(self):
        with TemporaryDirectory() as d:
            dirs={k:Path(d)/k for k in ["A","B"]}
            rows=[]
            for i,k in enumerate(dirs):
                rows.append(dict(source_sha256=k,episode_id=k,events=[dict(kind="edge",tick=90+i)]))
                p=dirs[k]/"episodes"/k
                p.mkdir(parents=True)
                e=dict(tick=50,episode_id=k,actor="agent",kind="request",source="runner",
                       value=dict(request_id=k,op="observe"))
                (p/"standard-events.jsonl").write_text(json.dumps(e))
                (p/"public.jsonl").write_text(json.dumps(dict(obs=dict(sampled_tick=10,
                     delivered_tick=12,sensors={"encoder_mm":i}))))
            result=aligned(*rows,dirs)
            self.assertEqual(result["first_observed_tick"],10)
            self.assertEqual(result["channels"],["sensor"])
            self.assertEqual(result["streams"]["decision"]["stage"],"no_difference_in_recorded_events")
            self.assertEqual(result["streams"]["independent"]["tick"],90)

    def test_packed_commands_are_bit_identical(self):
        cmds=np.arange(2*3*24,dtype=float).reshape(2,3,24)/73
        groups=[SimpleNamespace(rows=np.array([[0],[2]]),col=np.array([[1,3],[4,7]]),
                                base=np.array([[.04,.2],[.6,-.7]]))]
        tq=np.array([[1e-6,-1e-5,0.]])
        buf,shapes=packed_targets(groups,cmds,tq)
        g=groups[0]
        src=cmds[:,g.rows,g.col].copy()
        src[0]-=g.base
        np.testing.assert_array_equal(src.astype('f').flatten(),buf[:src.size])
        np.testing.assert_array_equal(tq.astype('f').flatten(),buf[src.size:])
        self.assertEqual(shapes,[src.shape,tq.shape])

    def test_interrupted_decision_never_gets_a_receipt(self):
        expert=SimpleNamespace(steps=17)
        spec=dict(variant="base",episode_id="test",budget=48,deadline=30,rho=1.,delay_ms=12.)
        c=Channel(expert,spec)
        def step(n):
            expert.steps+=n
            raise StopEpisode("protection")
        with self.assertRaises(StopEpisode):
            c.decide(lambda obs: {},{},step)
        self.assertFalse(c.interactions)
        self.assertEqual(c.events[0]["kind"],"decision_interrupted")
        self.assertIsNone(c.events[0]["value"]["submit_ns"])
        self.assertEqual(c.events[0]["value"]["advanced_ticks"],1)

    def test_wait_cannot_hide_a_slow_physics_callback(self):
        import time
        _,clock=decide_online(lambda obs:obs,{},lambda _:time.sleep(.009),1,12)
        n=clock["wait_ticks"]
        self.assertGreaterEqual(n,6)
        row=dict(clock,obs={"sampled_tick":0,"delivered_tick":0},age_ticks=n,submit_tick=n)
        errors=valid_clock([row],dict(rho=1.),dict(max_tracking_error_ms=4.,max_observation_age_ticks=50))
        self.assertIn(("tracking",0),errors)
        self.assertGreater(clock["tracking_error_ms"],4)


class Readiness(unittest.TestCase):
    def test_stage_fence(self):
        from paired_isaac.readiness import costs,COLUMNS
        with TemporaryDirectory() as d:
            path=Path(d)/"cost.npz"
            np.savez(path, ns=np.arange(14).reshape(2,7),names=COLUMNS)
            m=dict(obs={"sampled_tick":1},wait_ticks=1,tick_timing_ns=[[7,13]])
            self.assertEqual(costs(path,2,[m])["verified_wait_ticks"],1)
            # The worker cannot return before the corresponding pose has been read back.
            with self.assertRaises(ValueError):
                costs(path,2,[dict(m,tick_timing_ns=[[7,11]])])
            with self.assertRaises(ValueError):
                costs(path,3,[m])

    def test_only_full_set_can_qualify(self):
        from unittest.mock import patch
        from paired_isaac.readiness import main,PROBES
        with TemporaryDirectory() as d:
            args=[s for label in PROBES for s in ("--"+label,d)]
            out=Path(d)/"gate.json"
            def fake(label,path):
                return dict(accepted=label!="full",runtime="test",replicate=9,transport="test")
            with patch("paired_isaac.readiness.review",side_effect=fake):
                self.assertEqual(main(args+["--out",str(out)]),3)
            def mixed(label,path):
                return dict(fake(label,path),accepted=True,replicate=8 if label=="full" else 9)
            with patch("paired_isaac.readiness.review",side_effect=mixed), self.assertRaises(ValueError):
                main(args+["--out",str(Path(d)/"mixed.json")])
            value=json.loads(out.read_bytes())
            self.assertFalse(value["eligible_for_expansion"])
            self.assertEqual(value["blocked_by"],["full"])
            self.assertEqual(value["limits"]["max_tracking_error_ms"],4.)

    def test_manifest_nonzero_advancement(self):
        from paired_isaac.readiness import main,PROBES
        from paired_isaac.plans import validate
        with TemporaryDirectory() as d:
            p=Path(d)/"probes"
            self.assertEqual(main(["--prepare-only","--out",str(p)]),0)
            for label,(code,rho,delay) in PROBES.items():
                spec,=validate(json.loads((p/(label+".json")).read_bytes()))
                self.assertEqual((spec["code"],spec["rho"],spec["delay_ms"]),(code,rho,delay))
                if code=="D01":self.assertGreaterEqual(delay*rho,4.)

