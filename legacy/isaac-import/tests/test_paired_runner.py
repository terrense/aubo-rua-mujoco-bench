"""No Kit startup or network. Tests run against disposable local folders."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import json,time
import numpy as np
from paired_isaac.plans import condition, validate, plan_run, matrix, manifest, read, write, transform, digest
from paired_isaac.schedule import outstanding,split,seal,select
from paired_isaac.channel import Ledger, StopEpisode, decide_online
from paired_isaac.design import verify_holdout,candidates
from paired_isaac.grading import valid_clock
from paired_isaac.statistics import summarize
from factorybench.compile import build

class Manifest(TestCase):
    def test_keyspace(self):
        a=condition("B01")
        b=condition("B01",0,1001)
        p=validate([a,b,dict(a,replicate=1)])
        self.assertEqual(len(set(x["episode_id"] for x in p)),3)
        self.assertNotEqual(p[0]["group_id"],p[1]["group_id"])
        self.assertEqual(p[0]["case_id"],p[2]["case_id"])
        for x in ([a,a],[dict(a,seed=1012)],[dict(a,variant="m045")],[dict(a,replicate=True)]):
            with self.assertRaises((ValueError,KeyError)): validate(x)
        f=validate(matrix("weights-feedback-small"))
        self.assertEqual(len(set(x["group_id"] for x in f)),2)
        self.assertEqual(len(set(x["episode_id"] for x in f)),4)

    def test_source_before_patch(self):
        for code,x,y in (("C04","m045","m075"),("H02","left_light","right_light")):
            s,_=build((code,0,1000))
            u,v=[manifest(condition(code,variant=i,policy="feedback")) for i in (x,y)]
            a,one=transform(s,u)
            b,two=transform(s,v)
            self.assertEqual(one["source_sha256"],two["source_sha256"])
            self.assertNotEqual(one["transformed_sha256"],two["transformed_sha256"])
            for f,g in zip(a["bodies"],b["bodies"]):
                if f["name"] in one["mass_kg"]:
                    np.testing.assert_allclose(np.array(f["inertia"])/f["mass"],np.array(g["inertia"])/g["mass"])
                    self.assertEqual(f["geoms"],g["geoms"])
            self.assertEqual(a["qpos"],b["qpos"])
            s["qpos"][0]+=1e-8
            with self.assertRaises(ValueError):transform(s,u)

    def test_mic_mass_does_not_change_collision_proxy(self):
        from factorybench.microphone import refine
        import copy
        s,_=build(("C04",2,1024))
        expected=copy.deepcopy(s)
        self.assertTrue(refine(expected,"round"))
        for variant in ("m045","m075"):
            r=manifest(condition("C04",2,1024,variant,policy="feedback"))
            actual,changes=transform(s,r)
            self.assertEqual([b["geoms"] for b in actual["bodies"]],[b["geoms"] for b in expected["bodies"]])
            self.assertNotEqual(changes["mass_kg"]["payload"],.062)

    def test_physx_pair_overflow_cannot_be_sealed(self):
        from paired_isaac.launch import diagnostic_errors
        msg="[Error] [omni.physx.plugin] PhysX error: increase PxGpuDynamicsMemoryConfig::totalAggregatePairsCapacity to 1051, otherwise, the simulation will miss interactions"
        self.assertTrue(diagnostic_errors(msg))
        self.assertTrue(diagnostic_errors("GPU buffer overflow"))
        self.assertFalse(diagnostic_errors("[Warning] Disabling CCD for GPU dynamics"))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            write(root/"batches/b1/completed.json",{})
            (root/"b1.log").write_text(msg)
            with self.assertRaisesRegex(ValueError,"physics diagnostics"):seal(root,"b1")

    def test_separate_weighing_windows(self):
        from paired_isaac.signals.logistics import scale_window
        supported=np.ones(15000,dtype=bool)
        supported[:9312]=False
        supported[[9568,10039]]=False
        gate=np.zeros_like(supported)
        gate[10263:10413]=True
        self.assertEqual(scale_window(supported,gate),(10263,10413))
        for settle in (119,120,121):
            for count in (99,100,101):
                held=np.ones(settle+count,dtype=bool)
                sampled=np.arange(len(held))>=settle
                out=scale_window(held,sampled)
                self.assertEqual(out is not None, min(count,len(held)-120)>=100)
        supported[10338]=False
        self.assertIsNone(scale_window(supported,gate))

    def test_interlock_requires_physical_failure(self):
        from paired_isaac.grading import interlock_candidate
        report=dict(status="protocol_error",error="ValueError('carrier load not stable or aligned')")
        physical=dict(status="fail",checks=dict(stable_release=False))
        self.assertTrue(interlock_candidate(report,physical))
        self.assertFalse(interlock_candidate(dict(report,error="RuntimeError('missing tape')"),physical))
        self.assertFalse(interlock_candidate(report,dict(physical,status="invalid")))
        self.assertFalse(interlock_candidate(report,dict(physical,checks={"no_signal":None})))

    def test_jam(self):
        s,_=build(("D01",0,1000))
        a,b=transform(s,manifest(condition("D01",policy="feedback",fault="jam")))
        self.assertEqual(len(b["changes"]),1)
        self.assertEqual(b["changes"][0]["new"][1],.155)
        self.assertEqual(a["qpos"],s["qpos"])

    def test_resume_refuses_conflict_and_skips_failed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"attempt"
            rows=matrix("public-small")[:2]
            plan=plan_run(root,rows)
            with self.assertRaises(FileExistsError):plan_run(root,rows)
            with self.assertRaises(FileExistsError):plan_run(root,rows[::-1],resume=True)
            self.assertEqual(plan,plan_run(root,rows,resume=True))
            ids=[plan[0]["episode_id"]]
            write(root/"claims/b1.json",dict(ids=ids))
            self.assertEqual(outstanding(root,plan),plan[1:])
            folder=root/"batches/b1"
            write(folder/"backend.json",dict(episode_ids=ids))
            write(folder/"completed.json",{})
            write(root/"b1.log",{})
            write(root/"b1.telemetry.json",{})
            seal(root,"b1")
            self.assertEqual(outstanding(root,plan),plan[1:])
            (folder/"completed.json").write_bytes(b'{"changed":1}')
            with self.assertRaises(ValueError):outstanding(root,plan)

    def test_clocks_and_matched_positions(self):
        rows=validate(matrix("recovery-small"))
        self.assertEqual([len(b) for b in split(rows,20)],[6]+[1]*6)
        whole=validate(select("blocked",None))
        batches=list(split(whole,35))
        self.assertEqual([35]*8,list(map(len,batches)))
        self.assertEqual(len({tuple(b[0]["offset"]) for b in batches}),1)
        self.assertEqual(len({tuple(b[4]["offset"]) for b in batches[:3]}),1)
        weights={}
        for r in whole:
            if r["purpose"]=="weights":weights.setdefault((r["group_id"],r["policy"]),[]).append(r)
        for pair in weights.values():
            self.assertEqual(len(pair),2)
            self.assertEqual(pair[0]["offset"],pair[1]["offset"])

    def test_expanded_plan(self):
        rows=validate(select("blocked-plus",None))
        self.assertEqual([44]*8,list(map(len,split(rows,44))))
        self.assertEqual(54,len({r["source_case_id"] for r in rows}))
        self.assertEqual(54,len([r for r in rows if r["purpose"]=="recovery" and r["seed"]!=1000]))

    def test_private_siblings(self):
        held=candidates(set(),42)
        self.assertTrue(verify_holdout(set(),held))
        with self.assertRaises(ValueError):verify_holdout({held[0]["group_id"]},held)
        with self.assertRaises(ValueError):verify_holdout(set(),held[:-1])
        with self.assertRaises(ValueError):verify_holdout(set(),held+[held[1]])

class Interface(TestCase):
    def test_dedup(self):
        ledger=Ledger(1)
        r=dict(op="observe",obs_seq=0,request_id="a"*24)
        self.assertTrue(ledger.accept(r)[0])
        out=dict(request_id="a"*24,status="complete")
        ledger.receipt(out)
        self.assertEqual(ledger.accept(r),(False,out))
        with self.assertRaises(StopEpisode):ledger.accept(dict(r,op="finish",claim="delivered"))
        with self.assertRaises(StopEpisode):ledger.accept(dict(r,request_id="b"*24,obs_seq=1))
        with self.assertRaises(StopEpisode):Ledger(1).accept(dict(r,obs_seq=2))

    def test_paused_and_online(self):
        for rho in (0,.125,.25,1):
            steps=[]
            req,t=decide_online(lambda obs:obs,{"decision":True},steps.append,rho,21)
            self.assertTrue(req["decision"])
            self.assertEqual(sum(steps),t["wait_ticks"])
            self.assertEqual(t["wait_ticks"],int((t["returned_ns"]-t["request_ns"])*rho//2000000))
            self.assertTrue(t["wait_ticks"]>=1 if rho else t["wait_ticks"]==0)
            row=dict(t,age_ticks=sum(steps),submit_tick=sum(steps),obs={"sampled_tick":0,"delivered_tick":0})
            lim=dict(max_tracking_error_ms=100,max_observation_age_ticks=1000)
            self.assertFalse(valid_clock([row],dict(rho=rho),lim))
            self.assertTrue(valid_clock([dict(row,submit_tick=500)],dict(rho=rho),lim))

    def test_denominators(self):
        rows=[]
        for i,r in enumerate(validate(matrix("recovery-small")[:3])):
            rows.append(dict(r,task="D01",executed=i!=2,status=["valid","timeout","unrun"][i],
                 passed=[True,False,None][i],reasons=[],budget=dict(rounds=48),
                 clock=dict(rho=0,delay_ms=0),metrics=dict(triggered=False)))
        s=summarize(rows)
        self.assertEqual(s["group_rates"][0]["complete"],0)
        self.assertIsNone(s["group_rates"][0]["complete_pass"]["rate"])
        self.assertEqual(s["group_rates"][0]["all_pass"]["den"],1)
        self.assertIsNone(s["cells"][1]["autonomous_recovery"]["rate"])

