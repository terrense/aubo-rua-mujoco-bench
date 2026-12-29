"""Clock tampering, interruption and precedence. No GPU or real-time sleep required."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from paired_isaac import exchange, grading

LIMITS = dict(max_observation_age_ticks=50, max_tracking_error_ms=4.)
SPEC = dict(rho=1., delay_ms=0., episode_id="sample", deadline=100, budget=3,
            policy="feedback", purpose="pilot", code="D01", soft_tip=False)
ENV = dict(clock_limits=LIMITS, clock_version="wall-v2")


def row():
    return dict(clock_version="wall-v2", request_ns=100_000_000, returned_ns=104_000_000,
                submit_ns=107_000_000, wait_ticks=2, age_ticks=2, submit_tick=10,
                latency_ms=4., tracking_error_ms=3.,
                tick_timing_ns=[[102_000_000,103_000_000],[104_000_000,107_000_000]],
                request=dict(op="observe", request_id="a"*24, obs_seq=0),
                obs=dict(tick=8, sampled_tick=8, delivered_tick=8, remaining_ticks=92,
                         remaining_rounds=3,obs_seq=0))


def events():
    return [dict(kind="request",episode_id="sample",tick=10,value=row()["request"]),
            dict(kind="receipt",episode_id="sample",tick=12,
                 value=dict(request_id="a"*24,start_tick=10,end_tick=12))]


def interrupted():
    return dict(episode_id="sample",kind="decision_interrupted",tick=13,
                phase="terminal",actor="runner",source="runner",value=dict(
        request_ns=110_000_000,interrupted_ns=115_000_000,sampled_tick=12,
        advanced_ticks=1,obs_seq=1,reason="physical_timeout",returned_ns=None,submit_ns=None))


class ClockIntegrityTest(unittest.TestCase):
    def check(self,*records):
        return grading.valid_clock(list(records),SPEC,LIMITS,version="wall-v2")

    def test_boundary_and_legacy(self):
        self.assertFalse(self.check(row()))
        edge=dict(row(),submit_ns=108_000_000,tracking_error_ms=4.)
        self.assertFalse(self.check(edge))
        self.assertTrue(self.check(dict(edge,submit_ns=108_000_001,tracking_error_ms=4.000001)))
        legacy=row()
        del legacy["clock_version"],legacy["tick_timing_ns"]
        self.assertFalse(grading.valid_clock([legacy],SPEC,LIMITS))
        self.assertTrue(self.check(legacy))
        self.assertTrue(self.check(dict(row(),clock_version="wall-v3")))
        self.assertTrue(grading.valid_clock([row(),legacy],SPEC,LIMITS))
        self.assertTrue(self.check())

    def test_corrupted_scalar_and_missing_fields(self):
        for key in ("request_ns","returned_ns","submit_ns","age_ticks","submit_tick",
                    "wait_ticks","latency_ms","tracking_error_ms"):
            for value in (None,-1,float("nan"),float("inf"),"3",True):
                with self.subTest(key=key,value=value):
                    self.assertTrue(self.check(dict(row(),**{key:value})))
            record=row()
            del record[key]
            self.assertTrue(self.check(record))
        for key,value in dict(latency_ms=0.,returned_ns=99_000_000,submit_ns=103_000_000,
                              age_ticks=3,wait_ticks=3,submit_tick=9,tracking_error_ms=1.).items():
            self.assertTrue(self.check(dict(row(),**{key:value})),key)
        for k in ("sampled_tick","delivered_tick","tick"):
            self.assertTrue(self.check(dict(row(),obs=dict(row()["obs"],**{k:1}))))
        self.assertTrue(grading.valid_clock([row()],dict(SPEC,rho=float("nan")),LIMITS))
        self.assertTrue(grading.valid_clock([row()],SPEC,dict(LIMITS,max_tracking_error_ms=float("inf"))))
        self.assertTrue(grading.valid_clock([row()],SPEC,dict(LIMITS,max_observation_age_ticks=1)))
        self.assertTrue(grading.valid_clock([row()],dict(SPEC,delay_ms=4.5),LIMITS))

    def test_per_tick_deadlines_and_order(self):
        for timings in ([],[[102_000_000,103_000_000]],[[0,1],[104_000_000,107_000_000]],
                  [[101_999_999,103_000_000],[104_000_000,107_000_000]],
                  [[102_000_000,104_000_001],[104_000_000,107_000_000]],
                  [[102_000_000,101_999_999],[104_000_000,107_000_000]],
                  [[102_000_000,103_000_000],[104_000_000,107_000_001]],[[None],None]):
            self.assertTrue(self.check(dict(row(),tick_timing_ns=timings)))
        self.assertTrue(self.check(row(),row()))
        for rho in (.125,.25,1.):
            step=int(2_000_000/rho)
            r=dict(row(),request_ns=0,returned_ns=2*step,submit_ns=2*step+1,
                   latency_ms=2*step/1e6,tracking_error_ms=rho/1e6,
                   tick_timing_ns=[[step,step+1],[2*step,2*step+1]])
            self.assertFalse(grading.valid_clock([r],dict(SPEC,rho=rho),LIMITS))
            r["tick_timing_ns"][1][0]-=1
            self.assertTrue(grading.valid_clock([r],dict(SPEC,rho=rho),LIMITS))

    def test_interruption_is_never_a_return(self):
        report=dict(steps=13,termination="physical_timeout")
        spec=dict(SPEC,deadline=13)
        def audit(ev):
            r=row()
            r["obs"]["remaining_ticks"]=5
            return grading.audit_clock([r],ev,spec,ENV,report)
        self.assertTrue(audit(events()))
        self.assertFalse(audit([*events(),interrupted()]))
        self.assertTrue(audit([*events(),interrupted(),interrupted()]))
        for k,v in dict(obs_seq=0,returned_ns=0,submit_ns=0,advanced_ticks=2,
                        sampled_tick=11,request_ns=1,interrupted_ns=108_000_000,reason="finish").items():
            e=interrupted()
            e["value"][k]=v
            self.assertTrue(audit([*events(),e]),k)
        e=interrupted()
        e["value"]["obs_seq"]=0
        self.assertFalse(grading.audit_clock([], [e], spec, ENV, report))
        self.assertTrue(grading.audit_clock([], [], spec, ENV, report))

    def test_commit_receipt_and_budget(self):
        report=dict(steps=12,termination="finish")
        self.assertFalse(grading.audit_clock([row()],events(),SPEC,ENV,report))
        for i in (0,1):
            broken=events()
            broken[i]["tick"]+=1
            self.assertTrue(grading.audit_clock([row()],broken,SPEC,ENV,report))
        self.assertTrue(grading.audit_clock([row()],[],SPEC,ENV,report))
        for name in ("remaining_ticks","remaining_rounds","obs_seq"):
            wrong=row()
            wrong["obs"][name]+=1
            self.assertTrue(grading.audit_clock([wrong],events(),SPEC,ENV,report))

    def test_clock_overrides_success_timeout_and_replayed_interlock(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def put(name,obj):
                (folder/name).write_text(json.dumps(obj),encoding="utf-8")
            put("spec.json",SPEC)
            put("input.json",dict(mass_kg={},offset_m=[0,0,0],t0=0,world_step_index=2,shape="round"))
            put("transform.json",dict(source_sha256="a"*64,transformed_sha256="b"*64))
            put("end.json",dict(status="end"))
            (folder/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events()),encoding="utf-8")
            np.savez(folder/"physics.npz",q=np.zeros((12,1)),v=np.zeros((12,1)),q0=np.zeros(1),v0=np.zeros(1))
            physical=dict(status="fail",checks={"process":False},metrics={},reasons=[],
                          events=[],passed=False)
            report=dict(status="protocol_error",steps=12,passed=None,checks={},
                        error="ValueError('parking interlock')")
            put("expert.json",report)
            with patch.object(grading,"metadata",return_value={}), \
                 patch.object(grading.signals,"check",return_value=physical), \
                 patch.dict(sys.modules,{"paired_isaac.worker":SimpleNamespace(replay=lambda folder:None)}):
                put("public.jsonl",row())
                self.assertEqual(grading.inspect(folder,SPEC,ENV)[0]["status"],"valid")
                put("end.json",dict(status="exception",steps=12))
                observed=grading.inspect(folder,SPEC,ENV)[0]
                self.assertEqual((observed["status"],observed["passed"]),("valid",False))
                self.assertIn("process_interlock",observed["reasons"])
                put("end.json",dict(status="exception",steps=11))
                self.assertEqual(grading.inspect(folder,SPEC,ENV)[0]["status"],"infra_invalid")
                put("end.json",dict(status="end"))
                for status,term in (("protocol_error",None),("graded","finish"),("stopped","physical_timeout")):
                    if status!="protocol_error":
                        physical.update(status="pass",checks={"process":True},passed=True)
                    put("expert.json",dict(report,status=status,termination=term))
                    for bad in (dict(row(),latency_ms=float("nan")),dict(row(),wait_ticks=1)):
                        put("public.jsonl",bad)
                        result=grading.inspect(folder,SPEC,ENV)[0]
                        self.assertEqual(result["status"],"infra_invalid")
                        self.assertIsNone(result["passed"])
                        self.assertTrue(any(k.startswith("clock:") for k in result["reasons"]))
                        json.dumps(result,allow_nan=False)

    def test_unselected_contract_never_reaches_adapter(self):
        with TemporaryDirectory() as tmp:
            for name in ("a"*64,"b"*64):
                p=Path(tmp)/"contracts"/name
                p.mkdir(parents=True)
                (p/"READY").touch()
            def verified(folder,adapter):
                return dict(contract_sha256=folder.name,integrity=True,self_test=True)
            with patch.object(exchange,"_contract",side_effect=verified) as call:
                report=exchange.discover(tmp,pin="b"*64,adapter="example.py")
                self.assertEqual(report["contract_sha256"],"b"*64)
                call.assert_called_once_with(Path(tmp).absolute()/"contracts"/("b"*64),"example.py")
                call.reset_mock()
                self.assertIsNone(exchange.discover(tmp,pin="c"*64,adapter="example.py")["contract_sha256"])
                call.assert_not_called()


if __name__=="__main__":
    unittest.main()
