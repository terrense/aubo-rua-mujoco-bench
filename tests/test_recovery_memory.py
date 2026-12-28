"""Recovery gates use public observations and actual gains, never a fault-to-action table."""
from copy import deepcopy
import unittest

from benchmark.pairing.recovery_memory import (
    stalled,context,valid_options,lookup,learn,public_preview,check_source
)
from benchmark.pairing.recovery_shadow import variants


class MemoryTests(unittest.TestCase):
    def setUp(self):
        still=dict(motion_stopped=True,drive_enabled=False,stall_alarm=False,
                   protection=False,press_in_progress=False,custom_latch=False)
        self.obs=dict(sensors=still,obs_seq=1,remaining=47,goal="test latch",
                      tools=["rotate","wait","unlatch"])
        self.opt=dict(skill="rotate",args={})
        self.h=[dict(obs=deepcopy(self.obs),request=dict(op="act",skill="unlatch",args={}),
                     reply={"status":"completed"})]
        self.context=context(self.obs,self.h)
        self.h.append(dict(obs=self.obs,request=dict(op="act",**self.opt),reply={"status":"completed"}))
        after=dict(still,custom_latch=True)
        self.h.append(dict(obs=dict(self.obs,sensors=after)))
        self.ev=dict(index=1,context=self.context,options=[self.opt],
                     result=dict(state_hash="not-visible",trials=[
                         dict(gain=True,delta=["custom_latch"],after=after,status="completed",
                              milestones=["internal"],idle=still,ticks=20)]))

    def test_trigger_independent_of_device_identity(self):
        check_source()
        self.assertTrue(stalled(self.obs,self.h[:1]))
        for k in ("stall_alarm","protection","drive_enabled","press_in_progress"):
            obs=deepcopy(self.obs)
            obs["sensors"][k]=True
            old=deepcopy(self.h[0])
            old["obs"]=obs
            self.assertFalse(stalled(obs,[old]))
        self.assertFalse(stalled(self.h[2]["obs"],self.h[:1]))
        self.h[0]["request"]["skill"]="inspect"
        self.assertFalse(stalled(self.obs,self.h[:1]))

    def test_retrieval_and_condition_guard(self):
        bank=[]
        self.assertFalse(lookup(bank,self.context,self.obs["tools"]))
        self.assertTrue(learn(bank,self.ev,self.h,True))
        self.assertTrue(learn(bank,self.ev,self.h,True))
        ok=lookup(bank,self.context,self.obs["tools"])
        self.assertEqual(ok,[dict(option=self.opt,observed_change={"custom_latch":True},verified_episodes=2)])
        self.assertFalse(lookup(bank,self.context,["wait"]))
        self.assertFalse(lookup(bank,dict(self.context,goal="different"),self.obs["tools"]))
        self.assertFalse(lookup(bank,dict(self.context,observed={}),self.obs["tools"]))

    def test_no_unverified_write(self):
        for reason in ("invalid","different","no-gain","no-evidence","protection","blocked","no-change"):
            with self.subTest(reason=reason):
                bank=[]
                h,ev=deepcopy(self.h),deepcopy(self.ev)
                if reason=="different":h[1]["request"]["skill"]="wait"
                if reason=="no-gain":ev["result"]["trials"][0]["gain"]=False
                if reason=="no-evidence":h.pop()
                if reason=="protection":h[-1]["obs"]["sensors"]["protection"]=True
                if reason=="blocked":h[1]["reply"]["status"]="blocked"
                if reason=="no-change":h[-1]["obs"]["sensors"]["custom_latch"]=False
                self.assertFalse(learn(bank,ev,h,reason!="invalid"))
                self.assertEqual(bank,[])

    def test_options_are_bounded_and_public(self):
        wait=dict(skill="wait",args={"ticks":15})
        self.assertTrue(valid_options(self.obs,[wait,self.opt]))
        for options in ([self.opt],[self.opt,self.opt],[wait,dict(self.opt,private=True)],
                       [wait,dict(skill="not_available",args={})],[self.opt,dict(wait,args={"ticks":False})]):
            self.assertFalse(valid_options(self.obs,options))
        view=public_preview(self.ev)
        self.assertEqual(set(view[0]),{"option","status","after"})

    def test_identical_ablations(self):
        src=dict(view=self.obs,recovery=dict(guide="g",simulations=[1],prior=[2]))
        saved=deepcopy(src)
        ab=dict(variants(src))
        self.assertEqual(ab["neither"],dict(view=self.obs))
        self.assertEqual(ab["memory_only"]["recovery"],dict(guide="g",simulations=[],prior=[2]))
        self.assertEqual(ab["simulation_only"]["recovery"],dict(guide="g",simulations=[1],prior=[]))
        self.assertEqual(src,saved)
        src["recovery"]["prior"]=[]
        self.assertEqual(list(dict(variants(src))),["neither"])
