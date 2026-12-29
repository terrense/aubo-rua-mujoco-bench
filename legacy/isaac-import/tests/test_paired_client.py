"""Stdlib-only local policy adapter fixtures. No GPU, provider, network or model."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paired_isaac import ROOT
from paired_isaac.client import LocalClient, CAPABILITIES, observation
from paired_isaac.channel import Channel, StopEpisode
from paired_isaac.public import INSTRUCTION, SKILLS


def public():
    return dict(task="B01",instruction=INSTRUCTION["B01"],skills=list(SKILLS["B01"]),receipt=None,
                sensors=dict(grip_left=False,grip_right=False,on_B=False,pad_force_N=[0.,0.,0.,0.]))


def first():
    return dict(public(),obs_seq=0,tick=4,sampled_tick=3,delivered_tick=4,remaining_ticks=100,
                remaining_rounds=3)


def receipt():
    return dict(request_id="a"*24,action="pick",start_tick=0,end_tick=3,status="completed",error=None)


class LocalClientTest(unittest.TestCase):
    def setUp(self):
        (ROOT/"runs").mkdir(exist_ok=True)
        temp = TemporaryDirectory(prefix="exchange-client-",dir=ROOT/"runs")
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name)/"private-test-filename.py"

    def client(self,source,**options):
        self.file.write_bytes(source.encode())
        cfg=dict(enabled=True,expected_sha256=hashlib.sha256(source.encode()).hexdigest())
        cfg.update(options)
        return LocalClient(self.file,**cfg)

    def test_opt_in_bindings(self):
        self.assertTrue(CAPABILITIES["stepwise"]["supported"])
        for kw in [dict(enabled=False),dict(enabled=1),dict(expected_sha256="0"*64),
                   dict(mode="preauthorized"),dict(mode="local_fast"),dict(timeout_s=0)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.client("pass",**kw)

    def test_persistent_process_no_parent_context(self):
        script = """
import sys,os
counter=0
def decide(obs):
    global counter
    assert 'RFB_TEST_SECRET' not in os.environ
    assert 'RFB_EXCHANGE' not in os.environ
    assert 'private-test-filename' not in repr(sys.argv)
    assert 'exchange-client-' not in os.getcwd()
    assert '__file__' not in globals()
    assert obs['obs_seq']==counter
    try:
        sys.audit('socket.connect',None,None)
    except PermissionError:
        pass
    else:
        raise AssertionError()
    counter+=1
    return dict(op='observe',request_id=('%024x'%counter),obs_seq=obs['obs_seq'])
"""
        with patch.dict(os.environ,{"RFB_TEST_SECRET":"secret","RFB_EXCHANGE":"dummy"}):
            with self.client(script) as fn:
                a=fn(first())
                b=fn(dict(first(),obs_seq=1))
                self.assertNotEqual(a["request_id"],b["request_id"])
                self.assertEqual(len(fn.audit),2)
            with self.assertRaises(RuntimeError):
                fn.__enter__()

    def test_repeated_id_returns_receipt_once_through_channel(self):
        script="""
calls=0
def decide(obs):
    global calls
    calls+=1
    if calls<=2:
        return dict(request_id="a"*24,op="act",skill="pick",args={},obs_seq=0)
    assert obs["receipt"]["request_id"]=="a"*24
    return dict(request_id="b"*24,op="finish",claim="delivered",obs_seq=1)
"""
        dummy=SimpleNamespace(steps=0)
        c=Channel(dummy,dict(budget=3,variant="base",deadline=500,rho=0.,delay_ms=0.,episode_id="private"))
        with self.client(script) as fn:
            a=c.decide(fn,public(),lambda n:None)
            self.assertEqual(a["skill"],"pick")
            dummy.steps=3
            c.receipt(receipt())
            b=c.decide(fn,dict(public(),receipt=receipt()),lambda n:None)
            self.assertEqual(b["op"],"finish")
            self.assertEqual(len(c.actions),1)
            self.assertEqual(len(c.ledger.entries),2)
            self.assertEqual([e["retransmission"] for e in fn.audit],[False,True,False])

    def test_conflict_timeout_and_bad_command(self):
        with self.client("""
def decide(o):
    return dict(op="observe",obs_seq=o["obs_seq"],request_id="a"*24)
""") as fn:
            fn(first())
            with self.assertRaisesRegex(StopEpisode,"conflicting_request"):
                fn(dict(first(),obs_seq=1))
        with self.client("import time\ndef decide(o):time.sleep(3)",timeout_s=.05) as fn:
            with self.assertRaisesRegex(StopEpisode,"client_timeout"):
                fn(first())
            self.assertIsNone(fn._proc)
        with self.client("""
def decide(o):
    return dict(op='act',skill='autofix',args={},request_id='f'*24,obs_seq=0)
""") as fn:
            with self.assertRaisesRegex(StopEpisode,"invalid_action"):
                fn(first())

    def test_private_fields_rejected_before_transport(self):
        for name in ("seed","case_id","fault","path","mass_kg","checks","expert","hash","labels","episode_id"):
            with self.subTest(field=name), self.assertRaises(StopEpisode):
                observation(dict(first(),**{name:"secret"}))
            with self.assertRaises(StopEpisode):
                observation(dict(first(),sensors={**first()["sensors"],name:"secret"}))
            with self.assertRaises(StopEpisode):
                observation(dict(first(),receipt=dict(receipt(),**{name:"secret"})))
        for mutation in (dict(sensors=dict(first()["sensors"],pad_force_N=[0,0,0,"hidden"])),
                         dict(instruction="private case"),dict(skills=["pick","private"]),
                         dict(receipt=dict(receipt(),error="hidden")),dict(delivered_tick=2)):
            with self.assertRaises(StopEpisode):
                observation(dict(first(),**mutation))

    def test_permissions_and_legitimate_signals(self):
        obs=first()
        def as_task(code,sensors):
            return dict(obs,task=code,skills=list(SKILLS[code]),instruction=INSTRUCTION[code],sensors=sensors)
        sensors=dict(on_cart=False,gripping=False,interlock=False,on_tray=True,docked=True)
        c04=as_task("C04",dict(sensors,appearance="milk-box",scale_g=45.))
        self.assertEqual(json.loads(observation(c04)),c04)
        c04["sensors"].pop("scale_g")
        self.assertNotIn("scale_g",json.loads(observation(c04))["sensors"])
        c04["sensors"]["appearance"]="private-path"
        with self.assertRaises(StopEpisode):
            observation(c04)
        line=dict(sensors,arms_clear=True,center_in_pick_window=False,drive_enabled=True,
                  motion_stopped=True,optical_latched=False,encoder_mm=-100,speed_mm_s=0,
                  rim_visible=None,rim_sample_tick=None,alarm="jam")
        self.assertEqual(json.loads(observation(as_task("D06",line)))["sensors"]["alarm"],"jam")
        with self.assertRaises(StopEpisode):
            observation(as_task("D01",line))


if __name__=="__main__":
    unittest.main()
