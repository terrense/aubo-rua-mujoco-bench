"""End-to-end accounting on a deliberately tiny transport fixture."""
from concurrent.futures import ThreadPoolExecutor
import unittest,sys
from benchmark.pairing.client import Client,interact
from benchmark.pairing.runner import grade
from benchmark.pairing.shared.public import interface,CHANNELS
from benchmark.pairing.exchange import BASE


class Loop(unittest.TestCase):
    CASE=dict(task="D01",variant="normal",mode="rule",clock="0",limit_ticks=5,budget=3)

    def execute(self,commands):
        class Device:
            tick=0
            n=0
            def observe(self):return dict.fromkeys(CHANNELS["D"],False)
            def act(self,skill,args):
                self.n+=1
                if skill=="wait":
                    self.tick=self.deadline
                    raise TimeoutError()
                return {"status":"blocked"}
        commands=iter(commands)
        class Peer:
            def send(self,msg):return next(commands)
        peer=Peer()
        device=Device()
        with ThreadPoolExecutor(1) as peer.pool:
            out=interact(device,self.CASE,peer)
        return device,out

    def test_retry_over_wire(self):
        first=dict(request_id="a",obs_seq=0,op="observe")
        dev,out=self.execute([first,first,dict(op="finish",claim="delivered")])
        self.assertEqual(len(out["history"]),2)
        self.assertEqual(len(out["transport"]),1)
        self.assertEqual(out["history"][1]["obs"]["remaining"],2)
        score=grade(self.CASE,dict(rows=[]),out)
        self.assertTrue(score["valid"])
        self.assertFalse(score["passed"])

    def test_zero_step_failures(self):
        for request in (dict(op="abort",reason="no"),dict(op="finish",claim="delivered"),
                        dict(op="act",skill="solve_task",args={})):
            _,out=self.execute([request])
            for task in ("D01","B01","H02"):
                score=grade(dict(self.CASE,task=task),dict(rows=[]),out)
                self.assertTrue(score["valid"])
                self.assertFalse(score["passed"])

    def test_terminal_attempt(self):
        device,out=self.execute([dict(op="act",skill="wait",args={"ticks":6})])
        self.assertEqual((device.n,out["termination"],out["end_tick"]),(1,"deadline",5))
        self.assertEqual(out["terminal_attempt"]["request"]["op"],"act")
        self.assertRaises(ValueError,grade,self.CASE,dict(rows=[]),out)

    def test_upstream_rule_client(self):
        c=Client([sys.executable,"-I","-B","-u",str(BASE/"rua_policy.py")])
        try:
            obs=dict(**interface(self.CASE,"rule"),sensors=dict.fromkeys(CHANNELS["D"],False),remaining=48)
            req=c.send(dict(obs=obs,mode="rule",history=[]))
            self.assertEqual(req["skill"],"dispatch")
            req=c.send(dict(obs=obs,mode="rule",history=[dict(reply=dict(status="completed"))]))
            self.assertEqual(req["skill"],"pick")
        finally:c.close()
