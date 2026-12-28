import json,tempfile,unittest
from pathlib import Path
from benchmark.pairing.exchange import freeze
from benchmark.pairing.shared.wire import *
from benchmark.pairing.shared.public import filter_signals,validate,interface,respond
from benchmark.pairing.client import Gate,Client
from benchmark.pairing.rua_policy import action,Decide,Finish


class TestPairedProtocol(unittest.TestCase):
    def row(self):
        x=dict.fromkeys(KEYS,"s")
        return dict(x,protocol=PROTOCOL,units=UNITS,layout=1,seed=3,budget=48,limit_ticks=30000,
                    replicate=0,clock="1",valid=True,passed=True,episode_id="example",checks={"ok":True})

    def test_missing_and_duplicates(self):
        x=self.row()
        self.assertEqual(compare_rows([x],[])["cells"]["unpaired"],1)
        self.assertRaises(ValueError,index,[x,x])
        self.assertEqual(compare_rows([x],[dict(x,passed=False)])["cells"]["mujoco_only"],1)
        for k in ("permissions","clock","spec_hash","contract_sha256","policy_hash","budget"):
            value={"clock":"0","budget":32}.get(k,"other")
            self.assertEqual(compare_rows([x],[dict(x,**{k:value})])["cells"]["unpaired"],2)
        self.assertRaises(ValueError,index,[dict(x,protocol="wrong")])
        self.assertRaises(ValueError,index,[dict(x,units=["mm"])])

    def test_plan_and_integrity(self):
        with tempfile.TemporaryDirectory() as path:
            d=Path(path)/"temp"
            d.mkdir()
            row=self.row()
            write(d/"run.json",dict(engine="mujoco",contract_sha256="s",units=UNITS,protocol=PROTOCOL))
            write(d/"plan.json",[row])
            lines(d/"episodes.jsonl",[])
            dest=freeze(d,Path(path)/"sealed")
            self.assertRaises(ValueError,checked_run,dest)
            (dest/"run.json").write_bytes(b"{}")
            self.assertRaises(ValueError,verify,dest)

    def test_window_edge(self):
        self.assertTrue(window(.403216))
        self.assertFalse(window(.405))
        self.assertFalse(window(.253))
        self.assertEqual(status(.410,0,1,True),dict(motion_stopped=True,drive_enabled=True,rim_visible=True,center_in_pick_window=False))

    def test_public_surface(self):
        for task in ("D01","C04","H02"):
            variants=("normal","miss","jam") if task=="D01" else ("low","high")
            views=[interface(dict(task=task,variant=v),"rule") for v in variants]
            self.assertTrue(all(v==views[0] for v in views))
            self.assertFalse(any(t in str(views) for t in ("case_id","variant","seed","mass_kg","asset_id","solve_task")))
        self.assertRaises(ValueError,filter_signals,"H02",dict(holding=False,scale_N=None,true_light=1),"rule")

    def test_cached_request(self):
        class E:
            count=0
            def act(self,skill,args):
                self.count+=1
                return dict(status="completed",private_answer="secret")
        env=E()
        gate=Gate(env,2)
        req=dict(op="act",skill="pick",args={},obs_seq=0,request_id="aaa")
        o=dict(obs_seq=0,tools=["pick"])
        self.assertEqual(gate.submit(req,o),{"status":"completed"})
        gate.submit(req,dict(obs_seq=1))
        self.assertEqual((env.count,gate.left),(1,1))
        self.assertRaises(ValueError,gate.submit,dict(req,skill="drop"),o)
        self.assertRaises(ValueError,validate,dict(req,args={"seed":1}),o)
        self.assertRaises(ValueError,validate,dict(req,obs_seq=1),o)

    def test_snapshot_bridge(self):
        self.assertEqual(action(Decide("press_start"))["op"],"act")
        self.assertEqual(action(Finish(False,"isolated"))["claim"],"isolated")
        self.assertEqual(action(Finish(True))["claim"],"delivered")

    def test_process_and_open_schedule(self):
        c=Client()
        try:
            o=dict(**interface(dict(task="D01",variant="jam"),"open"),sensors={},remaining=48)
            x=dict(obs=o,history=[],mode="open")
            y=c.send(x)
            self.assertEqual(y,respond(x))
            self.assertEqual(y["schedule"][-1]["op"],"finish")
            self.assertTrue(all(set(r).issubset({"op","claim","skill","args"}) for r in y["schedule"]))
        finally:c.close()
