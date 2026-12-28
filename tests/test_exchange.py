"""Synthetic exchange fixtures. The test sandbox is never the real exchange."""
from __future__ import annotations

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paired_isaac import ROOT, PROTOCOL
from paired_isaac import exchange as x
from paired_isaac import compare as c


def sample(i=0, **changes):
    data = dict(episode_id=f"fixture-{i}", task="D01", layout=i//10, seed=1000+i,
                variant="base", fault_schedule_id="normal", replicate=0, group_id=f"group-{i}",
                case_id=f"fixture-D01-{i}", policy_hash="a"*64, permissions=["observe","act"],
                clock={"rho":0,"mode":"paused"}, budget={"rounds":48,"ticks":20000},
                spec_sha256="b"*64, implementation_sha256="c"*64, status="valid", passed=True)
    return dict(data, **changes)


def formal(i=0, **changes):
    return dict(protocol=PROTOCOL, contract_sha256="e"*64, units=x.UNITS, **sample(i,**changes))


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        (ROOT/"runs").mkdir(exist_ok=True)
        d = TemporaryDirectory(prefix="exchange-test-", dir=ROOT/"runs")
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)
        self.root = self.tmp/"exchange"
        self.rows = [sample(), sample(1,passed=False,reason="button did not close")]
        self.raw = self.tmp/"raw"
        for r in self.rows:
            src = self.raw/r["episode_id"]
            src.mkdir(parents=True)
            (src/"physics.npz").write_bytes(b"fixture")
            (src/"episode.json").write_bytes(b'{"preserve":true}')
        ctx = patch.dict(os.environ, {"RFB_EXCHANGE":str(self.root),"RFB_CONTRACT_SHA256":""})
        ctx.start()
        self.addCleanup(ctx.stop)

    def publish(self, rows=None, run_id="demo"):
        return x.export(self.rows if rows is None else rows,run_id,episode_root=self.raw,
                        publish=True,provisional=True,metadata={"run":"fixture"})

    def reseal(self, p):
        (p/"SHA256SUMS").write_bytes(x.checksums(p))
        (p/"READY").write_text(x.hashfile(p/"SHA256SUMS"),encoding="ascii")

    def test_immutable_result_and_peer_absence(self):
        d = self.publish()
        self.assertEqual(d, self.root/"results/isaac/demo")
        obj = x.check_result(d, "isaac")
        self.assertEqual(obj["run"]["metadata"], {"run":"fixture"})
        self.assertEqual(x.read(d/"episodes/fixture-0/episode.json"), {"preserve":True})
        self.assertEqual(obj["sha256"], (d/"READY").read_text("ascii").strip())
        with self.assertRaises(ValueError):
            self.publish()
        report = c.compare([d],out=self.tmp/"review")
        self.assertEqual((report["counts"]["paired"],report["counts"]["unpaired"]),(0,2))
        self.assertEqual(report["contract"]["mujoco_ready"],[])
        self.assertFalse((self.root/"results/mujoco").exists())
        self.assertFalse((self.root/"contracts").exists())
        with (self.tmp/"review/differences.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["mujoco_passed"] for r in rows], ["",""])
        self.assertEqual(rows[-1]["isaac_reason"], "button did not close")
        with self.assertRaises(ValueError):
            c.compare([d],out=self.tmp/"review")

    def test_missing_row_tamper_and_undeclared_member(self):
        d = self.publish()
        (d/"extra").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError,"incomplete"):
            x.check_result(d)
        (d/"extra").unlink()
        (d/"episodes/fixture-1/physics.npz").write_bytes(b"mutated")
        with self.assertRaisesRegex(ValueError,"checksum"):
            x.check_result(d)
        (d/"episodes.jsonl").write_bytes(x.canonical(x.jsonl(d/"episodes.jsonl")[0])+b"\n")
        self.reseal(d)
        with self.assertRaisesRegex(ValueError,"missing row"):
            x.check_result(d)

    def test_no_ready_on_partial_copy(self):
        bad = self.rows+[sample(2)]
        with self.assertRaises(OSError):
            self.publish(bad)
        self.assertFalse((self.root/"results/isaac/demo").exists())
        with self.assertRaises(ValueError):
            x.export(self.rows,"bad",publish=True)
        with self.assertRaises(ValueError):
            x.export(self.rows,"bad2",publish=True,provisional=True)
        with self.assertRaises(ValueError):
            x.export(self.rows,"bad3",out=self.root/"contracts/bad3",provisional=True)
        self.assertFalse((self.root/"contracts").exists())

    def test_schema(self):
        for mutation in (dict(protocol="rfb-paired-v2"), dict(units=dict(x.UNITS,mass="g")),
                         dict(units=dict(x.UNITS,quaternion="XYZW")),dict(layout=True),
                         dict(episode_id="../other"),dict(episode_id="x/y"),
                         dict(status="timeout",passed=True),dict(status="infra_invalid",passed=False),
                         dict(clock={}),dict(policy_hash=None),dict(budget=True),dict(contract_sha256="a"*64)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.publish([dict(sample(),**mutation)])
        with self.assertRaisesRegex(ValueError,"duplicate matching key"):
            self.publish([sample(),sample(episode_id="other")])
        with self.assertRaisesRegex(ValueError,"duplicate episode"):
            self.publish([sample(),sample(1,episode_id="FIXTURE-0")])
        for text in ('{"a":1,"a":2}','{"x": NaN}','{"x":1e9999}'):
            with self.assertRaises(ValueError):
                x.loads(text)

    def test_discovery_unready_invalid_and_unsupported(self):
        p = self.root/"contracts"/("a"*64)
        p.mkdir(parents=True)
        self.assertEqual(x.discover()["incomplete"],[p.name])
        (p/"READY").touch()
        self.assertEqual(x.discover()["status"],"unverified")
        x.write(p/"manifest.json",dict(protocol=PROTOCOL,units=x.UNITS,dt_s=.002))
        for n in ("tasks.json","dev_cases.jsonl","expected.json"):
            x.write(p/n, {"fixture":True})
        for n in ("schemas","judge","fixtures"):
            (p/n).mkdir()
            x.write(p/n/"dummy.json",{"fixture":True})
        self.reseal(p)
        p = p.rename(p.with_name(x.hashfile(p/"SHA256SUMS")))
        info = x.discover()
        self.assertTrue(info["candidates"][0]["integrity"])
        self.assertFalse(info["candidates"][0]["self_test"])
        self.assertIsNone(info["contract_sha256"])
        (p/"extra").touch()
        self.assertFalse(x.discover()["candidates"][0]["integrity"])

    def test_authorized_contract_selection_and_conflict(self):
        for name in ("a"*64,"b"*64):
            p = self.root/"contracts"/name
            p.mkdir(parents=True)
            (p/"READY").touch()
        def validated(path):
            return dict(contract_sha256=path.name,integrity=True,self_test=True)
        with patch.object(x,"_contract",validated):
            self.assertEqual(x.discover()["status"],"conflict")
            self.assertEqual(x.discover(pin="a"*64)["contract_sha256"],"a"*64)
            self.assertIsNone(x.discover(pin="c"*64)["contract_sha256"])

    def test_four_cells_and_full_outer(self):
        a = [formal(i,passed=i%2==0) for i in range(5)]
        b = [formal(i,passed=i<2,geometry_sha256="9"*64) for i in (0,1,2,3,5)]
        rows = c.join(a,b,contract="e"*64)
        counts = c._counts(rows)
        self.assertEqual([counts[k] for k in c.CELLS],[1,1,1,1])
        self.assertEqual(counts["reasons"],{"missing_isaac":1,"missing_mujoco":1})
        self.assertEqual(len(rows),6)
        for p in rows:
            if p["classification"] != "unpaired":
                self.assertIn("geometry_sha256",p["implementation_differences"])
        self.assertEqual(c.summary(rows)[0]["inference"]["scope"],"case_diagnostics_only")
        with self.assertRaisesRegex(ValueError,"duplicate key"):
            c.join(a+a,b,contract="e"*64)

    def test_reject_mismatches(self):
        for k,v in dict(policy_hash="9"*64,permissions=["extra"],clock={"rho":1},budget=32,
                        spec_sha256="7"*64,contract_sha256="8"*64,case_id="changed",
                        prompt_sha256="9"*64,policy_params={"temperature":.7}).items():
            rows=c.join([formal()],[dict(formal(),**{k:v})],contract="e"*64)
            self.assertEqual(c._counts(rows)["paired"],0,k)
            self.assertEqual(len(rows),2)
            self.assertIn(k,rows[0]["mismatch_fields"])
        for state in ("unrun","infra_invalid","insufficient_evidence"):
            rows=c.join([formal()],[formal(status=state,passed=None)],contract="e"*64)
            self.assertEqual(c._counts(rows)["paired"],0)
        rows=c.join([formal()],[formal(status="timeout",passed=False)],contract="e"*64)
        self.assertEqual(c._counts(rows)["isaac_only_pass"],1)
        self.assertEqual(c.summary(rows)[0]["mujoco"]["timeout"],1)

    def test_first_divergence_and_clustering(self):
        a = [formal(i,events=[{"kind":"start","tick":i}]) for i in range(10)]
        b = [formal(i,passed=False,events=[{"kind":"start","tick":i+1}]) for i in range(10)]
        rows = c.join(a,b,contract="e"*64)
        self.assertEqual(rows[0]["diagnosis"]["event_index"],0)
        self.assertEqual(c.summary(rows)[0]["inference"]["interval"],[1,1])
        for r in a+b:
            r["group_id"]="same"
        rows = c.join(a,b,contract="e"*64)
        self.assertIsNone(c.summary(rows)[0]["inference"]["interval"])


    def test_real_fixture_process_then_incremental_join(self):
        # A local toy judge and a foreign fixture package live ONLY in this test directory.
        p = self.root/"contracts"/"draft"
        p.mkdir(parents=True)
        x.write(p/"manifest.json",dict(protocol=PROTOCOL,units=x.UNITS,dt_s=.002,source_commit="fake",
             patch_sha256="0"*64,criteria_version="toy",clock="step",seed_version="toy"))
        for n in ("tasks.json","dev_cases.jsonl"):
            x.write(p/n, {"fixture":True})
        for n in ("schemas","judge","fixtures"):
            (p/n).mkdir()
            x.write(p/n/"dummy.json",{"ticks":[4,5]})
        x.write(p/"expected.json",[dict(passed=False,tick=4),dict(passed=True,tick=5)])
        self.reseal(p)
        p = p.rename(p.with_name(x.hashfile(p/"SHA256SUMS")))
        script = self.tmp/"toy.py"
        script.write_text("""
from pathlib import Path
import json,sys
req = json.load(sys.stdin)
answer = {"contract_sha256":req["contract_sha256"]}
if req["operation"]=="fixtures":
    ticks = json.loads((Path(req["contract_dir"])/"fixtures/dummy.json").read_bytes())["ticks"]
    answer["results"] = [{"passed":t>=5,"tick":t} for t in ticks]
else:
    d = Path(req["result_dir"])
    answer["source_sha256"] = req["source_sha256"]
    answer["results"] = [dict(episode_id=f.name,status="valid",passed=True,reasons=[],checks={"fixture":True})
                         for f in sorted((d/"episodes").iterdir())]
print(json.dumps(answer))
""",encoding="utf-8")
        self.assertEqual(x.discover(adapter=script)["contract_sha256"],p.name)
        src = self.publish()
        src_sha = x.verify_files(src)
        rows = [dict(r,contract_sha256=p.name) for r in self.rows]
        other = x.export(rows,"fixturepeer",out=self.tmp/"peer",adapter=script,episode_root=self.raw)
        manifest = x.read(other/"run.json")
        (other/"run.json").unlink()
        x.write(other/"run.json",dict(manifest,engine="mujoco"))
        self.reseal(other)
        before = c.compare([src],[other],out=self.tmp/"before",adapter=script)
        self.assertEqual(before["counts"]["paired"],0)
        after = c.compare([src],[other],out=self.tmp/"after",adapter=script,rejudge=True)
        self.assertEqual(after["counts"]["paired"],2)
        self.assertEqual(after["counts"]["isaac_only_pass"],1)
        self.assertEqual(x.verify_files(src),src_sha)
        fresh = x.jsonl(self.tmp/"after/differences.jsonl")
        self.assertFalse(fresh[1]["isaac"]["original_judgment"]["passed"])
        script.write_text(script.read_text("utf-8").replace("t>=5","t>5"),encoding="utf-8")
        self.assertEqual(x.discover(adapter=script)["status"],"unverified")
        with self.assertRaises(ValueError):
            c.compare([src],out=self.tmp/"bad",adapter=script,rejudge=True)

    def test_unknown_checks_never_allow_a_pass(self):
        self.publish([sample(passed=False,checks={"failed":False,"unknown":None})])
        for passed in (True,False):
            with self.assertRaisesRegex(ValueError,"checks disagree"):
                self.publish([sample(passed=passed,checks={"known":True,"unknown":None})],"partial")

    def test_immutable_raw_pin(self):
        rows = [dict(sample(),raw_sha256={"physics.npz":"0"*64})]
        with self.assertRaisesRegex(ValueError,"raw evidence"):
            self.publish(rows)
        self.assertFalse((self.root/"results/isaac/demo").exists())


if __name__ == "__main__":
    unittest.main()
