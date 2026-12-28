"""Synthetic integrity fixtures only. Never count these as measurements."""
import tempfile
import unittest
from pathlib import Path

from benchmark.pairing import crosswalk as cw
from benchmark.pairing.shared import wire as w


def seal(root):
    b = w.sums(root)
    (root / "SHA256SUMS").write_bytes(b)
    (root / "READY").write_text(w.sha(b)+"\n", encoding="ascii")


def fixture(folder, engine, *, seed=1000, mass=.045, delay=0, event="pick",
            passed=True, missing_event=None, missing_body=None, **overrides):
    eid = engine + str(seed)
    sub = folder / "episodes" / eid
    sub.mkdir(parents=True)
    plan = dict(protocol=w.PROTOCOL, units=w.UNITS, contract_sha256="a"*64, task="C04",
                layout=0, seed=seed, variant="low", fault_schedule_id="normal", replicate=0,
                spec_hash="s", policy_hash="r", permissions="visible", clock="0",
                budget=48, limit_ticks=30000, group_id="g"+str(seed), case_id=str(seed),
                prompt_hash="p", episode_id=eid)
    plan.update(overrides)
    z = [0., 0., 0.]
    q = [1., *z]
    body = dict(name="load", mass=mass, position=z, wxyz=q, com=z, com_world=z,
                inertia_q=q, inertia=[1e-4]*3, collision=[dict(type=6, mesh=-1, size=[.02]*3,
                position=z, wxyz=q, friction=[1., .01, .001])])
    if missing_body:
        del body[missing_body]
    state = dict(t0=0., dt=.002, world="RH/Z+", neq=0, supports=["base"], bodies=[body],
                 qpos=[*z, *q], qvel=[0.]*6,
                 robot_joints=[dict(name="free", type=0, axis=z, pos=z, limits=[0., 0.])])
    row = dict(plan, valid=True, passed=passed, reason="ok" if passed else "grasp",
               checks={"grasp": passed}, controller_hash=engine, physics_hash=w.identity(state),
               implementation_hash=w.identity([engine, state]), asset_id=["example"],
               physical_variant_id="v", end_tick=100+delay)
    events = [dict(episode_id=eid, phase="pre", tick=t, source="runner", actor="agent", kind=k,
                   unit="1", raw_ref="public.jsonl#0", value=dict(request_id=eid, op=op))
              for t, k, op in [(0, "plan", "start"), (10+delay, "commit", event),
                               (100+delay, "terminate", "finish")]]
    if missing_event:
        del events[1][missing_event]
    w.write(folder / "run.json", dict(engine=engine, protocol=w.PROTOCOL, units=w.UNITS,
                                     contract_sha256="a"*64, plan_hash=w.identity([plan])))
    w.write(folder / "plan.json", [plan])
    w.lines(folder / "episodes.jsonl", [row])
    w.write(sub / "initial.json", state)
    w.lines(sub / "events.jsonl", events)
    seal(folder)
    return folder


class Crosswalk(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.left = fixture(self.root / "left", "mujoco")
        self.i = 0

    def other(self, engine="isaac", **kw):
        self.i += 1
        return fixture(self.root / str(self.i), engine, **kw)

    def test_pending_full_outer_and_seal(self):
        second = self.other("mujoco", seed=1001)
        report = cw.compare([self.left, second])
        self.assertEqual(report["status"], "pending_isaac")
        self.assertEqual(report["cells"]["unpaired"], 2)
        self.assertEqual(report["valid_pairs"], 0)
        report = cw.compare([self.left, second], [self.other(), self.other(seed=1002)])
        self.assertEqual(report["outer"], 3)
        self.assertEqual(report["cells"]["both"], 1)
        self.assertEqual(report["reasons"], {"missing_mujoco": 1, "missing_isaac": 1})
        self.assertEqual(report["clustered"][0]["status"], "diagnostic_only")
        out = cw.publish(report, self.root)
        self.assertEqual(len(w.records(out / "rows.jsonl")), 3)
        self.assertNotEqual(out, cw.publish(report, self.root))
        w.verify(out)

    def test_duplicate_missing_plan_row_wrong_version_and_units(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cw.compare([self.left, self.other("mujoco")])
        for kwargs in [dict(protocol="bad"), dict(units=["inch"])]:
            with self.assertRaisesRegex(ValueError, "protocol/units"):
                cw.compare([self.left], [self.other(**kwargs)])
        right = self.other()
        w.lines(right / "episodes.jsonl", [])
        with self.assertRaisesRegex(ValueError, "integrity"):
            cw.compare([self.left], [right])
        seal(right)
        with self.assertRaisesRegex(ValueError, "plan coverage"):
            cw.compare([self.left], [right])

    def test_no_primary_pair_on_identity_mismatch(self):
        for key, value in (("prompt_hash", "x"), ("permissions", "x"), ("policy_hash", "x"),
                           ("budget", 64), ("clock", "1"), ("spec_hash", "x")):
            report = cw.compare([self.left], [self.other(**{key: value})])
            self.assertEqual(report["reasons"], {"different:"+key: 2})
            self.assertEqual(report["valid_pairs"], 0)
        right = self.other()
        row = w.records(right / "episodes.jsonl")[0]
        row.pop("prompt_hash")
        w.lines(right / "episodes.jsonl", [row])
        seal(right)
        with self.assertRaisesRegex(ValueError, "prompt_hash"):
            cw.compare([self.left], [right])

    def test_first_divergence_and_jitter(self):
        def pair(**kw):
            return cw.compare([self.left], [self.other(**kw)])["rows"][0]
        r = pair(mass=.075, delay=3, passed=False)
        self.assertEqual(r["cell"], "mujoco_only")
        self.assertEqual(r["initial"]["first_outside"]["field"], "initial.bodies.load.mass")
        self.assertEqual(r["events"]["first_outside_timing"]["delta_ms"], 6)
        self.assertIsNone(r["events"]["first_semantic"])
        self.assertEqual(r["delta_ms"]["end_tick"], 6)
        self.assertEqual(r["changed_checks"], ["grasp"])
        self.assertIn("controller_hash", r["differences"])
        r = pair(mass=.0452, delay=1)
        self.assertIsNone(r["initial"]["first_outside"])
        self.assertIsNone(r["events"]["first_outside_timing"])
        self.assertEqual(r["events"]["first_timing"]["delta_ms"], 2)
        self.assertEqual(pair(event="place")["events"]["first_semantic"]["index"], 1)

    def test_missing_evidence_not_agreement(self):
        for kwargs in (dict(missing_event="unit"), dict(missing_body="com")):
            report = cw.compare([self.left], [self.other(**kwargs)])
            self.assertEqual(report["cells"]["invalid"], 1)
            self.assertEqual(report["valid_pairs"], 0)
            self.assertIn("isaac", report["rows"][0]["error"])


if __name__ == "__main__":
    unittest.main()
