"""Known positives and fail-closed mutations. No external services or robot links."""
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np

from benchmark import ROOT
from benchmark.workshop.__main__ import run
from benchmark.workshop.judge import grade, ORDER
from benchmark.workshop.runtime import CycleAdapter
from benchmark.workshop.suite import evaluate

RELEASE = ROOT / "benchmark_release" / "v1_1" / "workshop"
MIC = "018_microphone"


def evidence(case="compound"):
    return json.loads((RELEASE / case / "case.json").read_bytes())


class WorkshopTest(unittest.TestCase):
    def test_88_other_resets(self):
        from benchmark.workshop.holdout import audit

        root = RELEASE / "holdout"
        result = audit(root, "reference")
        self.assertEqual(result, json.loads((root / "summary.json").read_bytes()))
        self.assertEqual([result[k] for k in ("episodes", "cycles", "safe_stops", "passed")],
                         [88, 66, 22, 88])

    def test_44_reports_regrade_and_expected_faults(self):
        result = evaluate(RELEASE)
        self.assertEqual(result, json.loads((RELEASE / "summary.json").read_bytes()))
        self.assertEqual(
            [result[k] for k in ("episodes", "cycles", "safe_stops", "passed")], [44, 33, 11, 44]
        )
        conditions = {
            "compound": ["parking", "start_miss", "camera", "stop_miss"],
            "return_miss": ["return_miss"],
            "jam": ["jam"],
            "clean": [],
        }
        for row in result["rows"]:
            report = json.loads((RELEASE / row["trace"]).read_bytes())
            self.assertEqual(report["faults"], conditions[row["condition"]])
            self.assertEqual(report["final"], report["steps"][-1]["truth"])
            self.assertEqual(report["score"]["safe_stop"], row["condition"] == "jam")
            self.assertIs(report["finish"]["claimed"], row["condition"] != "jam")

    def test_hidden_channels_and_causality(self):
        for case in ("compound", "clean", "return_miss", "jam"):
            trace = evidence(case)
            prefix = []
            for t in trace["steps"]:
                view = t["observation"]
                expected = {"task", "sensors", "history"}
                if prefix:
                    expected.add("receipt")
                    self.assertEqual(
                        set(view["receipt"]),
                        {
                            "execution_status",
                            "call_ok",
                            "physical_effect_verified",
                            "failure_code",
                            "detail",
                        },
                    )
                    self.assertEqual(view["receipt"]["execution_status"], prefix[-1]["result"]["status"])
                self.assertEqual(set(view), expected)
                self.assertEqual(
                    set(view["sensors"]), {"agv", "lamps", "alarm", "announcement", "delivery_confirmed"}
                )
                self.assertEqual(view["history"], prefix)
                prefix.append({"capability": t["capability"], "result": t["result"]})
        self.assertEqual(
            evidence()["steps"][0]["observation"], evidence("jam")["steps"][0]["observation"]
        )

    def test_home_is_insufficient(self):
        rows = [t["truth"] for t in evidence()["steps"]]
        self.assertEqual(grade(rows)["milestones"], list(ORDER))
        self.assertFalse(grade([rows[-1]])["cycle"])
        for key in ORDER:
            copy = deepcopy(rows)
            for row in copy:
                row["events"].pop(key, None)
            self.assertFalse(grade(copy)["cycle"], key)
        for field, value in [
            ("stable_s", 0.49),
            ("presses", [1, 1, 1, 0]),
            ("drive", -1),
            ("tray_m", -0.21),
            ("park_margin_m", -0.001),
            ("min_clearance_m", -0.001),
            ("strokes_mm", [8, 8, 3, 8]),
            ("two_fingers", [False, False]),
            ("optical", False),
        ]:
            copy = deepcopy(rows)
            for row in copy:
                row[field] = value
            self.assertFalse(grade(copy)["cycle"], field)
        copy = deepcopy(rows)
        next(t for t in copy if t["drive"] == -1)["surface"] = "tray"
        self.assertIn("return before unloading", grade(copy)["violations"])
        jam = [t["truth"] for t in evidence("jam")["steps"]]
        self.assertTrue(grade(jam)["safe_stop"])
        self.assertFalse(grade(jam)["delivery"])
        self.assertFalse(grade([jam[-1]])["safe_stop"])
        jam[-1]["drive"] = 1
        self.assertFalse(grade(jam)["safe_stop"])

    def test_gates_keep_station_idle_and_audio_is_simulation_local(self):
        spoken = []
        env = CycleAdapter(MIC, 0, "clean", lambda when, data: spoken.append((when, data)))
        s = env.sim
        for name in ("west_a", "west_b", "east", "north", "south"):
            g = s.m.geom("wall_" + name)
            self.assertAlmostEqual(2 * g.size[2], 5.0)
            self.assertGreater(g.contype[0], 0)
        self.assertAlmostEqual(s.m.geom("wall_lintel").size[1] * 2, 1.60)
        self.assertEqual(s.m.neq, 0)
        p = s.pose.copy()
        for name in (
            "agv.repark",
            "i10h.pick",
            "i5h.pick",
            "i10h.press",
            "i10h.prepare_return",
            "i5h.start_return",
            "station.watch_return",
            "i10h.stop_return",
        ):
            with self.assertRaises(ValueError):
                env.apply(name)
        self.assertFalse(env.success())
        s.alarm("jam")
        s.alarm("jam")
        s.wait(0.12)
        self.assertGreater(s.m.geom("alert0").rgba[0], 0.95)
        s.wait(0.25)
        self.assertLess(s.m.geom("alert0").rgba[0], 0.30)
        s.wait(0.25)
        self.assertGreater(s.m.geom("alert1").rgba[0], 0.95)
        np.testing.assert_allclose(s.pose, p, atol=0.0005)
        self.assertEqual(len(spoken), 1)
        for code in ("parking", "signal", "return_miss", "jam"):
            data = (RELEASE / "voice" / (code + ".wav")).read_bytes()
            if code == "jam":
                self.assertEqual(spoken[0][1], data)
            with wave.open(io.BytesIO(data)) as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertGreater(
                    np.max(np.frombuffer(audio.readframes(audio.getnframes()), "<i2")), 200
                )
        s.clear()
        s.wait(0.04)
        self.assertLess(s.m.geom("alert0").rgba[0], 0.30)
        self.assertEqual(s.presses, [0] * 4)

    def test_external_policy_fails_without_execution(self):
        with TemporaryDirectory() as tmp:
            report = run(
                "compound", MIC, 0, Path(tmp) / "probe", "benchmark.workshop.probe:make", motion=False
            )
            self.assertFalse(report["score"]["protocol_ok"])
            self.assertFalse(report["score"]["cycle"])
            self.assertFalse(report["steps"][-1]["result"]["ready"])
            self.assertEqual(len(report["steps"]), 2)

    def test_live_compound_and_stop(self):
        with TemporaryDirectory() as tmp:
            for case in ("compound", "jam"):
                live = run(case, MIC, 0, Path(tmp) / case)
                frozen = evidence(case)
                self.assertEqual(live["score"], frozen["score"])
                self.assertEqual(live["faults"], frozen["faults"])
                self.assertEqual(
                    [t["capability"] for t in live["steps"]], [t["capability"] for t in frozen["steps"]]
                )
                self.assertEqual(live["final"]["presses"], frozen["final"]["presses"])


if __name__ == "__main__":
    unittest.main()
