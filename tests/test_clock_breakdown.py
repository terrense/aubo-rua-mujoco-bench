"""Synthetic clock diagnostics only. Neither Kit nor the task judge is started."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from paired_isaac.clock_breakdown import COLUMNS, NS_MS, analyze, decompose, main
from paired_isaac.exchange import hashfile, read, write


def wait(extra=0):
    # Kit's first "enter" precedes the request and its final "send" is
    # outside the worker wait. Neither can be used as an integration bound.
    stamps = np.array([[0, 11, 12, 16, 17, 18, 20],
                       [20, 21, 22, 26, 27, 28, 30],
                       [30, 31, 32, 36, 37, 38, 42]], dtype=np.int64) * NS_MS
    row = dict(clock_version="wall-v2", request_ns=NS_MS, returned_ns=25*NS_MS,
               submit_ns=41*NS_MS+extra, latency_ms=24., tracking_error_ms=4+extra/(4*NS_MS),
               wait_ticks=3, age_ticks=3, submit_tick=3,
               obs=dict(obs_seq=0, tick=0, delivered_tick=0, sampled_tick=0),
               tick_timing_ns=[[10*NS_MS, 19*NS_MS], [20*NS_MS, 29*NS_MS], [30*NS_MS, 39*NS_MS]])
    return row, stamps


def fixture(root):
    batch = root / "batches" / "b1"
    folder = batch / "D01"
    folder.mkdir(parents=True)
    (root / "seals").mkdir()
    spec = dict(episode_id="D01", rho=.25, delay_ms=24.)
    write(root / "plan.json", {"episodes": [spec]})
    write(root / "environment.json", dict(clock_version="wall-v2", step_s=.002,
          clock_limits=dict(max_tracking_error_ms=4, max_observation_age_ticks=50),
          plan_sha256=hashfile(root / "plan.json")))
    write(folder / "spec.json", spec)
    write(batch / "backend.json", dict(timing_probe_ticks=0, episode_ids=["D01"]))
    write(batch / "completed.json", {})
    write(folder / "end.json", dict(steps=3))
    row, stamps = wait()
    write(folder / "public.jsonl", row)
    np.savez(batch / "step-cost.npz", ns=stamps, names=COLUMNS)
    write(root / "b1.telemetry.json", {})
    (root / "b1.log").touch()
    hashes = {p.relative_to(root).as_posix(): hashfile(p) for p in root.rglob("*")
              if p.is_file() and p.name not in ("plan.json", "environment.json")}
    write(root / "seals" / "b1.json", dict(ids=["D01"], hashes=hashes))
    return folder


class ClockBreakdown(unittest.TestCase):
    def test_exact_budget_includes_release_and_final_commit(self):
        for ns in (0, 1):
            row, stamps = wait(ns)
            result = decompose([row], stamps, .25, 24.)
            summary = result["per_request_stats"]
            self.assertEqual(result["over_4ms"], ns)
            self.assertEqual((result["started_before_return"], result["finished_by_return"]), (2, 1))
            self.assertEqual(summary["wall_budget_ms"]["max"], 40)
            self.assertEqual(summary["available_per_tick_ms"]["p50"], 32/3)
            self.assertEqual(result["per_tick_stats"]["phase_ms"]["step"]["p95"], 4)
            request, = result["per_request"]
            self.assertAlmostEqual(sum(request["phase_ms"].values()), 40+ns/NS_MS)
            self.assertEqual(request["phase_ms"]["first_release_slip"], 1)
            self.assertEqual(request["phase_ms"]["between_ticks"], 2)
            self.assertEqual(request["phase_ms"]["step"], 12)
            self.assertEqual([t["tick"] for t in request["ticks"]], [1, 2, 3])
            for t in request["ticks"]:
                self.assertEqual(sum(t["phase_ms"].values()), 9)

    def test_no_tick_is_not_an_empty_solve(self):
        r, stamps = wait()
        r.update(returned_ns=2*NS_MS, submit_ns=3*NS_MS, latency_ms=1.,
                 wait_ticks=0, age_ticks=0, submit_tick=0, tick_timing_ns=[])
        for rho in (0., 1.):
            result = decompose([dict(r, tracking_error_ms=rho*2)], stamps, rho)
            self.assertEqual(result["per_tick_stats"]["elapsed_ms"], {"n": 0})
            request, = result["per_request"]
            self.assertEqual(request["wall_budget_ms"], 4 if rho else None)
            self.assertEqual(sum(request["phase_ms"].values()), 2)

    def test_early_overlapping_incomplete_or_unread_ticks_are_invalid(self):
        r, stamps = wait()
        for wrong in (dict(age_ticks=2), dict(submit_tick=2), dict(wait_ticks=2),
                      dict(returned_ns=24*NS_MS, latency_ms=23.), dict(tracking_error_ms=3.9)):
            with self.assertRaises(ValueError):
                decompose([dict(r, **wrong)], stamps, .25)
        for i, j, value in ((0, 0, 8), (0, 1, 21), (2, 1, 37), (1, 0, 22)):
            r, _ = wait()
            r["tick_timing_ns"][i][j] = value * NS_MS
            with self.assertRaises(ValueError):
                decompose([r], stamps, .25)
        r, _ = wait()
        with self.assertRaises(ValueError):
            decompose([r, r], stamps, .25)
        stamps[1, 3] = 0
        with self.assertRaises(ValueError):
            decompose([r], stamps, .25)

    def test_multi_run_and_read_only_seal_checks(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            first = fixture(root / "first")
            fixture(root / "second")
            out = root / "report.json"
            argv = [str(root / "first"), str(root / "second"), "--out", str(out)]
            self.assertEqual(main(argv), 0)
            self.assertEqual([item["run"] for item in read(out)["runs"]], ["first", "second"])
            with self.assertRaises(FileExistsError):
                main(argv)
            with self.assertRaises(ValueError):
                main(argv[:-1] + [str(first / "forbidden.json")])
            (first / "public.jsonl").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                analyze(root / "first")
            proof = root / "second" / "seals" / "b1.json"
            proof.unlink()
            with self.assertRaises(ValueError):
                analyze(root / "second")
            self.assertFalse(proof.exists())


if __name__ == "__main__":
    unittest.main()
