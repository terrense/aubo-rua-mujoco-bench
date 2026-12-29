"""Synthetic package tests only. No catalog, simulator, model or Git calls."""
from argparse import Namespace
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from benchmark.pairing.shared import wire
from benchmark.runner import pair


class PackageTest(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = Path(ctx.enter_context(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.root = root
        self.args = Namespace(series="holdout", out=root/"result", register_only=False)
        self.pin = {key: "mock" for key in pair.PIN_FIELDS}
        scene = root/"benchmark/verifiers/a01.py"
        scene.parent.mkdir(parents=True)
        scene.write_bytes(b"test fixture")
        ctx.enter_context(patch.object(pair, "ROOT", root))
        ctx.enter_context(patch.object(pair, "GRADER", wire.sha(scene.read_bytes())))
        ctx.enter_context(patch.object(pair, "CASE", ("TEST", 7, 999)))
        ctx.enter_context(patch.dict(os.environ, RFB_ISAAC_PYTHON=str(scene)))
        audit = ModuleType("benchmark.verifiers.rgb_audit")
        audit.frozen = lambda revision, filename: b"test fixture"
        audit.audit = self.audit
        invoke = ModuleType("benchmark.runner.invoke")
        invoke.settings = lambda: pair.MODEL
        ctx.enter_context(patch.dict(sys.modules, {audit.__name__: audit, invoke.__name__: invoke}))
        self.calls = []
        self.keys = {"mujoco": 1, "isaac": 1}

    def launch(self, args, pin, task):
        self.calls.append(args.backend)
        args.out.mkdir()
        manifest = dict(backend=args.backend, registration=args.registration, series=args.series,
                        action={"model": pair.MODEL},
                        key=dict(task=task, layout=args.layout, seed=args.seed, variant="baseline"))
        wire.write(args.out/"manifest.json", manifest)
        wire.write(args.out/"result.json", dict(before={"steps": 140}, after={"steps": 140}))
        (args.out/"SHA256SUMS").write_bytes(wire.sums(args.out))
        return 1

    def audit(self, path):
        wire.verify(path, ready=False)
        return self.pin, self.keys[path.name], dict(backend=path.name, dispatched=False,
                                                     passed=False, first_failure="localize")

    def test_initial_and_regression(self):
        self.args.register_only = True
        self.assertEqual(pair.run_pair(self.args, self.pin, self.launch), 0)
        self.assertEqual(self.calls, [])
        self.args.register_only = False
        self.assertEqual(pair.run_pair(self.args, self.pin, self.launch), 1)
        path = self.args.out/"holdout"
        row = pair.verify_pair(path)
        self.assertEqual(row["actual"], 2)
        self.assertEqual(row["passed"], 0)
        with self.assertRaises(ValueError):
            pair.run_pair(self.args, self.pin, self.launch)
        with self.assertRaises(FileExistsError):
            pair.run_pair(Namespace(series="holdout", register_only=False, out=self.root/"elsewhere"),
                          self.pin, self.launch)
        self.args.series = "regression"
        self.assertEqual(pair.run_pair(self.args, self.pin, self.launch), 1)
        new = pair.verify_pair(next(self.args.out.glob("regression-*")))
        self.assertEqual(new["split"], "regression")
        self.assertEqual(new["original"], row["registration"])
        self.assertEqual(self.calls, ["mujoco", "isaac"]*2)
        with self.assertRaises(ValueError):
            pair.verify_pair(path, "wrong preregistration")
        (path/"isaac/result.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            pair.verify_pair(path)

    def test_mismatched_wire_key(self):
        self.keys["isaac"] = 2
        with self.assertRaisesRegex(ValueError, "unpaired"):
            pair.run_pair(self.args, self.pin, self.launch)

    def test_registration_drift(self):
        self.args.register_only = True
        pair.run_pair(self.args, self.pin, self.launch)
        self.args.register_only = False
        self.pin["bench_sha"] = "changed"
        with self.assertRaises(ValueError):
            pair.run_pair(self.args, self.pin, self.launch)
        self.assertEqual(self.calls, [])

    def test_board_keeps_only_verified_attempts_scored(self):
        from benchmark.verifiers.scorecard import scorecard
        self.args.register_only = True
        pair.run_pair(self.args, self.pin, self.launch)
        folder = self.args.out/"holdout"
        _, expected = pair.registered(folder)
        board = scorecard(self.args.out, expected)
        self.assertEqual(board["holdout"]["status"], "registered")
        self.assertIsNone(board["holdout"]["passed"])
        with self.assertRaises(ValueError):
            scorecard(self.args.out, "wrong")
        self.args.register_only = False
        pair.run_pair(self.args, self.pin, self.launch)
        self.args.series = "regression"
        pair.run_pair(self.args, self.pin, self.launch)
        board = scorecard(self.args.out, expected)
        self.assertEqual(board["holdout"]["passed"], 0)
        self.assertEqual(board["regressions"][0]["change_vs_first"], 0)
        self.assertFalse(board["official_score"])
        (folder/"SHA256SUMS").unlink()
        board = scorecard(self.args.out, expected)
        self.assertEqual(board["holdout"]["status"], "incomplete")
        self.assertIsNone(board["holdout"]["passed"])
        self.assertNotIn("change_vs_first", board["regressions"][0])
        self.assertEqual(board["regressions"][0]["passed"], 0)
