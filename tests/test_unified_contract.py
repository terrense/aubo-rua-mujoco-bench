"""Shared CPython and Kit-interpreter tests. No simulator initialization."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmark.adapters import binding
from benchmark.catalog import public_task
from benchmark.pairing.shared import wire
from benchmark.runner.frames import to_core, to_rfb
from benchmark.runner.lock import ROOT, load, verify_imports

PIN = load()
from benchmark.runner.control import Code, Probe, Status, request


class Device:
    limits = (-2, 2)
    calls = 0
    collision = False
    steps = 0
    value = 0.
    stopped = True

    def observe(self):
        return dict(joint_name="test", joint_rad=self.value, velocity_rad_s=0.,
                    collision=self.collision, steps=self.steps, sim_time_s=.002*self.steps,
                    hidden="never exposed")

    def move(self, target, steps):
        self.calls += 1
        self.value = target
        self.steps += steps

    def stop(self):
        return self.stopped


class Shared(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.native = Device()
        self.probe = Probe(self.native, Path(self.tmp.name)/"actions.sqlite")
        self.addCleanup(self.probe.ledger.close)

    def command(self):
        return request(self.probe.episode, self.probe.snapshot, .02)

    def test_success_and_idempotency(self):
        req = self.command()
        result = self.probe.submit(req)
        self.assertEqual(result.execution_status, Status.COMPLETED)
        self.assertTrue(result.physical_effect_verified)
        self.assertEqual(result, self.probe.submit(req))
        self.assertEqual(self.native.calls, 1)
        req.arguments["target_rad"] = .01
        self.assertRaises(ValueError, self.probe.submit, req)
        self.assertEqual(1, self.probe.snapshot.state_version)

    def test_frames(self):
        self.assertEqual(to_core((1,0,0,0)), (0,0,0,1))
        self.assertEqual(to_core((.5,.5,.5,-.5)), (.5,.5,-.5,.5))
        self.assertEqual(to_rfb((0,1,0,0)), (0,0,1,0))
        self.assertRaises(ValueError, to_core, (0,0,0,0))

    def test_reject_stale_cancel_and_unit(self):
        for key, val, code in [("state_version", 2, Code.STALE_STATE),
                               ("units", {"target_rad":"m"}, Code.INVALID_ARGUMENTS),
                               ("frame_id", "map", Code.INVALID_ARGUMENTS)]:
            cmd = self.command()
            setattr(cmd, key, val)
            self.assertEqual(self.probe.submit(cmd).failure_code, code)
        cmd = self.command()
        cmd.arguments["snapshot_id"] = "stale"
        self.assertEqual(self.probe.submit(cmd).failure_code, Code.STALE_STATE)
        self.assertEqual(self.probe.submit(self.command(),cancelled=True).failure_code, Code.CANCELLED)
        self.assertEqual(self.native.calls, 0)

    def test_unsafe(self):
        for x in (.06, 5.):
            cmd = request(self.probe.episode, self.probe.snapshot, x)
            self.assertEqual(self.probe.submit(cmd).failure_code, Code.UNSAFE_REQUEST)
        self.probe.snapshot.payload["collision"] = True
        self.assertEqual(self.probe.submit(self.command()).failure_code, Code.UNSAFE_REQUEST)
        self.assertEqual(self.native.calls, 0)

    def test_unknown_blocks(self):
        self.native.stopped = False
        receipt = self.probe.submit(self.command())
        self.assertEqual(receipt.execution_status, Status.UNKNOWN)
        self.assertEqual(self.probe.submit(self.command()).failure_code, Code.NOT_RECONCILED)
        self.assertEqual(self.native.calls, 1)

    def test_partial(self):
        def partial(target, steps):
            self.native.steps = 4
            self.native.value = .005
            raise RuntimeError("transport")
        self.native.move = partial
        receipt = self.probe.submit(self.command())
        self.assertEqual(receipt.execution_status, Status.UNKNOWN)
        self.assertEqual(receipt.result["extent"], "partial")
        self.assertTrue(receipt.physical_effect_verified)

    def test_missing_readback(self):
        with patch.object(self.native, "observe", side_effect=TimeoutError):
            receipt = self.probe.submit(self.command())
        self.assertEqual(receipt.execution_status, Status.UNKNOWN)
        self.assertIsNone(receipt.physical_effect_verified)
        self.assertFalse(receipt.result["stop_confirmed"])

    def test_isolation(self):
        self.assertEqual(set(public_task("B01")), {"code","title","goal","family","arms","agv"})
        self.assertNotIn("hidden", self.probe.snapshot.payload)
        self.assertRaises(NotImplementedError, binding, "real_robot")
        self.assertNotIn("isaacsim", sys.modules)
        self.assertEqual(wire.PROTOCOL, "rfb-paired-v1")
        self.assertEqual(PIN["schema"], "contract-v1")
        with patch.object(sys, "path", [str(ROOT/"llm/upstream"), *sys.path]):
            self.assertRaises(RuntimeError, verify_imports, Path(PIN["core_path"]).parents[1])
