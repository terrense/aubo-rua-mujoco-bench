"""CUDA driver measurements with a fake ABI. Safe on CPU-only CI."""
import ctypes as C
import hashlib
import json
import unittest
from unittest.mock import patch

from paired_isaac import driver_probe as probe


class FakeCUDA:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __getattr__(self, key):
        if key not in probe.ABI:
            raise AttributeError(key)

        def call(*args):
            self.calls.append(key)
            if key == self.fail_on:
                raise RuntimeError(key)
            # Validate argument count, pointer types and C conversions.
            for kind, value in zip(probe.ABI[key], args, strict=True):
                kind.from_param(value)
            if key == "cuDriverGetVersion":
                args[0]._obj.value = 13010
            if key == "cuDeviceGetName":
                args[0].value = b"Test GPU"
            if key == "cuDeviceGetUuid_v2":
                args[0]._obj[:] = b"0123456789ABCDEF"
            if key == "cuEventElapsedTime":
                args[0]._obj.value = .125
            if key == "cuModuleLoadData":
                self.ptx = args[1].value
            return 0

        return call


class DriverProbe(unittest.TestCase):
    def test_units_identity_warmup_and_batch(self):
        api = FakeCUDA()
        with patch.object(probe.time, "perf_counter_ns", side_effect=range(0, 15000, 1000)):
            report = probe.measure(api, samples=2, batch=4, warmup=1)
        self.assertEqual(report["driver_api_version"], 13010)
        self.assertEqual(report["gpu_name"], "Test GPU")
        self.assertEqual(report["gpu_uuid_sha256"], hashlib.sha256(b"0123456789ABCDEF").hexdigest())
        self.assertNotIn("0123456789ABCDEF", json.dumps(report))
        self.assertEqual(report["ptx_sha256"], hashlib.sha256(api.ptx).hexdigest())
        self.assertEqual(api.calls.count("cuLaunchKernel"), 3 * (1 + 4 + 4))
        self.assertEqual(api.calls.count("cuEventRecord"), 6)
        for label, us in dict(empty_sync=1, launch_sync=1, batch_submit=.25,
                              batch_sync=.5, batch_event=31.25).items():
            self.assertEqual(report["timings"][label], dict(n=2, p50=us, p95=us))

    def test_cleanup_drains_stream_before_freeing_handles(self):
        api = FakeCUDA("cuLaunchKernel")
        with self.assertRaisesRegex(RuntimeError, "cuLaunchKernel"):
            probe.measure(api, samples=1)
        self.assertEqual(api.calls[-6:], ["cuStreamSynchronize", "cuEventDestroy_v2",
                                        "cuEventDestroy_v2", "cuStreamDestroy_v2",
                                        "cuModuleUnload", "cuCtxDestroy_v2"])
        api = FakeCUDA("cuModuleLoadData")
        with self.assertRaisesRegex(RuntimeError, "cuModuleLoadData"):
            probe.measure(api)
        self.assertEqual(api.calls[-1], "cuCtxDestroy_v2")
        self.assertNotIn("cuModuleUnload", api.calls)

    def test_fail_closed_and_quantiles(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA error 42"):
            probe.checked(42, self.test_fail_closed_and_quantiles, ())
        self.assertEqual(probe.summary([3, 1, 2]), dict(n=3, p50=2, p95=2.9))
        for values in ([], [float("nan")], [float("inf")], [-1]):
            with self.assertRaises(ValueError):
                probe.summary(values)
        for args in (dict(samples=0), dict(batch=-1), dict(warmup=0), dict(device=-1)):
            api = FakeCUDA()
            with self.assertRaises(ValueError):
                probe.measure(api, **args)
            self.assertFalse(api.calls)


if __name__ == "__main__":
    unittest.main()
