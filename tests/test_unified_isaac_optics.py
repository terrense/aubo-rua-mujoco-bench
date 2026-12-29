"""CPU-only optical contract tests. No Kit imports or graphics context."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from benchmark.adapters.isaac import overhead
from benchmark.adapters.isaac.compile import build
from benchmark.adapters.mujoco.overhead import _calibration as mujoco_calibration
from benchmark.stage3 import bench


class IsaacOpticsTests(unittest.TestCase):
    def test_equivalent_public_cameras(self):
        for layout in range(5):
            key = ("A01", layout, 1000 + 10 * layout)
            scene, _ = build(key)
            model = bench.model(*key)
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            K, T, public = overhead._calibration(scene["bodies"])
            reference_K, reference_T, other = mujoco_calibration(model, data)
            np.testing.assert_allclose(K, reference_K, rtol=0., atol=1e-9)
            np.testing.assert_allclose(T, reference_T, rtol=0., atol=1e-9)
            for fields in (public, other):
                fields.pop("renderer")
                fields.pop("source")
            self.assertEqual(public, other)

    def test_clock_drift_blocks_export(self):
        scene, _ = build(("A01", 0, 1000))
        station = SimpleNamespace(code="A01", bodies=scene["bodies"], offset=np.zeros(3))
        world = SimpleNamespace(current_time=0., current_time_step_index=140)
        sim = SimpleNamespace(cells=[station], world=world, ticks=140)
        native = SimpleNamespace(_sim=sim, station=station, observe=lambda: {})

        def bad_render(world, offset, K):
            world.current_time_step_index += 1

        with tempfile.TemporaryDirectory() as tmp, patch.object(overhead, "_rgb", bad_render):
            with self.assertRaisesRegex(RuntimeError, "physics advanced"):
                overhead.capture(native, tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])
