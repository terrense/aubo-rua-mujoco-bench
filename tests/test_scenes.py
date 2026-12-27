"""Run with python -m unittest discover -s tests -p test_scenes.py."""
import unittest

import numpy as np
from benchmark.scenes import SCENES, build_scene, build_model, fixture_check
from bridge import cell


class TestStations(unittest.TestCase):
    def test_original_initial_conditions_and_interfaces(self):
        for layout, route in (("bench", "direct"), ("bench", "relay"), ("conveyor", "conveyor")):
            with self.subTest(layout=layout, route=route):
                env = build_scene(layout, route, "018", 0)
                old = cell(route, "018", 0, "clean")
                self.assertTrue(np.array_equal(env.sim.d.qpos, old.sim.d.qpos))
                self.assertTrue(np.array_equal(env.sim.d.qvel, old.sim.d.qvel))
                self.assertEqual((env.task, env.caps, env.public()), (old.task, old.caps, old.public()))

    def test_models_do_not_share_state(self):
        a = build_scene("slow_line", "conveyor", "018", 0)
        b = build_scene("slow_line", "conveyor", "018", 0)
        self.assertFalse(np.shares_memory(a.sim.d.qpos, b.sim.d.qpos))
        self.assertFalse(np.shares_memory(a.sim.m.geom_rgba, b.sim.m.geom_rgba))
        self.assertIn("gauge_lintel", [a.sim.m.geom(i).name for i in range(a.sim.m.ngeom)])
        vanilla = build_model("conveyor", "018")
        self.assertNotIn("gauge_lintel", [vanilla.geom(i).name for i in range(vanilla.ngeom)])
        self.assertAlmostEqual(
            float(b.sim.m.geom("gauge_lintel").pos[2] - b.sim.m.geom("gauge_lintel").size[2]), 0.775
        )

    def test_nontrivial_physical_constraints(self):
        for scene in ("portal", "nest", "slow_line"):
            with self.subTest(scene=scene):
                env = build_scene(scene, SCENES[scene][0], "018", 0)
                self.assertFalse(fixture_check(env)["ok"])
                self.assertFalse(env.sim.errors)
        nest = build_model("nest", "001").geom("table_A")
        self.assertAlmostEqual(float(nest.pos[2] + nest.size[2]), 0.720)
        shield = build_model("portal", "001").geom("portal_shield")
        self.assertAlmostEqual(float(shield.pos[2] + shield.size[2]), 0.844)
        self.assertGreater(int(shield.contype[0]), 0)

    def test_reject_mismatched_task(self):
        with self.assertRaises(ValueError):
            build_scene("nest", "direct", "018", 0)
        with self.assertRaises(ValueError):
            build_model("bench", "nonsense")


if __name__ == "__main__":
    unittest.main()
