"""Evidence and actuator-only replay checks for the independent spring-lid pair."""
import json
import unittest
import numpy as np

from benchmark import ROOT
from benchmark.transfer.assist import COLUMNS, grade, model

BASE = ROOT / "benchmark_release/v1_1/transfer/assist"


class TestAssistedPickup(unittest.TestCase):
    def test_passive_lid(self):
        m = model()
        j = m.joint("hinge").id
        self.assertEqual(m.nu, 16)
        self.assertNotIn(j, m.actuator_trnid[:, 0])
        self.assertGreater(m.jnt_stiffness[j], 0)
        self.assertGreater(m.dof_damping[m.jnt_dofadr[j]], 0)

    def test_matched_physical_pair(self):
        summary = json.loads((BASE / "summary.json").read_bytes())
        with np.load(BASE / "hold.npz") as f, np.load(BASE / "release.npz") as g:
            np.testing.assert_array_equal(f["signals"][:1800], g["signals"][:1800])
            self.assertTrue(grade(f["signals"])["success"])
            self.assertFalse(grade(g["signals"])["success"])
            self.assertGreater(summary["release"]["cover_contact_ms"], 0)
            self.assertFalse(g["signals"][:, COLUMNS.index("right_touch")].any())
            self.assertIn("right_hit_cover", grade(g["signals"])["violations"])

    def test_required_contacts_and_stability(self):
        with np.load(BASE / "hold.npz") as f:
            s = f["signals"]
        i = int(np.flatnonzero((s[:, 3] == 1) & (s[:, 7] > 0.88))[0])
        for j, value, reason in [
            ("left_pads", 1, "lost_lid_support"),
            ("lid_deg", 60, "lost_lid_support"),
            ("right_grip", 0, "lost_payload"),
            ("collision", 1, "unexpected_contact"),
        ]:
            changed = s.copy()
            changed[i, COLUMNS.index(j)] = value
            self.assertIn(reason, grade(changed)["violations"])
        s[-1, COLUMNS.index("speed")] = 0.02
        self.assertIn("delivery_unstable", grade(s)["violations"])


if __name__ == "__main__":
    unittest.main()
