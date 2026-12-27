"""Real counterexamples for the gantry cells using one frozen microphone work order."""
import unittest

from benchmark.factory.core import cases, make

# Each script issues legal commands. A missing milestone or a physical violation
# must prevent success even if the payload ends up at the expected coordinates.
# Columns: task, script, milestones reached, missing milestone, violation.
NEGATIVES = (
    # A01: let a single arm finish the transfer.
    ("A01", "latch_left lift to_east lower off_left", "lift east", "dual", None),
    # A01: begin coupled at both ends, skipping exclusive west-side support.
    (
        "A01",
        "latch_left latch_right lift to_mid off_left to_east lower off_right",
        "east",
        "lift",
        None,
    ),
    # A02: bypass the turntable and leave the payload transverse.
    ("A02", "latch_left lift to_east lower off_left", "east", "indexed", "wrong_yaw"),
    # A03: raise the beam by one end only.
    ("A03", "latch_left lift", "", "paired", "single_end_load"),
    # A04: re-energise the magnet after completing the stack.
    ("A04", "latch_left lift to_east lower off_left latch_left", "lift stacked", None, "terminal_pose"),
    # A05: isolate the lid but leave the lower box behind.
    ("A05", "grip_lid lift to_buffer lower off_right", "isolated", "lift", None),
    # A06: attempt to lift under the roof.
    ("A06", "latch_left lift", "", "extracted", "roof_contact"),
    # A07: read both faces and deliberately ignore the routing signal.
    (
        "A07",
        "latch_left lift to_mid inspect_a inspect_b straight wrong_lane lower off_left",
        "front rear",
        "routed",
        None,
    ),
    # A08: deliver the full box but leave the empty box in the buffer.
    (
        "A08",
        "grip_lid lift to_buffer lower off_right latch_left lift to_east lower off_left",
        "buffer east",
        "swapped",
        None,
    ),
    # A09: reach the datum without withdrawing the tool.
    ("A09", "approach push", "pushed datum", "clear", None),
    # A09: revoke the safe terminal state by lowering the tool again.
    ("A09", "approach push retract approach", "pushed datum clear", None, None),
    # A10: gently lower the package on the load cell instead of a drop test.
    ("A10", "latch_left lift to_mid lower off_left", "impact settled", "fall", "invalid_impact_speed"),
)


class TransferCounterexampleTest(unittest.TestCase):
    def test_failed_process(self):
        samples = {c.task: c for c in cases("A") if c.asset == "018_microphone"}
        self.assertEqual({row[0] for row in NEGATIVES}, set(samples))
        for task, script, reached, missing, violation in NEGATIVES:
            with self.subTest(task=task, script=script):
                env = make(samples[task])
                start = env.d.time
                for skill in script.split():
                    if skill == "wrong_lane":
                        lamp = env.observe()["reader"]
                        self.assertIn(lamp, ("north", "south"))
                        skill = "to_north" if lamp == "south" else "to_south"
                    self.assertIn(skill, env.skills)
                    receipt = env.step(skill, env.tick)
                    self.assertEqual(receipt["status"], "completed", (skill, receipt))
                self.assertGreater(env.d.time, start)
                result = env.grade()
                self.assertFalse(result["passed"], result)
                self.assertTrue(set(reached.split()).issubset(result["events"]), result)
                if missing:
                    self.assertNotIn(missing, result["events"], result)
                if violation:
                    self.assertIn(violation, result["violations"], result)
                if not missing:
                    self.assertTrue(result["violations"], result)


if __name__ == "__main__":
    unittest.main()
