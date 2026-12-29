"""Synthetic boundaries from the B01 interval contract, independent of both simulators."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.b01_peer_review import expand, first_difference, judge, pilots, signals


CART = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
GIVE = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
BOTH = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
TAKE = [0, 1, 0, 1, 0, 1, 0, 0, 0, 0]
GOAL = [0, 0, 0, 0, 3, 0, 1, 1, 0, 0]
GOOD = [[1, *CART], [50, *GIVE], [40, *BOTH], [50, *TAKE], [250, *GOAL]]


def evaluate(blocks):
    return judge(expand(blocks, sum(b[0] for b in blocks)))


class HandoffIntervals(unittest.TestCase):
    def test_exclusive_events_and_short_runs(self):
        result = evaluate(GOOD)
        self.assertTrue(result["passed"])
        self.assertEqual(result["events"], dict(giver=51, cohold=91, receiver=141, placed=391))
        for k in range(1, 5):
            row = GOOD[k].copy()
            row[0] -= 1
            self.assertFalse(evaluate(GOOD[:k] + [row] + GOOD[k+1:])["passed"])

    def test_order_fragmentation_and_terminal_tail(self):
        gap = [1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0]
        split = evaluate(GOOD[:2] + [[20, *BOTH], gap, [20, *BOTH]] + GOOD[3:])
        self.assertEqual(split["longest_ticks"]["cohold"], 20)
        self.assertIn("cohold", split["failed"])
        self.assertIn("placed", evaluate(GOOD + [[1, *TAKE]])["failed"])
        wrong = [GOOD[0], GOOD[2], GOOD[1], *GOOD[3:]]
        self.assertIn("no_early_receiver", evaluate(wrong)["failed"])

    def test_forbidden_even_after_valid_dwell(self):
        for column, value, reason in ((4, 2, "no_table_A"), (4, 4, "expected_support"),
                                      (4, 1, "no_return"), (4, 3, "no_early_delivery"),
                                      (8, 1, "no_collision"), (9, 1, "no_drop")):
            row = GIVE.copy()
            row[column] = value
            result = evaluate(GOOD[:2] + [[1, *row]] + GOOD[2:])
            self.assertIn(reason, result["failed"])
        # A grip implies touch even when the explicit touch bit is zero.
        grip = [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
        self.assertIn("no_giver_recontact", evaluate(GOOD[:-1] + [grip, GOOD[-1]])["failed"])
        self.assertIn("cart_start", evaluate(GOOD[1:])["failed"])

    def test_control_tolerance_does_not_extend_dwell(self):
        high = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
        for ticks in (2, 3):
            before = evaluate(GOOD[:2] + [[ticks, *high]] + GOOD[2:])
            self.assertEqual(before["passed"], ticks == 2)
            after = evaluate(GOOD[:3] + [[ticks, *high]] + GOOD[3:])
            self.assertEqual(after["passed"], ticks == 2)
        for key in ("no_free_flight", "no_lost_grip", "held_to_overlap"):
            self.assertIn(key, before["failed"])
        self.assertIn("unbroken_transfer", after["failed"])
        for ticks in (20, 21):
            end = evaluate(GOOD[:-1] + [[ticks] + [0]*10, GOOD[-1]])
            self.assertEqual("controlled_release" in end["failed"], ticks > 20)

    def test_rle_rejects_missing_ambiguous_or_extra_ticks(self):
        for block in ([], [True, *CART], [0, *CART], [-1, *CART], [2, *CART],
                      [1, *CART[:-1]], [1, 0.0, *CART[1:]], [1, 2, *CART[1:]],
                      [1, *CART[:4], True, *CART[5:]], [1, *CART[:4], 5, *CART[5:]]):
            with self.subTest(block=block), self.assertRaises(ValueError):
                expand([block], 1)
        with self.assertRaises(ValueError):
            expand(GOOD, 392)

    def test_origin_no_resampling_or_producer_verdict(self):
        record = dict(t0=.002, duration_s=.780, evidence=dict(elapsed_s=.782, samples=GOOD, passed=False))
        m = signals(record, False)
        self.assertTrue(judge(m)["passed"])
        record.update(duration_s=.782, steps=391, terminal_tick=391, controller_t0=0)
        i = signals(record, True)
        self.assertIsNone(first_difference(m, i))
        self.assertEqual(first_difference(m, i[:-1]), dict(tick=390, ended="isaac"))
        i[4] = tuple(CART)
        self.assertEqual(first_difference(m, i)["tick"], 4)
        self.assertEqual(first_difference(m, i)["changes"]["support"], [0, 1])
        with self.assertRaises(ValueError):
            signals(record, False)
        with self.assertRaises(ValueError):
            signals(dict(record, terminal_tick=390), True)

    def test_seal_and_duplicate_pilots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "batches/one/B01-abc"
            folder.mkdir(parents=True)
            (root / "seals").mkdir()
            path = folder / "spec.json"
            key = "B01/L0-1000"
            path.write_bytes(json.dumps(dict(source_case_id=key, purpose="pilot", policy="expert")).encode())
            hashes = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()}
            (root / "seals/one.json").write_bytes(json.dumps(dict(ids=[folder.name], hashes=hashes)).encode())
            self.assertIn(key, pilots([root]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                pilots([root, root])
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "seal"):
                pilots([root])
