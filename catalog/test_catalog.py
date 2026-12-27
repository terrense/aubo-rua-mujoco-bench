"""Standard-library checks. Mutations are in-memory only."""
import contextlib
import io
import json
import unittest

from catalog import audit, cases, objects, resolve, tasks
from catalog import index
from catalog.__main__ import main


class Queries(unittest.TestCase):
    def test_coverage(self):
        r = audit()
        self.assertEqual([r[k] for k in ("families", "tasks", "task_layouts", "cases", "objects")],
                         [8, 48, 240, 2400, 100])
        self.assertEqual(r["single_arm_tasks"], 27)
        self.assertEqual(r["dual_arm_tasks"], 21)
        self.assertEqual(r["agv_tasks"], 9)
        self.assertEqual(r["isaac_trials_in_catalog"], 0)
        self.assertEqual(r["isaac_status"], "unvalidated")

    def test_complete_grid(self):
        self.assertEqual(len(cases(seed=1049)), 48)
        self.assertEqual(len(cases(layout=2)), 480)
        self.assertEqual(len(cases("H06")), 50)
        self.assertEqual(len(cases("A02", 4)), 10)
        self.assertEqual(len(tasks()), 48)
        self.assertEqual(len(objects()), 100)
        self.assertEqual(len(tasks("B01")[0]["layouts"]), 5)

    def test_upstream_microphone(self):
        x = resolve("B01", 0, 1000)
        self.assertEqual(x["case_id"], "B01/L0-1000")
        self.assertEqual(x["assets"], ["018_microphone"])
        self.assertEqual(x["initial"]["xy_mm"], [-472.43, -36.1])
        self.assertEqual(x["initial"]["yaw_deg"], 8.868)
        self.assertEqual(x["t0"], 0.002)
        self.assertEqual(len(x["start_qpos"]), 23)
        self.assertEqual(x["layout_spec"]["receiving_table_x_m"], .385)
        self.assertNotIn("passed", x)
        self.assertNotIn("evidence", x)
        self.assertNotIn("final_qpos", x)

    def test_no_shared_mutable_state(self):
        x = resolve("B01", 0, 1000)
        x["start_qpos"].clear()
        x["layout_spec"].clear()
        self.assertTrue(resolve("B01", 0, 1000)["start_qpos"])
        self.assertTrue(tasks("B01")[0]["layouts"]["0"])

    def test_asset_join(self):
        item = objects("001_bottle")[0]
        rows = cases(asset=item["id"])
        for p in ("", "second_"):
            key = tuple(item[p+k] for k in ("task", "layout", "seed"))
            self.assertIn(key, {index._key(r) for r in rows})
            self.assertEqual(resolve(*key)["assets"], [item["id"]])

    def test_invalid_keys_and_filters(self):
        for key in (("B01", 0, 1010), ("B01", 5, 1050), ("B01", 0, 47),
                    ("B01", False, 1000), ("B01", 0, 1000.0), ("X01", 1, 1010)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve(*key)
        with self.assertRaises(ValueError):
            cases(asset="missing")
        with self.assertRaises(ValueError):
            cases(layout=0, seed=1011)

    def test_queries_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["resolve", "b01", "L0", "1000"])
        self.assertEqual(json.loads(out.getvalue()), resolve("B01", 0, 1000))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            main(["resolve", "B01", "L1", "1000"])
        self.assertEqual(err.exception.code, 2)


class Mutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blobs = index._read(index.DATA)

    def reject(self, name, blob, message):
        self.assertNotEqual(self.blobs[name], blob)
        with self.assertRaisesRegex(ValueError, message):
            index._validate({**self.blobs, name: blob})

    def test_missing_case(self):
        self.reject("cases.csv", self.blobs["cases.csv"].rsplit(b"\n", 2)[0], "case grid")

    def test_repeated_case(self):
        lines = self.blobs["cases.csv"].splitlines()
        lines[2] = lines[1]
        self.reject("cases.csv", b"\n".join(lines), "duplicate case")

    def test_mismatched_seed(self):
        self.reject("cases.csv", self.blobs["cases.csv"].replace(b"0,1000,", b"0,1049,", 1),
                    "case grid")

    def test_forged_witness(self):
        blob = self.blobs["objects.csv"].replace(b"A01,0,1000", b"A01,0,1001", 1)
        self.reject("objects.csv", blob, "witness mismatch")

    def test_wrong_object_count(self):
        self.reject("objects.csv", self.blobs["objects.csv"].replace(b"A01=1 ", b"A01=2 ", 1),
                    "assignments mismatch")

    def test_reused_layout(self):
        t = index._json(self.blobs["tasks.json"])
        t["B01"]["layouts"]["1"] = t["B01"]["layouts"]["0"]
        self.reject("tasks.json", index._canonical(t), "invalid layouts")

    def test_reused_physical_starts(self):
        rows = self.blobs["starts.jsonl"].splitlines()
        for field in ("initial", "start_qpos"):
            y = index._json(rows[1])
            y[field] = index._json(rows[0])[field]
            data = [rows[0], index._canonical(y), *rows[2:]]
            self.reject("starts.jsonl", b"\n".join(data), "duplicate " + field)

    def test_missing_physical_start(self):
        self.reject("starts.jsonl", self.blobs["starts.jsonl"].rsplit(b"\n", 2)[0],
                    "missing or reordered")

    def test_foreign_fields(self):
        rows = self.blobs["starts.jsonl"].splitlines()
        rows[0] = index._canonical(dict(index._json(rows[0]), passed=True))
        self.reject("starts.jsonl", b"\n".join(rows), "unexpected reset fields")

    def test_numeric_tamper_even_with_unique_starts(self):
        rows = self.blobs["starts.jsonl"].splitlines()
        x = index._json(rows[0])
        x["start_qpos"][0] += 1e-5
        rows[0] = index._canonical(x)
        self.reject("starts.jsonl", b"\n".join(rows) + b"\n", "byte digest mismatch")

    def test_invalid_samples(self):
        rows = self.blobs["starts.jsonl"].splitlines()
        x = index._json(rows[0])
        x["start_qpos"][0] = None
        rows[0] = index._canonical(x)
        self.reject("starts.jsonl", b"\n".join(rows), "invalid reset")

    def test_duplicate_json_fields(self):
        rows = self.blobs["starts.jsonl"].splitlines()
        rows[0] = b'{"seed":1000,' + rows[0][1:]
        self.reject("starts.jsonl", b"\n".join(rows), "duplicate JSON key")


if __name__ == "__main__":
    unittest.main()
