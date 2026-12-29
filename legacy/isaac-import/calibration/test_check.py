"""Synthetic packets only. No data is added to either template."""
import csv
import tempfile
import unittest
from pathlib import Path

import check


class PacketTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name) / "packet"
        check.generate(self.d, "R")
        self.b = [row for _, row in check.read(self.d, check.FILES[0], check.HEAD)]
        self.v = [row for _, row in check.read(self.d, check.FILES[1], check.VALUE)]
        self.assertTrue(check.validate(self.d, "R"))
        for i, batch in enumerate(self.b):
            log = self.d / f"signal{i}.dat"
            log.write_bytes(f"synthetic packet {i}".encode("ascii"))
            batch[3:] = [f"session{i}", "纯仿真", "sample", "test", "mock", "200", "1",
                         "native", "automated test", log.name, check.digest(log)]
        for row in self.v:
            row[3:6] = ["1", "0.1", "synthetic test"]

    def errors(self, groups="R", real=False):
        for name, header, rows in zip(check.FILES, (check.HEAD, check.VALUE), (self.b, self.v)):
            with (self.d / name).open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
        return " ".join(check.validate(self.d, groups, real))

    def test_template(self):
        src = Path(__file__).parent / "template"
        for name, header in zip(check.FILES, (check.HEAD, check.VALUE)):
            expected = self.d.parent / "reference"
            if not expected.exists():
                check.generate(expected, check.FIELDS)
            self.assertEqual(list(check.read(expected, name, header)), list(check.read(src, name, header)))

    def test_good(self):
        self.assertEqual(self.errors(), "")

    def test_synthetic_cannot_be_real(self):
        self.assertIn("没有实测证据", self.errors(real=True))

    def test_wrong_units(self):
        self.v[0][2] = "rad"
        self.assertIn("单位不符", self.errors())

    def test_missing(self):
        self.v.pop()
        self.assertIn("缺有效量", self.errors())
        self.assertIn("缺验证批次", self.errors("RB"))

    def test_nan_and_uncertainty(self):
        self.v[0][3] = "nan"
        self.v[1][4] = "-1"
        msg = self.errors()
        self.assertIn("非有限数值", msg)
        self.assertIn("不确定度为负", msg)

    def test_duplicate(self):
        self.v.append(list(self.v[0]))
        self.assertIn("重复量", self.errors())

    def test_digest(self):
        self.b[1][-1] = "1"*64
        self.assertIn("SHA256 不符", self.errors())

    def test_leaked_session(self):
        self.b[0][3] = self.b[1][3]
        self.assertIn("场次跨", self.errors())

    def test_leaked_file(self):
        self.b[0][-2:] = self.b[1][-2:]
        self.assertIn("原始包跨", self.errors())

    def test_escape(self):
        self.b[0][-2] = "../offsite.bin"
        self.assertIn("目录内", self.errors())

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            check.generate(self.d, "R")


if __name__ == "__main__":
    unittest.main(verbosity=2)

