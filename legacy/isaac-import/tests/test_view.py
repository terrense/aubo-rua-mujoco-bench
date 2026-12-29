"""Read-only evidence view. No simulation or browser is required."""
from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from paired_isaac import view


class View(unittest.TestCase):
    def test_invalid_missing_timeout_and_pass_denominators(self):
        rows = [dict(status=k,executed=k not in ("unrun","infra_invalid"),passed=False)
                for k in view.STATUSES]
        rows.append(dict(status="valid",executed=True,passed=True))
        c = view.counts(rows)
        self.assertEqual((c["planned"],c["executed"],c["valid"],c["scored"],c["passed"]),(6,4,2,3,1))
        self.assertEqual((c["unrun"],c["infra_invalid"],c["insufficient_evidence"]),(1,1,1))
        with self.assertRaises(ValueError):
            view.counts([dict(status="unknown")])

    def test_one_tick_pulse_and_exact_drive_span(self):
        data = io.BytesIO()
        q = np.zeros((1500,31))
        q[1:,16] = 3.1
        q[1034,20] = .001383
        q[1420,21] = .0091
        drive = np.zeros(len(q),np.int8)
        drive[1085:1421] = 1
        np.savez(data,q=q,belt_drive=drive)
        data.seek(0)
        b = view.conveyor(data,len(q))
        self.assertEqual(b["drive"],[[1085,1421]])
        self.assertEqual(b["transitions"],[[1086,1],[1422,0]])
        self.assertEqual(b["peaks"],[3100.,0.,1.383,9.1])
        self.assertIn([1035,1.38],b["curves"][2])
        data.seek(0)
        with self.assertRaisesRegex(ValueError,"length"):
            view.conveyor(data,len(q)+1)

    def test_nonfinite_or_missing_signal_fails_closed(self):
        for values in ([], [0, np.nan], [np.inf], [[0,1]]):
            with self.assertRaises(ValueError):
                view.extrema(values)
        with patch.object(Path,"open",return_value=io.BytesIO(b"bad archive")):
            with self.assertRaisesRegex(ValueError,"checksum"):
                view.conveyor(Path("physics.npz"),5,"wrong")

    def test_escaped_data_is_roundtrippable_and_no_remote_scripts(self):
        value = {"value":"</script><script>alert(1)</script>"}
        page = view.render(value)
        payload = page.split('id="payload" type="application/json">')[1].split("</script>")[0]
        self.assertNotIn("<",payload)
        self.assertEqual(json.loads(payload),value)
        self.assertNotIn("<script src",page)
        self.assertEqual(page.count("</script>"),2)

    def test_refuses_overwrite_before_input_reads(self):
        with patch.object(Path,"exists",return_value=True), patch.object(view,"prepare") as prepare:
            with self.assertRaises(FileExistsError):
                view.main(["unused","--out","existing.html"])
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
