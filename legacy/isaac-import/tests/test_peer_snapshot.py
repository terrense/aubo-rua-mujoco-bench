"""Offline public summary and negative controls. No peer checkout required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import peer_snapshot as ps


def example():
    csv_text = "episode_id,task\n" + "".join(f"row{i},D01\n" for i in range(440))
    entries = []
    for mode in ("open", "rule"):
        for clock in ("0", "1"):
            for variant in ("normal", "miss", "jam"):
                item = dict(mode=mode, clock=clock, variant=variant, episode_id=f"pilot{len(entries)}")
                public = [dict(obs=dict(sample_tick=0), tick=1, end_tick=9)]
                entries.append(dict(case=item, public=public, events=[]))
    return csv_text, entries


def html(entries):
    return ('<script>throw Error("never run HTML")</script>'
            '<script type="application/json" id="data">'
            + json.dumps({"entries": entries}) + '</script>')


class SnapshotTests(unittest.TestCase):
    def test_untrusted_python_is_never_imported(self):
        self.assertEqual(ps.literal("raise SystemExit(1)\nK=(1,2)", "K"), (1, 2))
        with self.assertRaises(ValueError):
            ps.literal("K=eval('1')", "K")

    def test_wrong_head(self):
        with patch.object(ps.GitSource, "git", return_value=b"abc"):
            with self.assertRaisesRegex(ValueError, "HEAD"):
                ps.GitSource("unused")

    def test_pilot_is_separate(self):
        text, entries = example()
        a, b = ps.parse_public(text, html(entries))
        self.assertEqual((len(a), len(b["entries"])), (440, 12))
        entries[0]["case"]["episode_id"] = "row20"
        with self.assertRaisesRegex(ValueError, "overlap"):
            ps.parse_public(text, html(entries))

    def test_bad_time_empty_and_duplicate_coverage(self):
        text, entries = example()
        with self.assertRaises(ValueError):
            ps.parse_public(text.replace("row30,", "row31,"), html(entries))
        with self.assertRaises(ValueError):
            ps.parse_public(text, html(entries[:-1]))
        entries[0]["public"][0]["tick"] = 10
        with self.assertRaisesRegex(ValueError, "timeline"):
            ps.parse_public(text, html(entries))

    def test_even_matching_labels_cannot_qualify(self):
        m = dict(layout="0", seed="1000", task="D01", variant="base")
        r = dict(m, layout=0, seed=1000, episode_id="e", contract_sha256=None)
        result = ps.overlap([r], [m], ("contract_sha256", "task"))
        self.assertEqual(result["shared_labels_only"][1]["distinct_shared"], 1)
        self.assertEqual(result["eligible_pairs"], 0)
        self.assertIsNone(result["first_physical_divergence_tick"])
        with self.assertRaises(ValueError):
            ps.overlap([r, r], [m], ())
        with self.assertRaises(ValueError):
            ps.overlap([dict(r, contract_sha256="forged")], [m], ())

    def test_damaged_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "SHA256SUMS").write_text("0" * 64 + "  ../../other\n")
            with self.assertRaisesRegex(ValueError, "members"):
                ps.from_join(p)


if __name__ == "__main__":
    unittest.main()
