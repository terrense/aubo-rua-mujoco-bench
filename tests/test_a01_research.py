"""Standard-library checks of public aggregates and the metadata-only proposal."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import a01_analysis as analysis
from tools import a01_preregister as prereg


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blobs = {name: (analysis.ROOT/name).read_bytes() for name in analysis.PINS}
        cls.cells = analysis.read_records(cls.blobs)
        cls.report = analysis.summarize(cls.cells)

    def check_bad(self, name, edit, message):
        rows = list(csv.reader(io.StringIO(self.blobs[name].decode())))
        edit(rows)
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(rows)
        with self.assertRaisesRegex(ValueError, message):
            analysis.read_records({**self.blobs, name: stream.getvalue().encode()})

    def test_public_report_and_repeated_start_denominator(self):
        self.assertEqual(analysis.OUTPUT.read_bytes(), analysis.published())
        self.assertEqual((self.report["records"], self.report["distinct_starts"]), (180, 30))
        self.assertIs(self.report["blind"], False)
        for r, totals in zip(analysis.RUNS, ((25, 24, 23, 4), (30, 28, 28, 0), (30, 30, 30, 0)), strict=True):
            x = self.report["rounds"][r]
            self.assertEqual((x["left_pass"], x["right_pass"], x["both"], x["neither"]), totals)
            for field in ("n", "left_pass", "right_pass", "both", "neither", "discordant"):
                self.assertEqual(sum(group[field] for group in x["by_layout"].values()), x[field])
        self.assertEqual(self.report["rounds"]["oracle"]["omit_layout_delta_pp"],
                         {"1": -5., "2": 5., "3": -10.})
        self.assertEqual(self.report["rounds"]["lift"]["paired_measurement"]["median_isaac_minus_mujoco"], -5.)

    def test_transitions_count_losses_and_survive_row_reordering(self):
        self.assertEqual(self.report, analysis.summarize(dict(reversed(list(self.cells.items())))))
        gains = self.report["changes"]["oracle-retest_to_lift"]["joint"]
        self.assertEqual((gains["left_only"], gains["right_only"]), ([], [1027, 1029]))
        self.assertEqual(gains["omit_layout_delta_pp"], {"1": 10., "2": 0., "3": 10.})
        sample = analysis.paired([True, False, True, False], [False, True, False, False], range(4))
        self.assertEqual((sample["left_only"], sample["right_only"], sample["delta_pp"]), ([0, 2], [1], -25.))
        self.assertEqual(self.report["changes"]["oracle_to_lift"]["joint"]["delta_pp"], 23.3333)

    def test_published_tables_match_the_paired_cells(self):
        docs = analysis.ROOT.parent
        overview = (docs/"dual-engine.md").read_text(encoding="utf8").splitlines()
        study = (docs/"a01-paired-analysis.md").read_text(encoding="utf8").splitlines()
        names = ("首次诊断", "同组夹持修复", "同组起升修复")
        for r, name in zip(analysis.RUNS, names, strict=True):
            t = self.report["rounds"][r]
            row = [name, f'{t["left_pass"]}/30', f'{t["right_pass"]}/30', t["both"],
                   len(t["left_only"]), len(t["right_only"]), t["neither"]]
            self.assertIn("| " + " | ".join(map(str, row)) + " |", overview)
        for layout, ids in analysis.LAYOUTS.items():
            row = [str(layout), f"{ids[0]}–{ids[-1]}"]
            for r in analysis.RUNS:
                t = self.report["rounds"][r]["by_layout"][str(layout)]
                row.append(f'{t["left_pass"]} / {t["right_pass"]} / {t["both"]}')
            self.assertIn("| " + " | ".join(row) + " |", study)

    def test_schema_duplicates_and_missing_cells_fail_before_pin_check(self):
        name = analysis.EARLY
        self.check_bad(name, lambda r: r[0].reverse(), "column mismatch")
        self.check_bad(name, lambda r: r[1].pop(), "ragged")
        self.check_bad(name, lambda r: r.append(r[2]), "duplicate")
        self.check_bad(name, lambda r: r.pop(), "missing or unexpected")
        self.check_bad(name, lambda r: r[1].__setitem__(-1, r[2][-1]), "seal")

    def test_semantic_corruption_and_plausible_edits_are_rejected(self):
        for name, field, value, message in (
                (analysis.EARLY, "core", "0"*40, "revision"),
                (analysis.EARLY, "control_ticks", "2925", "scope"),
                (analysis.EARLY, "engine", "other", "bad key"),
                (analysis.EARLY, "passed", "false", "outcome"),
                (analysis.EARLY, "first_failure", "lift", "outcome"),
                (analysis.EARLY, "final_error_mm", "NaN", "measured value"),
                (analysis.EARLY, "final_error_mm", "0.1096", "SHA256"),
                (analysis.LATE, "case", "A01/L1-1011", "case mismatch"),
                (analysis.LATE, "reported_stop", "False", "stop"),
                (analysis.LATE, "max_end_velocity_component", ".01001", "stop"),
                (analysis.LATE, "lift_off", "1348", "lift window"),
                (analysis.LATE, "recontact", "954", "lift event"),
                (analysis.LATE, "ctrl_sha256", "b"*64, "unpaired"),
                (analysis.LATE, "spec_hash", "c"*64, "unpaired")):
            with self.subTest(field=field, value=value):
                self.check_bad(name, lambda r: r[1].__setitem__(r[0].index(field), value), message)


class ProposalTests(unittest.TestCase):
    def test_public_identifiers_never_become_a_blind_split(self):
        original = Path.read_bytes
        seen = set()

        def public_only(path):
            name = path.relative_to(prereg.ROOT).as_posix()
            self.assertIn(name, prereg.FILES)
            seen.add(name)
            return original(path)

        with (patch.object(prereg.index, "_index", side_effect=AssertionError("private data")),
              patch.object(Path, "read_bytes", public_only)):
            plan = prereg.proposal()
        self.assertEqual(seen, set(prereg.FILES))
        self.assertEqual(plan["cases"], [["A01", 4, i] for i in range(1041, 1050)])
        self.assertEqual((plan["planned_pairs"], plan["planned_episodes"]), (9, 18))
        self.assertEqual(plan["permissions"], "RGB-only")
        self.assertFalse(plan["execution_authorized"] or plan["official_score"])
        self.assertEqual(plan["split"], "regression")
        self.assertIs(plan["holdout_eligible"], False)
        self.assertIs(plan["blind"], False)
        history = plan["public_history"]
        self.assertEqual(history["stage3_attempt_names"], 9)
        self.assertEqual(history["stage3_record_names"], 9)
        self.assertEqual(history["sorted_path_sha256"], prereg.NAMES_SHA256)
        self.assertEqual(plan["model"], prereg.pair.MODEL)
        self.assertEqual((plan["budget"], plan["reset_steps"]), (2926, 140))

    def test_read_only_history_checks_tree_names_and_rejects_archive_drift(self):
        names = prereg.archive_names("HEAD")
        config = json.loads((prereg.ROOT/prereg.CONFIG).read_bytes())
        cases = prereg.cohort(prereg.index.KEYS, config, prereg.pair.CASE)
        with patch.object(prereg, "git", return_value="\n".join(names).encode()) as git:
            report = prereg.audit_history()
        self.assertEqual([c.args for c in git.call_args_list], [
            ("ls-tree", "-r", "--name-only", revision, "--", *prereg.TREES)
            for revision in (prereg.index.UPSTREAM_COMMIT, "HEAD")])
        self.assertEqual(report["public_case_ids"], [f"A01/L4-{s}" for s in range(1041, 1050)])
        record = "benchmark_release/stage3/records/A01/L4-1041.json.gz"
        attempt = next(x for x in names if "attempts/A01/L4-1041-" in x)
        changed = [name if name != attempt else attempt.split("1041-")[0] + "1041-000000000000.json.gz"
                   for name in names]
        for bad in ([n for n in names if n != record], names + [attempt], changed):
            with self.assertRaises(ValueError):
                prereg.exposure(cases, bad)

    def test_exposure_or_inventory_drift_requires_review(self):
        config = json.loads((prereg.ROOT/prereg.CONFIG).read_bytes())
        keys = tuple(prereg.index.KEYS)
        previous = prereg.pair.CASE
        for bad in (keys + (previous,), tuple(k for k in keys if k != previous), keys + (("A01", 4, 1050),)):
            with self.assertRaises(ValueError):
                prereg.cohort(bad, config, previous)
        with self.assertRaises(ValueError):
            prereg.cohort(keys, {**config, "dev": [1000, 1041]}, previous)

    def test_proposal_is_exclusive_and_tamper_evident(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            folder = Path(tmp)/"proposal"
            plan = {"status": "proposal-only", "planned_pairs": 9}
            digest = prereg.record(folder, plan, verify=False)
            self.assertEqual(digest, prereg.record(folder, plan, verify=True))
            with self.assertRaises(FileExistsError):
                prereg.record(folder, plan, verify=False)
            with self.assertRaises(ValueError):
                prereg.record(folder, {**plan, "planned_pairs": 8}, verify=True)
            (folder/"proposal.sha256").write_text("0"*64)
            with self.assertRaises(ValueError):
                prereg.record(folder, plan, verify=True)


if __name__ == "__main__":
    unittest.main()
