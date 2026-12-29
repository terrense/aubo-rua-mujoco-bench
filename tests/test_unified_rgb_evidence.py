"""Offline baseline evidence checks, including honest pre-inference failures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark.verifiers.rgb_audit import _model_evidence


class ModelEvidenceTests(unittest.TestCase):
    def test_missing_decision_trace_rejected_for_dispatch_and_refusal(self):
        with TemporaryDirectory() as tmp:
            for failure in (None, "refused", "invalid"):
                result = dict(first_failure=failure, dispatched=failure is None)
                with self.assertRaisesRegex(ValueError, "missing baseline model evidence"):
                    _model_evidence(Path(tmp), result, result, {})

    def test_preflight_can_fail_without_a_model_call(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            row = dict(first_failure="localize", dispatched=False,
                       before={"steps": 140}, after={"steps": 140})
            self.assertFalse(_model_evidence(path, row, row, {"reason": "ambiguous"}))
            row.update(first_failure="reach", detail="drive rate limit")
            observations = {"part": {}, "zone": {}}
            self.assertFalse(_model_evidence(path, row, row, observations))
            with self.assertRaisesRegex(ValueError, "preflight failure"):
                _model_evidence(path, row, row, {})
            with self.assertRaisesRegex(ValueError, "unexpected activity"):
                _model_evidence(path, dict(row, after={"steps": 141}), row, observations)
            (path / "prompt.json").write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "unexpected activity"):
                _model_evidence(path, row, row, observations)
