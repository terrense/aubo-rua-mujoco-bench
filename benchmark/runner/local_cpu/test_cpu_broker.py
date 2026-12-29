"""Metadata and boundary tests only. No inference or model packages."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import cpu_broker as broker
    import model_inventory as model
finally:
    sys.path.pop(0)


class Tests(unittest.TestCase):
    def test_valid_request(self):
        obj = {"system": "Answer once", "prompt": "公开观测"}
        self.assertEqual(broker.request(json.dumps(obj).encode()), obj)

    def test_bad_frames(self):
        for raw in [b'{}', b'[]', b'{"prompt":true,"system":"ok"}',
                    b'{"prompt":"now","prompt":"old","system":"ok"}',
                    b'{"system":"ok","prompt":"now","path":"hidden"}',
                    b'{"system":"ok","prompt":"now"} {}',
                    b'{"system":"ok","prompt":" "}', b'\xff',
                    b' ' * (broker.MAX_REQUEST_BYTES + 1)]:
            with self.assertRaises(ValueError):
                broker.request(raw)

    def test_pinned_file(self):
        raw = model.LOCK.read_bytes()
        lock = broker.verify(raw, lambda: json.loads(raw))
        self.assertEqual(set(lock["files"]), model.ALLOWED)
        self.assertEqual(lock["generation"], model.GENERATION)
        self.assertEqual(lock["packages"]["transformers"], "5.17.0")
        self.assertEqual(lock["generation"]["max_new_tokens"], 64)
        self.assertFalse(lock["generation"]["do_sample"])
        self.assertEqual(lock["generation"]["seed"], 1000)
        self.assertEqual(lock["generation"]["device"], "cpu")
        self.assertLessEqual(lock["generation"]["threads"], 6)

    def test_drift_rejected(self):
        raw = model.LOCK.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "digest"):
            broker.verify(raw + b" ", lambda: json.loads(raw))
        for field in ["python", "model_sha256", "chat_template_sha256", "files",
                      "packages", "generation"]:
            changed = json.loads(raw)
            changed[field] = None
            with self.assertRaisesRegex(RuntimeError, "drift"):
                broker.verify(raw, lambda: changed)

    def test_no_network_or_pickle(self):
        for name in ["socket.connect", "socket.getaddrinfo", "socket.bind",
                     "socket.sendto", "pickle.find_class"]:
            with self.assertRaises(PermissionError):
                broker.offline(name, ())

    def test_imports_are_lazy(self):
        for module in ("transformers", "torch", "tokenizers", "vllm", "safetensors"):
            self.assertNotIn(module, sys.modules)


if __name__ == "__main__":
    unittest.main()
