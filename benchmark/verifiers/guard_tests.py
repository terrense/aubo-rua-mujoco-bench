"""Check a completed local model episode against independent negative controls."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from benchmark.pairing.shared import wire
from benchmark.verifiers.rgb_audit import audit


def check_guards(original):
    _, _, record = audit(original)
    if not record["dispatched"] or not record["passed"]:
        raise ValueError("expected a verified successful local baseline")
    cases = {"broken_seal": "integrity mismatch", "private_input": "unauthorized model inputs",
             "fake_grade": "regrade mismatch", "wrong_revision": "policy source drift",
             "stale_readback": "receipt chain", "over_budget": "inference budget",
             "missing_loop": "missing baseline model evidence",
             "missing_prompt": "missing baseline model evidence",
             "missing_inference": "missing baseline model evidence"}
    observed = []
    for name, expected in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"copy"
            shutil.copytree(original, folder)
            if name == "broken_seal":
                (folder/"extra").write_bytes(b"unregistered")
            elif name == "private_input":
                data = wire.read(folder/"prompt.json")
                user = json.loads(data["prompt"])
                user["view"]["seed"] = 42
                data["prompt"] = json.dumps(user)
                wire.write(folder/"prompt.json", data)
            elif name == "fake_grade":
                d = wire.read(folder/"result.json")
                d["verdict"]["checks"]["lift"] = False
                wire.write(folder/"verdict.json", d["verdict"])
                wire.write(folder/"result.json", d)
            elif name == "wrong_revision":
                d = wire.read(folder/"manifest.json")
                d["action"]["sources"]["runner/rgb.py"] = "0"*64
                wire.write(folder/"manifest.json", d)
            elif name == "stale_readback":
                d = wire.read(folder/"post-action.json")
                d["state_version"] = 0
                wire.write(folder/"post-action.json", d)
            elif name.startswith("missing_"):
                if name == "missing_loop":
                    for filename in ("result.json", "native.json"):
                        d = wire.read(folder / filename)
                        del d["loop"]
                        wire.write(folder / filename, d)
                (folder / (name.removeprefix("missing_") + ".json")).unlink()
            else:
                d = wire.read(folder/"inference.json")
                d["output_tokens"] = 65
                wire.write(folder/"inference.json", d)
            if name != "broken_seal":
                (folder/"SHA256SUMS").write_bytes(wire.sums(folder))
            try:
                audit(folder)
            except ValueError as exc:
                if str(exc) != expected:
                    raise
                observed.append(name)
            else:
                raise RuntimeError(f"negative control accepted: {name}")
    return observed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    print(json.dumps({"rejected": check_guards(p.parse_args().episode)}))
