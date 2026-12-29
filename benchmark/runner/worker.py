"""One synchronous episode in the selected interpreter. No external policy."""
import sys
from pathlib import Path

from benchmark.adapters import binding
from benchmark.pairing.shared import wire
from .lock import load, verify_imports


def main(out):
    pin = load()
    print("RUA Core", pin["core_path"], pin["core_sha"], flush=True)
    meta = wire.read(out / "manifest.json")
    if pin != meta["pin"] or pin["bench_dirty"]:
        raise RuntimeError("native pin drift")
    spec, backend = meta["key"], meta["backend"]
    wire.key(spec)
    key = spec["task"], spec["layout"], spec["seed"]
    native = binding(backend)(*key, out)
    try:
        if spec["variant"] == "smoke":
            from .control import smoke
            result = smoke(native, out)
        elif spec["variant"] == "oracle":
            import numpy as np
            with np.load(out / "oracle.npz", allow_pickle=False) as payload:
                if wire.sha(payload["ctrl"].tobytes()) != meta["action"]["actuator_sha256"]:
                    raise ValueError("oracle payload drift")
                before = native.observe()
                try:
                    raw = native.replay(payload)
                finally:
                    stopped = native.stop()
                np.savez_compressed(out / "raw.npz", **raw)
                result = dict(before=before, after=native.observe(), stop_confirmed=stopped)
        else:
            raise ValueError("unknown diagnostic")
        verify_imports(Path(pin["core_path"]).parents[1])
        wire.write(out / "native.json", dict(key=spec, backend=backend, pin=pin, **result))
    finally:
        native.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
