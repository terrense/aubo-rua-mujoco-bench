"""Trusted physics worker. All scoring and visualization happen after shutdown."""
from importlib.metadata import version
from pathlib import Path
import sys

from benchmark.adapters import binding
from benchmark.pairing.shared import wire
from .lock import load, verify_imports


def main(folders):
    import numpy as np
    pin = load()
    print("RUA Core", pin["core_path"], pin["core_sha"], flush=True)
    records = [wire.read(path / "manifest.json") for path in folders]
    backend = records[0]["backend"]
    if backend == "mujoco":
        wire.require(version("mujoco") == "3.3.7", "unexpected MuJoCo release")
    Native = binding(backend)
    items = []
    for out, meta in zip(folders, records, strict=True):
        if pin != meta["pin"] or pin["bench_dirty"] or meta["backend"] != backend:
            raise RuntimeError("native pin drift")
        spec = meta["key"]
        wire.key(spec)
        payload = None
        if spec["variant"] == "oracle":
            with np.load(out / "oracle.npz", allow_pickle=False) as archive:
                payload = dict(archive)
            if wire.sha(payload["ctrl"].tobytes()) != meta["action"]["actuator_sha256"]:
                raise ValueError("oracle payload drift")
        elif spec["variant"] not in ("smoke","sensor","baseline") or len(folders) != 1:
            raise ValueError("unknown diagnostic or unsupported batch")
        items.append((spec["task"], spec["layout"], spec["seed"], out, payload))

    def seal(i, result):
        verify_imports(Path(pin["core_path"]).parents[1])
        wire.write(folders[i] / "native.json", dict(key=records[i]["key"], backend=backend,
                                                    pin=pin, **result))

    def emit(i, raw, before, after, stop_confirmed):
        np.savez_compressed(folders[i] / "raw.npz", **raw)
        seal(i, dict(before=before, after=after, stop_confirmed=stop_confirmed))

    if len(items) > 1 and backend == "isaac":
        Native.replay_many(items, emit)
        return
    for i, (task, layout, seed, out, payload) in enumerate(items):
        native = Native(task, layout, seed, out)
        try:
            if records[i]["key"]["variant"] in ("sensor", "baseline"):
                from .rgb import execute
                seal(i, execute(native, backend, (task, layout, seed), out, pin,
                                baseline=records[i]["key"]["variant"] == "baseline"))
            elif payload is None:
                from .control import smoke
                seal(i, smoke(native, out))
            else:
                before = native.observe()
                try:
                    raw = native.replay(payload)
                finally:
                    stopped = native.stop()
                emit(i, raw, before, native.observe(), stopped)
        except BaseException:
            # Kit may terminate Python in close(). Keep the actual error.
            import traceback
            detail = traceback.format_exc()
            print(detail, file=sys.stderr, flush=True)
            (out / "worker-error.txt").write_text(detail, encoding="utf8")
            raise
        finally:
            native.close()


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
