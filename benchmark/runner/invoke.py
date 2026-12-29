"""A trusted, fixed local model transport. Text in and JSON out, no agents or tools in WSL."""
import json
from pathlib import Path
import subprocess
import time

from benchmark.pairing.shared import wire

TIMEOUT_S = 360
BASE = Path(__file__).parent / "local_cpu"


def settings():
    from .baseline import SYSTEM
    return dict(model_lock=wire.sha((BASE / "qwen.lock.json").read_bytes()),
                system=wire.sha(SYSTEM.encode()), timeout_s=TIMEOUT_S,
                step_budget=1, tools=["pick_place"], seed=1000,
                offline=True, device="cpu", untrusted_code=False)


def transport(out):
    def call(prompt, **kwargs):
        if (out / "inference.json").exists():
            raise RuntimeError("one local decision only")
        request = dict(system=kwargs["system"], prompt=prompt)
        wire.write(out / "prompt.json", request)
        started = time.monotonic()
        # Resolve the WSL Python relative to its own home. No project path or
        # user content is interpolated into shell code.
        command = ["wsl.exe", "-d", "Ubuntu-22.04", "--cd", str(BASE.resolve()),
                   "--exec", "sh", "-c", 'exec "$HOME/vllm-env/bin/python" -I -B cpu_broker.py']
        with (out/"inference.log").open("wb") as err:
            result = subprocess.run(command, input=wire.encode(request), stdout=subprocess.PIPE,
                                    stderr=err, timeout=TIMEOUT_S, check=True)
        record = json.loads(result.stdout)
        if (set(record) != {"text", "input_tokens", "output_tokens"}
                or not 0 < record["output_tokens"] <= 64 or not 0 < record["input_tokens"] <= 2048):
            raise ValueError("invalid token counts")
        record.update(seconds=time.monotonic() - started, profile=settings())
        wire.write(out / "inference.json", record)
        def unique(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError("ambiguous model output")
            return dict(pairs)
        return json.loads(record["text"], object_pairs_hook=unique)
    return call
