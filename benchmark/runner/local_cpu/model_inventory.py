"""Metadata-only model inventory. No ML libraries or model objects are loaded."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
HOME = Path.home()
MODEL = HOME / "models/Qwen2.5-3B-Instruct"
PYTHON = HOME / "vllm-env/bin/python"
LOCK = BASE / "qwen.lock.json"
SHARDS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
ALLOWED = SHARDS | {
    "config.json", "configuration.json", "generation_config.json",
    "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json",
    "model.safetensors.index.json", "README.md", ".gitattributes", "LICENSE",
}
VERSIONS = ("torch", "transformers", "tokenizers", "safetensors", "jinja2",
            "huggingface_hub", "numpy", "vllm")
GENERATION = {"device": "cpu", "dtype": "bfloat16", "threads": 6, "interop_threads": 1,
              "seed": 1000, "max_new_tokens": 64, "do_sample": False, "num_beams": 1,
              "repetition_penalty": 1.0, "context_tokens": 32768, "attention": "eager"}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    if not sys.flags.isolated or not sys.dont_write_bytecode or Path(sys.executable) != PYTHON:
        raise RuntimeError("use the locked WSL Python with -I -B")
    if MODEL.resolve() != MODEL or {f.name for f in MODEL.iterdir()} != ALLOWED:
        raise RuntimeError("unexpected model directory or filename")
    for path in MODEL.iterdir():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("model requires plain local files")
    config = json.loads((MODEL / "config.json").read_bytes())
    token = json.loads((MODEL / "tokenizer_config.json").read_bytes())
    index = json.loads((MODEL / "model.safetensors.index.json").read_bytes())
    if (config.get("architectures") != ["Qwen2ForCausalLM"] or config.get("model_type") != "qwen2"
            or token.get("tokenizer_class") != "Qwen2Tokenizer"
            or "auto_map" in config or "auto_map" in token
            or set(index["weight_map"].values()) != SHARDS
            or not isinstance(token["chat_template"], str) or not token["chat_template"]):
        raise RuntimeError("invalid model or tokenizer metadata")
    packages = {name: version(name) for name in VERSIONS}
    if packages["transformers"] != "5.17.0":
        raise RuntimeError("transformers version drift")
    files = {name: {"bytes": (MODEL / name).stat().st_size, "sha256": digest(MODEL / name)}
             for name in sorted(ALLOWED)}
    return {"schema": "rua-local-cpu-v1", "model": MODEL.name, "files": files,
            "python": sys.version.split()[0], "packages": packages, "generation": GENERATION,
            "python_sha256": digest(PYTHON),
            "model_sha256": sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "chat_template_sha256": sha256(token["chat_template"].encode("utf-8")).hexdigest()}


if __name__ == "__main__":
    record = inventory()
    with LOCK.open("x", encoding="utf-8") as output:
        json.dump(record, output, sort_keys=True, indent=2)
        output.write("\n")
    print("model_sha256", record["model_sha256"])
    print("chat_template_sha256", record["chat_template_sha256"])
    print("lock_sha256", digest(LOCK))
