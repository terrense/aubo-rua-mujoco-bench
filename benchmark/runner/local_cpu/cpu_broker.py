"""One request per process. Use isolated Python, stdin JSON and an external timeout.

--check validates the runtime and files without importing the ML stack.
The model's response is returned verbatim as data. The caller must validate
it against a public capability allowlist and apply any execution permissions.
"""

from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
LOCK_SHA256 = "e8ff47928608f740f61011a2fc2e10ff3848cd74989891f8edf16dcab99b7502"
MAX_REQUEST_BYTES = 1048576


def pairs(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def request(raw):
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("request exceeds transport limit")
    data = json.loads(raw.decode("utf8"), object_pairs_hook=pairs)
    if type(data) is not dict or set(data) != {"system", "prompt"}:
        raise ValueError("only system and prompt allowed")
    for value in data.values():
        if type(value) is not str or not value.strip():
            raise ValueError("nonempty text required")
        value.encode("utf8")
    return data


def verify(raw, inventory):
    if sha256(raw).hexdigest() != LOCK_SHA256:
        raise RuntimeError("unexpected lock digest")
    locked = json.loads(raw, object_pairs_hook=pairs)
    if inventory() != locked:
        raise RuntimeError("model, Python environment, tokenizer or generation drift")
    return locked


def offline(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
                 "socket.gethostbyname", "socket.gethostbyaddr", "pickle.find_class"}:
        raise PermissionError("network or pickle operation refused")


def configure():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("run with -I -B")
    sys.addaudithook(offline)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
        OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="1",
    )


def infer(model_dir, lock, data):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    import torch
    from transformers import GenerationConfig, Qwen2ForCausalLM, Qwen2Tokenizer

    torch.set_num_threads(min(6, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(1000)
    local = dict(local_files_only=True, trust_remote_code=False, token=False)
    tok = Qwen2Tokenizer.from_pretrained(str(model_dir), **local)
    if sha256(tok.chat_template.encode("utf8")).hexdigest() != lock["chat_template_sha256"]:
        raise RuntimeError("runtime template drift")
    messages = [{"role": "system", "content": data["system"]},
                {"role": "user", "content": data["prompt"]}]
    encoded = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                      return_tensors="pt", return_dict=True)
    n = int(encoded["input_ids"].shape[1])
    if not 0 < n <= lock["generation"]["context_tokens"] - 64:
        raise ValueError("input exceeds available context")
    model = Qwen2ForCausalLM.from_pretrained(
        str(model_dir), use_safetensors=True, weights_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", **local,
    )
    model.eval()
    if any(t.device.type != "cpu" for t in model.parameters()):
        raise RuntimeError("CPU model required")
    cfg = GenerationConfig(max_new_tokens=64, do_sample=False, num_beams=1,
                           repetition_penalty=1.0, eos_token_id=[151645, 151643],
                           bos_token_id=151643, pad_token_id=151643, return_dict_in_generate=False)
    with torch.inference_mode():
        output = model.generate(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                                generation_config=cfg)
    generated = output[0, n:]
    return {"text": tok.decode(generated, skip_special_tokens=True),
            "input_tokens": n, "output_tokens": int(generated.numel())}


def main():
    configure()
    if sys.argv[1:] not in ([], ["--check"]):
        raise ValueError("unexpected arguments")
    sys.path.insert(0, str(BASE))
    try:
        import model_inventory as inventory
    finally:
        sys.path.pop(0)
    if len(sys.argv) == 2:
        lock = verify(inventory.LOCK.read_bytes(), inventory.inventory)
        result = {"verified": True, "model_sha256": lock["model_sha256"],
                  "chat_template_sha256": lock["chat_template_sha256"],
                  "lock_sha256": LOCK_SHA256}
    else:
        data = request(sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1))
        lock = verify(inventory.LOCK.read_bytes(), inventory.inventory)
        with redirect_stdout(sys.stderr):
            result = infer(inventory.MODEL, lock, data)
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8"))


if __name__ == "__main__":
    main()
