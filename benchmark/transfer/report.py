"""Build an offline event timeline from contact intervals, with real and synthetic rows separated."""
import argparse
import gzip
import json
from pathlib import Path
from .run import audit


def build(root):
    audit(root)
    cases = [
        json.loads(line)
        for line in gzip.decompress((root / "evidence.jsonl.gz").read_bytes()).splitlines()
    ]
    examples = json.loads((root / "synthetic.json").read_bytes())
    model = dict(cases=cases, examples=examples)
    template = Path(__file__).with_name("view.html").read_text(encoding="utf8")
    rendered = template.replace(
        "{{payload}}",
        json.dumps(model, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"),
    )
    (root / "index.html").write_bytes(rendered.encode("utf8"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
