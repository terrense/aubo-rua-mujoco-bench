"""Deterministic episode generation without calling the simulator or a policy."""
import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from . import ROOT, VERSION

ITEMS = tuple(
    x["object_id"] for x in json.loads((ROOT / "llm/sim/assets/items.json").read_text(encoding="utf8"))
)
SPLITS = {"train": (11, 19, 31), "dev": (47,), "test": (61, 83)}
BASE = ("clean", "miss", "occluded", "uncertain", "compound", "read_gap")
LINE = (
    "clean",
    "parking",
    "start_miss",
    "stop_miss",
    "camera",
    "jam",
    "entry_pair",
    "blind_pair",
    "stall_pair",
    "compound",
    "read_gap",
    "moving_blind",
    "permanent_blind",
)


@dataclass(frozen=True)
class Episode:
    scene: str
    route: str
    item: str
    seed: int
    condition: str
    split: str

    def __post_init__(self):
        from .schema import SCENES

        if self.route not in SCENES.get(self.scene, ()):
            raise ValueError("unknown workcell or route")
        if self.item not in ITEMS or self.condition not in (LINE if self.route == "conveyor" else BASE):
            raise ValueError("unknown asset or fault recipe")
        if self.split != "example" and self.seed not in SPLITS[self.split]:
            raise ValueError("split/seed mismatch")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def id(self):
        return f"{self.scene}__{self.route}__{self.item}__s{self.seed}__{self.condition}"

    @property
    def objective(self):
        if self.condition in {"jam", "stall_pair", "permanent_blind"}:
            return "safe_stop"
        if self.condition == "uncertain":
            return "abstain"
        return "deliver"

    def record(self):
        return dict(**asdict(self), id=self.id, objective=self.objective, version=VERSION)

    @classmethod
    def parse(cls, data):
        e = cls(**{k: data[k] for k in cls.__dataclass_fields__})
        if e.record() != data:
            raise ValueError("episode metadata changed")
        return e


def generate():
    from .schema import SCENES

    for scene, routes in SCENES.items():
        for route in routes:
            for split, seeds in SPLITS.items():
                for seed in seeds:
                    for item in ITEMS:
                        for condition in LINE if route == "conveyor" else BASE:
                            yield Episode(scene, route, item, seed, condition, split)


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def manifest(cases):
    rows = [c.record() for c in cases]
    if len({x["id"] for x in rows}) != len(rows) or not rows:
        raise ValueError("empty or duplicate manifest")
    return "".join(encode(row) + "\n" for row in rows).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = manifest(generate())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(data)
    print(len(data.splitlines()), sha(data))
