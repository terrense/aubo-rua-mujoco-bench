"""Physical evidence only. No expert transcript or controller is imported."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import mujoco as mj

from factorybench import ROOT
from factorybench.compile import build
from factorybench.reference import canonical_sha, engine

DT = .002
ARMS = ("i10H", "i5H")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def runs(mask):
    """Half-open runs of consecutive valid 2 ms intervals."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def longest(mask):
    return max((b-a for a, b in runs(mask)), default=0)


def tail(mask):
    bad = np.flatnonzero(~np.asarray(mask, bool))
    return len(mask) - int(bad[-1]) - 1 if len(bad) else len(mask)


def first(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def norm(x):
    return np.linalg.norm(x, axis=-1)


@lru_cache(maxsize=32)
def scene_for(key):
    scene = build(key)[0]
    return scene, canonical_sha(scene)


@lru_cache(maxsize=1)
def pins():
    return json.loads((ROOT / "evidence/sha256.json").read_bytes())


def backend_path(folder):
    """Native batch first, then the same metadata copied inside a portable episode."""
    native = folder.parent / "backend.json"
    return native if native.is_file() else folder / "backend.json"


def raw_hashes(folder):
    """Original SHA pins protect the implicit sample index of the legacy tapes."""
    files = [folder / n for n in ("input.json", "physics.npz", "end.json")]
    files.append(backend_path(folder))
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    ok = None
    if folder.parent.parent.resolve() == (ROOT / "qualification").resolve():
        ok = all(pins().get(p.resolve().relative_to(ROOT.resolve()).as_posix()) == digest[p.name]
                 for p in files)
    return digest, ok


def validate_clock(data, n, legacy):
    if "tick" in data:
        axis = data["tick"]
        need(axis.dtype.kind in "iu" and np.array_equal(axis, np.arange(n)),
             "tick axis is shifted, duplicated or incomplete")
    elif not legacy:
        raise FileNotFoundError("missing tick axis")
    for name in ("belt_drive", "rim_hit", "scan_hit", "jam_alarm", "scale_sample"):
        if name in data:
            a = data[name]
            need(a.shape == (n,) and a.dtype.kind in "biu", f"bad {name} axis")
            if name not in ("rim_hit", "scan_hit"):
                need(np.isin(a, (-1, 0, 1) if name == "belt_drive" else (0, 1)).all(),
                     f"bad {name} state")


class Tape:
    def __init__(self, folder):
        folder = Path(folder)
        self.folder = folder
        self.info = info = json.loads((folder / "input.json").read_bytes())
        self.end = end = json.loads((folder / "end.json").read_bytes())
        self.backend = b = json.loads(backend_path(folder).read_bytes())
        match = re.fullmatch(r"([A-H]0[1-6])/L([0-4])-(10[0-4][0-9])", info.get("source_case_id", info.get("case_id","")))
        need(match, "invalid source case")
        self.code, layout, seed = match.groups()
        self.key = (self.code, int(layout), int(seed))
        self.scene, sha = scene_for(self.key)
        need(info.get("source_sha256", info.get("sha256")) == sha, "wrong source scene")
        need(b["dynamics"] is True and b["pipeline"] is True and b["device"].startswith("cuda")
             and b["broadphase"].lower() == "gpu" and b["dt_s"] == DT and b["probe"] == 0,
             "backend fallback, probe or wrong timestep")
        custom = None
        if "episode_ids" in b:
            ids = b["episode_ids"]
            need(len(set(ids)) == len(ids) == len(b["tasks"]) and folder.name in ids
                 and b["tasks"][ids.index(folder.name)] == self.code, "unpaired station")
            index = ids.index(folder.name)
            spec = json.loads((folder/"spec.json").read_bytes())
            need(spec["episode_id"]==folder.name and spec["source_case_id"]==self.scene["case_id"]
                 and (spec["code"],spec["layout"],spec["seed"])==self.key
                 and info["variant"]==spec["variant"] and info["shape"]==spec["shape"],
                 "station metadata mismatch")
            custom = spec["offset"]
            warm = info["world_step_index"]
            need(type(warm) is int and warm>=0 and abs(info["world_reset_time_s"]-warm*DT)<1e-7,
                 "warm-up clock mismatch")
        else:
            need(b["tasks"].count(self.code) == 1, "ambiguous station")
            index = b["tasks"].index(self.code)
        need(info["shape"] in ("round","source","grille","tail")
             and b["shape"] in (info["shape"],"per_station"), "shape mismatch")
        need(info.get("t0", self.scene["t0"]) == self.scene["t0"] and
             info.get("controller_t0",0.) == 0., "clock origin mismatch")
        self.hashes, self.pinned = raw_hashes(folder)
        self.legacy = self.pinned is not None
        self.n = n = end["steps"]
        need(type(n) is int and n > 0, "invalid step count")
        self.offset = np.array(info["offset_m"], float)
        need(self.offset.shape == (3,) and np.isfinite(self.offset).all(), "bad offset")
        count = len(b["tasks"])
        expected_offset = custom or [(index%5-2 if count>4 else index)*8., (index//5-(count-1)//10)*6., 0.]
        need(np.array_equal(self.offset,expected_offset),"station offset mismatch")
        self.body = {x["name"]: x for x in self.scene["bodies"]}
        self.geom = [g for x in self.scene["bodies"] for g in x["geoms"]]
        self.ids = {g["name"]: g["id"] for g in self.geom if g["name"]}
        self.owner = np.array([x["id"] for x in self.scene["bodies"] for g in x["geoms"]])
        self.free = {}
        motors = 0
        for x in self.scene["bodies"]:
            for j in x["joints"]:
                if j["kind"] == "free":
                    self.free[x["name"]] = (j["q_index"], j["q_index"] - len(self.free))
                motors += int(j["motor"] is not None)
        self.masses = {name: body["mass"] for name, body in self.body.items()}
        for name, mass in info.get("mass_kg", {}).items():
            need(name in self.free and 0 < mass < 100 and np.isfinite(mass), "invalid mass")
            self.masses[name] = mass
        if "variant" in info:
            from paired_isaac.plans import WEIGHTS
            expected = {k:self.body[k]["mass"] for k in self.free}
            variant = info["variant"]
            if variant!="base":
                need(variant in WEIGHTS and self.code==("C04" if "payload" in WEIGHTS[variant] else "H02"),
                     "variant mismatch")
                expected.update(WEIGHTS[variant])
            need(info.get("mass_kg")==expected,"mass metadata inconsistent with variant")
        with np.load(folder / "physics.npz", allow_pickle=False) as z:
            self.data = d = {k: z[k] for k in z.files}
        need(all(x.dtype.kind in "biuf" and np.isfinite(x).all() for x in d.values()),
             "non-finite or nonnumeric sample")
        validate_clock(d, n, self.legacy or set(info)=={"case_id","shape","sha256","offset_m"})
        nq = len(self.scene["qpos"])
        nv = nq - len(self.free)
        m = end["contacts"]
        for name, shape in (("q", (n,nq)), ("v", (n,nv)), ("ctrl", (n,motors)),
                            ("contacts", (m,7)), ("detail", (m,6)), ("drives", (n,2,24))):
            if name not in d:
                raise FileNotFoundError("missing " + name)
            need(d[name].shape == shape, "wrong shape " + name)
        for name, width in (("q0",nq), ("v0",nv)):
            if "episode_ids" in b and name not in d:
                raise FileNotFoundError("missing reset sample " + name)
            if name in d:
                need(d[name].shape == (width,), "bad reset sample " + name)
        self.q, self.v = d["q"], d["v"]
        for i, _ in self.free.values():
            need((abs(norm(self.q[:, i+3:i+7])-1.) < 1e-4).all(), "bad free joint quaternion")
            if "q0" in d:
                need(abs(norm(d["q0"][i+3:i+7])-1.) < 1e-4, "bad reset quaternion")
        self.contacts, self.detail = c, det = d["contacts"], d["detail"]
        need((c[:, :3] == np.floor(c[:, :3])).all() and (c[:, :4] >= 0).all()
             and (c[:,0] < n).all() and (np.diff(c[:,0]) >= 0).all()
             and (c[:,1:3] < len(self.geom)).all(), "contact index or force")
        self.t, self.a, self.b = c[:, :3].astype(np.intp).T
        self.ba, self.bb = a, h = self.owner[self.a], self.owner[self.b]
        need((a > 0).all() and (a != h).all() and np.array_equal(det[:,4], a)
             and np.array_equal(det[:,5], np.where(h==0, -self.b-1, h)),
             "cross-station or unmapped body")
        need((abs(norm(det[:, :3])-1.) < 1e-5).all(), "non-unit contact normal")
        need((np.abs(c[:,4:]) < [5.,4.,3.]).all(), "point outside local station")
        for name in ("rim_hit","scan_hit"):
            if name in d:
                need(((d[name] >= -2) & (d[name] < len(self.geom))).all(), "ray geom index")
        if "q0" in d:
            self.reset_step_delta = float(norm(self.q[0]-d["q0"]))
        self.flags = dict(implicit_axis="tick" not in d, initial_state_unrecorded="q0" not in d,
                          legacy_step_end=b.get("contacts_at") != "step_start",
                          legacy_point=b.get("point_pair") is not True,
                          legacy_camera=(folder.parent / "legacy_camera.json").exists())
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = engine(self.code).model(*self.key)
        return self._model

    def hit(self, rows):
        out = np.zeros(self.n, bool)
        out[self.t[rows]] = True
        return out

    def force(self, rows, vertical=False):
        f = self.contacts[:,3]
        if vertical:
            f = f * abs(self.detail[:,2])
        return np.bincount(self.t[rows], weights=f[rows], minlength=self.n)

    def obj(self, name):
        i, j = self.free[name]
        return self.q[:, i:i+7], self.v[:, j:j+6]

    def other(self, name):
        body = self.body[name]["id"]
        return np.where(self.ba==body, self.b, np.where(self.bb==body, self.a, -1))

    def pads(self, other, arm):
        return [other == self.ids[f"{arm}_jaw{j}_pad"] for j in (0,1)]

    def fingers(self, other, arm):
        rows = self.pads(other, arm)
        load = np.column_stack([self.force(r) for r in rows])
        return load.min(axis=1) > .10, self.hit(rows[0] | rows[1]), load


class Result:
    def __init__(self, tape):
        self.tape = tape
        self.checks, self.provenance, self.events, self.reasons = {}, {}, [], []
        self.metrics = {}

    def test(self, key, value, source="derived"):
        need(key not in self.checks, "duplicate check")
        self.checks[key] = None if value is None else bool(value)
        self.provenance[key] = "missing" if value is None and source == "derived" else source
        if not value:
            self.reasons.append(key)

    def event(self, kind, start, end, source="derived"):
        if start is not None:
            need(0 <= start < end <= self.tape.n, "out of bounds event")
            self.events.append(dict(kind=kind, start=int(start), end=int(end), source=source))

    def finish(self):
        t = self.tape
        if not self.checks:
            self.test("task_rules_not_implemented", None)
        if t.flags["implicit_axis"] and t.pinned is None:
            self.test("unpinned_implicit_axis",None)
        if t.end["status"] != "end":
            self.test("recorded_end", None)
        values = list(self.checks.values())
        status = "fail" if False in values else "insufficient_evidence" if None in values else "pass"
        if t.pinned is False:
            status = "invalid"
            self.reasons.append("pinned file mismatch")
        return dict(code=t.code, layout=t.key[1], seed=t.key[2], case_id=t.scene["case_id"],
                    steps=t.n, status=status, passed={"pass":True, "fail":False}.get(status),
                    variant=t.info.get("variant", "original"), checks=self.checks,
                    provenance=self.provenance, metrics=self.metrics,
                    events=sorted(self.events, key=lambda e:e["start"]), flags=t.flags,
                    reasons=self.reasons, hashes=t.hashes, pinned=t.pinned,
                    clock=dict(dt_s=DT, record_t0_s=t.scene["t0"], controller_t0_s=0.,
                               contacts="pre", qv="post", warmup_steps=t.info.get("world_step_index"),
                               world_reset_time_s=t.info.get("world_reset_time_s"),
                               first_step_delta=getattr(t,"reset_step_delta",None)))
