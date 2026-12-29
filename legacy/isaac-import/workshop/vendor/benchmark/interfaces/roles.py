"""Capability binding. This module has no simulator, robot vendor or network dependency."""
from dataclasses import dataclass
from typing import Mapping

COMMON = {
    "giver": ("observe", "pick", "verify_grasp", "retreat"),
    "receiver": ("observe", "pick", "verify_grasp", "retreat", "deliver", "switch_view"),
    "station": ("verify_delivery",),
}


def requirements(route):
    if route not in ("direct", "relay"):
        raise ValueError("the shared tabletop process supports direct or relay")
    return {
        **COMMON,
        "giver": COMMON["giver"] + (("present", "release") if route == "direct" else ("stage",)),
    }


@dataclass(frozen=True)
class Binding:
    """Resolve logical role.verb to a registered skill and map physical evidence by actor ID."""

    embodiment: str
    actors: Mapping[str, str]
    skills: Mapping[str, str]

    def __post_init__(self):
        if not isinstance(self.embodiment, str) or not self.embodiment.strip():
            raise ValueError("an embodiment identifier is required")
        if not self.actors or not all(isinstance(a, str) and a for a in self.actors.values()):
            raise ValueError("each role needs an actor")
        if len(set(self.actors.values())) != len(self.actors):
            raise ValueError("distinct roles must not share a physical actor")
        if len(set(self.skills.values())) != len(self.skills):
            raise ValueError("ambiguous capability mapping")
        for name, value in self.skills.items():
            role, sep, verb = name.partition(".")
            if role not in self.actors or not sep or not verb or not isinstance(value, str) or not value:
                raise ValueError(f"invalid role binding: {name}")

    def bind(self, required, capabilities):
        """Validate BEFORE executing. Native skill names must be present in this workcell."""
        missing = set()
        resolved = {}
        offered = set(capabilities)
        for role, verbs in required.items():
            if role not in self.actors:
                missing.add(role)
            for verb in verbs:
                name = role + "." + verb
                skill = self.skills.get(name)
                if skill is None or skill not in offered:
                    missing.add(name)
                else:
                    resolved[name] = skill
        if missing:
            raise ValueError("unavailable: " + ", ".join(sorted(missing)))
        return resolved

    def read(self, by_actor):
        """One backend's {physical_actor: (touch, grip)} becomes canonical role evidence."""
        result = {}
        for role in ("giver", "receiver"):
            actor = self.actors[role]
            if actor not in by_actor:
                raise ValueError("missing contact evidence for " + role)
            touch, grip = by_actor[actor]
            if type(touch) is not bool or type(grip) is not bool or (grip and not touch):
                raise ValueError("inconsistent contact evidence")
            result[role] = (touch, grip)
        return result

    def public_frame(self, payload):
        """Copy the closed loop's public payload, substituting logical actor and skill IDs."""
        physical = {v.lower(): k for k, v in self.actors.items()}
        skill_ids = {v: k for k, v in self.skills.items()}

        def convert(value):
            if isinstance(value, dict):
                return {physical.get(k.lower(), k): convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [convert(v) for v in value]
            if isinstance(value, str):
                if value in skill_ids:
                    return skill_ids[value]
                if value.lower() in physical:
                    return physical[value.lower()]
            return value

        return convert(payload)


def aubo(caps):
    """The reference backend is the only place that knows these skill namespaces."""
    actors = {"giver": "i10h", "receiver": "i5h", "station": "station"}
    native = {name: role for role, name in actors.items()}
    mapping = {}
    for name in caps:
        actor, _, verb = name.partition(".")
        if actor in native:
            mapping[native[actor] + "." + verb] = name
    return Binding("aubo_i10h_i5h_parallel_jaws_v1", actors, mapping)


WORKSHOP_REQUIRED = {
    "transport": ("dispatch", "repark"),
    "giver": ("press", "prepare_return", "stop_return"),
    "receiver": ("press", "start_return"),
    "station": ("check_dock", "watch_return", "verify_cycle"),
}


def workshop(caps):
    """Minimum additional dispatch and return-loop capabilities. Use the full station registry separately."""
    actors = {"giver": "i10h", "receiver": "i5h", "station": "station", "transport": "agv"}
    native = {name: role for role, name in actors.items()}
    mapping = {}
    for name in caps:
        actor, _, verb = name.partition(".")
        if actor in native:
            mapping[native[actor] + "." + verb] = name
    return Binding("aubo_i10h_i5h_mobile_workshop_v1_1", actors, mapping)
