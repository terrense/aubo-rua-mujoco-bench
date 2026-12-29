"""Lazy native bindings. Hardware has no driver in this repository."""
from importlib import import_module

BACKENDS = {"mujoco": "benchmark.adapters.mujoco",
            "isaac": "benchmark.adapters.isaac", "real_robot": None}


def binding(name):
    module = BACKENDS[name]
    if module is None:
        raise NotImplementedError("real_robot: unsupported, hardware disabled")
    return import_module(module).Native
