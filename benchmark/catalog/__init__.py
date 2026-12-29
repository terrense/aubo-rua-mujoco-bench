"""Trusted inventory. Policy workers can receive only the public projection."""
from .index import audit, cases, resolve, tasks


def public_task(task):
    row = tasks(task)[0]
    return {key: row[key] for key in ("code", "title", "goal", "family", "arms", "agv")}
