"""Post-stop physical check, independent from the dispatch status."""
from agent_harness.contracts import TaskOutcome


def grade(before, after, target, stopped):
    a, b = before.payload, after.payload
    checks = {
        "same_joint": a["joint_name"] == b["joint_name"],
        "new_sample": after.state_version > before.state_version and after.taken_at > before.taken_at,
        "within_budget": 0 < after.taken_at - before.taken_at <= .240001,
        "moved": abs(b["joint_rad"] - a["joint_rad"]) > .01,
        "reached": abs(b["joint_rad"] - target) <= .003,
        "held": stopped and abs(b["velocity_rad_s"]) <= .01,
        "clear": not a["collision"] and not b["collision"],
    }
    first = next((k for k, value in checks.items() if not value), None)
    return TaskOutcome(success=first is None, failure_category=first).to_dict(), checks
