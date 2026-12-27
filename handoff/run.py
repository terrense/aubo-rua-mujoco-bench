"""One offline AUBO trial in an isolated Isaac Lab process. See README.md."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from evidence import HERE, MASS, SCENES, FAULTS, digest, need, plan, sources, write
from interface import ACTIONS, sha, wire
from transport import Process


def serve(src, worker):
    raw = src.read_bytes()
    obs = json.loads(raw)
    uid = src.stem
    need(re.fullmatch(r"[0-9a-f]{24}", uid) and obs["request_id"] == uid and wire(obs) == raw,
         "bad input record")
    start = time.monotonic()
    try:
        response = worker.call(obs)
        need(response["evidence"]["input_sha256"] == sha(raw), "wrong input digest")
        need(response["action"] in ACTIONS, "unknown skill")
        result = dict(response=response)
    except Exception as exc:
        result = dict(error=f"{type(exc).__name__}: {exc}")
    result["wall_ms"] = 1000*(time.monotonic()-start)
    tmp = src.with_suffix(".sending")
    with tmp.open("xb") as f:
        f.write(wire(result))
    tmp.rename(src.with_suffix(".output"))


def execute(out, policy_command):
    # Keep the simulator's import path separate from policy and judge dependencies.
    worker = Process(policy_command, 240, out)
    try:
        cmd = [sys.executable, "-B", "-u", "-X", "utf8", str(HERE/"_kit.py"), str(out)]
        sim = subprocess.Popen(cmd)
        try:
            while sim.poll() is None:
                for src in out.glob("*.input"):
                    if not src.with_suffix(".output").exists():
                        serve(src, worker)
                time.sleep(.04)
            need(sim.returncode == 0 and (out/"episode.json").is_file(), "incomplete Kit run")
        finally:
            if sim.poll() is None:
                sim.terminate()
                sim.wait()
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--object", choices=MASS, default="mic")
    p.add_argument("--scene", choices=SCENES, default="bay1")
    p.add_argument("--fault", choices=FAULTS, default="nominal")
    p.add_argument("--y-mm", type=float, help="offset from nominal Y, defaults to 0 or +30")
    p.add_argument("--yaw-deg", type=float, default=0., help="relative to the nominal yaw")
    p.add_argument("--policy", choices=("feedback","fixed","external"), default="feedback")
    p.add_argument("--policy-script", type=Path, help="local external JSONL Python policy")
    p.add_argument("--policy-python", type=Path, help="Python for the external policy")
    p.add_argument("--capture-only", action="store_true", help="run replay.py --seal later")
    a = p.parse_args()
    config = plan(a.object, a.scene, a.fault, a.policy, a.y_mm, a.yaw_deg)
    if a.policy == "external":
        need(a.policy_script and a.policy_script.is_file(), "--policy-script required")
        py = a.policy_python or Path(sys.executable)
        script = a.policy_script.resolve()
        tail = []
    else:
        need(not (a.policy_script or a.policy_python), "use --policy external to supply a script")
        py = Path(sys.executable)
        script, tail = HERE/"baselines.py", [a.policy]
    command = [py.resolve(), "-B", "-u", "-X", "utf8", script, *tail]
    need(os.environ.get("OMNI_KIT_ACCEPT_EULA") == "YES",
         "Isaac Sim requires prior acceptance of the NVIDIA Omniverse license")
    need(sys.version_info[:2] == (3,11), "use the Isaac Sim 5.1 Python 3.11 environment")
    import verify  # verify the original process judge before starting Kit
    import imageio_ffmpeg
    imageio_ffmpeg.get_ffmpeg_exe()
    out = a.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    write(out/"run.json", dict(**config, policy_sha256=digest(script), sources=sources()))
    print("HANDOFF", json.dumps(config), out, flush=True)
    execute(out, command)
    if not a.capture_only:
        from replay import seal
        seal(out)


if __name__ == "__main__":
    main()

