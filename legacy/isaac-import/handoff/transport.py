"""One bounded JSON Lines round trip at a time, with a wall-clock deadline."""
import json
import os
import queue
import subprocess
import tempfile
import threading
from pathlib import Path

MAX_REPLY = 64 * 1024

class PolicyError(RuntimeError):
    """The current attempt failed. Never substitute an expert response."""


def require(condition, reason):
    if not condition:
        raise PolicyError(reason)


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _object(items):
    out = dict(items)
    require(len(out) == len(items), "duplicate JSON keys")
    return out


def _invalid(value):
    raise PolicyError("nonfinite JSON value")


def _exchange(proc, requests, replies):
    # The controlling thread can expire even if the child never reads stdin.
    while True:
        data = requests.get()
        if data is None:
            return
        try:
            proc.stdin.write(data)
            proc.stdin.flush()
            line = proc.stdout.readline(MAX_REPLY + 1)
            require(line and line.endswith(b"\n") and len(line) <= MAX_REPLY, "invalid reply length or premature EOF")
            response = json.loads(line.decode("utf8"), parse_constant=_invalid, object_pairs_hook=_object)
            require(isinstance(response, dict), "expected a JSON object")
            replies.put(response)
        except Exception as exc:
            replies.put(exc)
            return


class Process:
    def __init__(self, command, timeout, out):
        require(isinstance(command, (list, tuple)) and command and
                all(isinstance(value, (str, Path)) for value in command), "expected command array")
        require(Path(command[0]).is_absolute(), "absolute executable required")
        self.timeout = timeout
        self.inbox, self.responses = queue.Queue(), queue.Queue()
        self.tmp = tempfile.TemporaryDirectory(prefix="aubo-policy-")
        keys = ("SYSTEMROOT","WINDIR","SYSTEMDRIVE","PATH","TEMP","TMP","LANG","HOME","USERPROFILE")
        env = {k: os.environ[k] for k in keys if k in os.environ}
        env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        try:
            with (out/"policy.stderr.log").open("xb") as err:
                self.proc = subprocess.Popen([str(value) for value in command], cwd=self.tmp.name,
                    env=env, shell=False, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        except BaseException:
            self.tmp.cleanup()
            raise
        self.worker = threading.Thread(target=_exchange,args=(self.proc,self.inbox,self.responses),daemon=True)
        self.worker.start()

    def call(self, obs):
        self.inbox.put((encode(obs)+"\n").encode("utf8"))
        try:
            response = self.responses.get(timeout=self.timeout)
        except queue.Empty:
            raise PolicyError("policy timeout") from None
        if isinstance(response, Exception):
            raise PolicyError("policy transport error: "+str(response)) from response
        require(response.get("request_id") == obs["request_id"], "reply is stale or unsolicited")
        return response

    def close(self):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        self.inbox.put(None)
        self.worker.join(timeout=.1)
        if self.worker.is_alive() and proc.poll() is None:
            proc.kill()
        if not self.worker.is_alive():
            proc.stdin.close()
        try:
            proc.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.)
        self.worker.join(timeout=.2)
        if not self.worker.is_alive():
            proc.stdin.close()
            proc.stdout.close()
        self.tmp.cleanup()
