"""Monotonic pacing and a structured-observation clock. No sleeping simulator during inference."""
from __future__ import annotations
import threading, time
from .core import Evidence, RATES, DT, SIM_SECONDS


class StopTrial(Exception):
    pass


class Pace:
    def __init__(self, env, tier):
        self.evidence = Evidence(env)
        self.rho = RATES[tier]
        self.started = None
        self.wall = [0.0]
        self.exceeded = None
        self.max_lag = 0.0
        self.end_reason = None

    @property
    def ticks(self):
        return self.evidence.n

    def now(self):
        if self.started is None:
            self.started = time.perf_counter()
        return time.perf_counter() - self.started

    def halt(self, reason):
        self.end_reason = reason
        raise StopTrial(reason)

    def check(self):
        if self.end_reason:
            raise StopTrial(self.end_reason)
        if not self.rho:
            return
        t = self.now()
        lag = max(0.0, t * self.rho - self.ticks * DT)
        self.max_lag = max(self.max_lag, lag)
        if lag > 0.25:
            if self.exceeded is None:
                self.exceeded = t
            if t - self.exceeded >= 0.25 or lag > 0.25 + 0.25 * self.rho:
                self.halt("realtime_clock_overrun")
        else:
            self.exceeded = None
        if t * self.rho >= SIM_SECONDS:
            self.halt("time_limit")

    def advance(self):
        if self.ticks >= round(SIM_SECONDS / DT):
            self.halt("time_limit")
        self.check()
        if self.rho:
            delay = (self.ticks + 1) * DT / self.rho - self.now()
            if delay > 0:
                time.sleep(delay)
            self.check()
        self.evidence.advance()
        self.wall.append(self.now())

    def sync(self):
        self.check()
        while self.rho and (self.ticks + 1) * DT <= self.now() * self.rho:
            self.advance()

    def request(self, fn, payload):
        # One writer owns physics. A worker gets an immutable-by-copy public view.
        ready = threading.Event()
        response = []

        def worker():
            try:
                response.append(fn(payload))
            except Exception as exc:
                response.append(exc)
            finally:
                ready.set()

        start = self.now()
        threading.Thread(target=worker, daemon=True).start()
        if not self.rho:
            if not ready.wait(120.0):
                self.halt("policy_timeout")
        while not ready.is_set():
            due = (self.ticks + 1) * DT / self.rho - self.now()
            if due > 0 and ready.wait(due):
                break
            self.advance()
        self.sync()
        if not response or isinstance(response[0], BaseException):
            self.halt("policy_error")
        return response[0], self.now() - start


def score(pace, grade, expected, success, origin):
    """Independent progress events earn 80 points. Verified completion earns 20."""
    invalid = pace.end_reason == "realtime_clock_overrun"
    times = {}
    for k, t in grade["events"].items():
        if k not in expected:
            continue
        i = max(0, min(pace.ticks, round((t - origin) / DT)))
        times[k] = pace.wall[i]
    partial = 80 * len(times) / len(expected)
    area = None
    if pace.rho:
        h = SIM_SECONDS / pace.rho
        area = 80 * sum(max(0.0, 1 - t / h) for t in times.values()) / len(expected)
        if success:
            area += 20 * max(0.0, 1 - pace.now() / h)
    return dict(
        infra_invalid=invalid,
        success=None if invalid else bool(success),
        score=None if invalid else round(partial + 20 * int(success), 6),
        at_score=None if invalid or area is None else round(area, 6),
        milestone_wall_s=times,
        wall_s=pace.now(),
        max_physics_lag_s=pace.max_lag,
        image_age_s=None,
        sim_s=pace.ticks * DT,
    )
