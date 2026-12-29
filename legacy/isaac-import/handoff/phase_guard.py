"""AUBO 500 Hz interlock, driven only by commands, encoders and jaw loads.

Call once after each physics step. A stop latches and must inhibit all
subsequent motion commands. Both safety and fault events are timestamped on
the observation step. The first departing command has already been applied.
Neither contact identity nor actual placement can be inferred by this guard.
"""
from collections import deque

import numpy as np


class Guard:
    """One instance per reset. Arm order i10H, i5H, pad order jaw0, jaw1."""

    nominal = (.0278, .0173)       # m, slide reading includes pad thickness
    open_gap = .054
    threshold = 2.0                # N on EACH finger
    arms = ('i10H', 'i5H')

    def __init__(self):
        self.events = []
        self.reason = ''
        self.phase = 'approach'
        self._last = None
        self._history = deque(maxlen=51)  # include the sample immediately before the longest window
        self._bad = [0, 0]
        self._origin = None
        self._moved = [False, False]

    def _stop(self, k, reason, **details):
        self.reason = reason
        self.events.append(dict(tick=int(k), event='stop', decision='stop',
                                reason=reason, phase=self.phase, **details))
        return reason

    def _confirm(self, k, transition, n, arms):
        """Inspect exactly the n preceding consecutive, stationary samples."""
        if len(self._history) <= n:
            return self._stop(k, transition + '_unconfirmed', samples=len(self._history))
        q, v, cmd, rate, load = map(np.stack, zip(*list(self._history)[-n:]))
        for i in arms:
            jaw = q[:, i, 6:]
            lag = jaw - cmd[:, i, 6:]
            if not (np.all(np.abs(jaw - self.nominal[i]) < .003)
                    and np.all((lag > .001) & (lag < .012))
                    and np.max(np.abs(v[:, i, 6:])) < .04
                    and np.max(np.abs(jaw - jaw[0])) < .0005
                    and np.max(np.abs(q[:, i, :6] - cmd[:, i, :6])) < .002
                    and np.max(np.abs(v[:, i, :6])) < .030
                    and np.all(cmd[:, i] == self._history[-n-1][2][i])
                    and not rate[:, i].any()):
                return self._stop(k, transition + '_unconfirmed', arm=self.arms[i])
            if not np.all(load[:, i] >= self.threshold):
                return self._stop(k, 'no_confirmed_load', transition=transition,
                                  arm=self.arms[i], min_N=float(load[:, i].min()))
        self.events.append(dict(tick=int(k), event=transition, decision='allow',
                                transition=transition, confirmed_steps=n,
                                min_N=float(load[:, arms].min())))
        return ''

    def _carrying(self, k, i, q, load):
        low = float(load[i].min())
        self._bad[i] = self._bad[i] + 1 if low < self.threshold else 0
        if self._bad[i] >= 3:
            return self._stop(k, 'tactile_force_loss', arm=self.arms[i],
                              min_N=low, low_steps=self._bad[i])
        if np.any(np.abs(q[i, 6:] - self.nominal[i]) > .003):
            return self._stop(k, ('giver', 'receiver')[i] + '_grip_lost', arm=self.arms[i])
        return ''

    def step(self, k, q, v, cmd, rate, load):
        """Return '' if allowed, else a persistent stop reason.

        q, v, cmd, rate are (2,8) in radians, metres, and derivatives per
        second. load is (2,2) unfiltered per-jaw net contact force norms in N.
        k may start anywhere and is used only for chronology and event stamps.
        """
        if self.reason:
            return self.reason
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
            return self._stop(self._last if self._last is not None else 0, 'invalid_sample_index')
        k = int(k)
        if self._last is not None and k != self._last + 1:
            return self._stop(k, 'nonconsecutive_encoder_samples')
        self._last = k
        try:
            batch = tuple(np.asarray(x) for x in (q, v, cmd, rate, load))
        except (ValueError, TypeError, OverflowError):
            return self._stop(k, 'invalid_sensor_packet')
        if any(a.shape != (2, 8) or a.dtype.kind not in 'fiu' or
               not np.isfinite(a).all() for a in batch[:4]):
            return self._stop(k, 'invalid_encoder_or_command')
        q, v, cmd, rate, load = batch
        if load.shape != (2, 2) or load.dtype.kind not in 'fiu' or not (
                np.isfinite(load).all() and (load >= 0).all()):
            return self._stop(k, 'invalid_force_sensor')

        if not self._history:
            if np.any(np.abs(cmd[:, 6:] - self.open_gap) > .0002) or rate.any():
                return self._stop(k, 'initial_command_not_open_and_stationary')
            self._origin = q[:, :6].copy()
        previous = self._history[-1][2] if self._history else cmd
        delta = cmd.astype(float) - previous
        moving = np.any((delta[:, :6] != 0) | (rate[:, :6] != 0), axis=1)
        # Reference positions are float32. The first nonzero velocity can
        # precede the first representable displacement. Observe both signals.
        direction = np.where(delta[:, 6:] != 0, delta[:, 6:], rate[:, 6:])
        if (np.any(direction[:, 0] != direction[:, 1])
                or np.any(cmd[:, 6] != cmd[:, 7])
                or np.any(rate[:, 6] != rate[:, 7])
                or np.any(direction * rate[:, 6:] < 0)):
            return self._stop(k, 'inconsistent_jaw_command')
        a, b = np.sign(direction[:, 0])
        for i in (0, 1):
            if moving[i] and np.max(np.abs(q[i, :6] - self._origin[i])) > .002:
                self._moved[i] = True
            # Monitor every open approach, including the quiet interval
            # before closing. Intentional jaw closure is excluded.
            if (i == 0 and self.phase == 'approach' and a == 0) or (
                    i == 1 and self.phase in ('approach', 'pick', 'present') and b == 0):
                if (np.max(np.abs(v[i, 6:])) > .010
                        or np.max(np.abs(q[i, 6:] - cmd[i, 6:])) > .0002):
                    return self._stop(k, 'open_jaw_disturbed_during_descent', arm=self.arms[i])

        if self.phase == 'approach':
            if a > 0 or b or moving[1]:
                return self._stop(k, 'unexpected_approach_command')
            if a < 0:
                if moving[0] or not self._moved[0]:
                    return self._stop(k, 'pick_not_positioned')
                self.phase = 'pick'
        elif self.phase == 'pick':
            if a > 0 or b or moving[1] or (a and moving[0]):
                return self._stop(k, 'unexpected_pick_command')
            if moving[0]:
                if self._confirm(k, 'lift', 50, (0,)):
                    return self.reason
                self.phase = 'present'
        elif self.phase == 'present':
            if a or b > 0:
                return self._stop(k, 'giver_release_unconfirmed' if a > 0 else 'unexpected_handoff_command')
            if b < 0:
                if moving.any() or not self._moved[1]:
                    return self._stop(k, 'receiver_not_positioned')
                self.phase = 'receive'
        elif self.phase == 'receive':
            if a < 0 or b > 0 or moving.any() or (a and b):
                return self._stop(k, 'unexpected_transfer_command')
            if a > 0:
                if self._confirm(k, 'giver_release', 40, (0, 1)):
                    return self.reason
                self.phase = 'carry'
                self._origin = q[:, :6].copy()
                self._moved = [False, False]
        elif self.phase == 'carry':
            if a < 0 or b < 0 or (a and moving.any()):
                return self._stop(k, 'unexpected_carry_command')
            if moving.any() or b > 0:
                if np.max(np.abs(q[0, 6:] - self.open_gap)) > .0002:
                    return self._stop(k, 'giver_not_open')
            if b > 0:
                if moving.any() or not self._moved[1]:
                    return self._stop(k, 'receiver_not_positioned_for_release')
                if self._confirm(k, 'receiver_release', 40, (1,)):
                    return self.reason
                self.phase = 'release'
        else:
            if a or b < 0 or (b and moving.any()):
                return self._stop(k, 'unexpected_retreat_command')
            if moving.any() and np.max(np.abs(q[1, 6:] - self.open_gap)) > .0002:
                return self._stop(k, 'receiver_not_open')
        if self.phase in ('present', 'receive'):
            if self._carrying(k, 0, q, load):
                return self.reason
        elif self.phase == 'carry':
            if self._carrying(k, 1, q, load):
                return self.reason
        self._history.append(tuple(x.copy() for x in batch))
        return ''
