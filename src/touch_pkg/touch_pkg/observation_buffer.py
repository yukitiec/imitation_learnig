from collections import deque

import numpy as np


class ForceObservationBuffer:
    def __init__(self, spec):
        self.s = spec
        self.samples = deque(maxlen=spec.calibration_samples)
        self.bias = None
        self.q = None
        self.ft = None

    def push_ft(self, x, stamp_ns=0):
        x = np.asarray(x, np.float32)
        if x.shape != (6,) or not np.isfinite(x).all():
            return False
        self.ft = x.copy()
        if self.bias is None:
            self.samples.append(x.copy())
            if len(self.samples) == self.s.calibration_samples:
                self.bias = np.mean(np.stack(self.samples), 0).astype(
                    np.float32
                )
        return True

    def push_q_robot(self, x, stamp_ns=0):
        self.q = np.asarray(x, np.float32)
        return self.q.ndim == 1 and np.isfinite(self.q).all()

    def latest(self):
        if self.bias is None or self.q is None or self.ft is None:
            return None
        ft = self.ft - self.bias
        ft[:3] = np.clip(
            ft[:3], -self.s.clip_force_newton, self.s.clip_force_newton
        )
        ft[3:] = np.clip(
            ft[3:],
            -self.s.clip_torque_newton_meter,
            self.s.clip_torque_newton_meter,
        )
        return np.concatenate((self.q, ft)).astype(np.float32)
