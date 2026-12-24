"""Damped least-squares image-error P controller with bounded joint rates."""
import numpy as np


class IBVSController:
    def __init__(self, gain=0.8, damping=10.0, max_qdot=0.03, tolerance_px=5.0):
        self.gain = float(gain)
        self.damping = float(damping)
        self.max_qdot = float(max_qdot)
        self.tolerance_px = float(tolerance_px)
        if self.damping <= 0 or self.max_qdot <= 0 or self.gain <= 0:
            raise ValueError('Gain, damping and max_qdot must be positive')

    def compute(self, measured, target, jacobian):
        measured = np.asarray(measured, dtype=float).reshape(4)
        target = np.asarray(target, dtype=float).reshape(4)
        J = np.asarray(jacobian, dtype=float).reshape(4, 6)
        if not all(np.isfinite(a).all() for a in (measured, target, J)):
            return np.zeros(6), float('inf'), False
        error = target - measured
        norm = float(np.linalg.norm(error))
        if norm <= self.tolerance_px:
            return np.zeros(6), norm, True
        # J^T (J J^T + lambda^2 I)^-1 e; avoids unstable pseudoinverse.
        command = self.gain * J.T @ np.linalg.solve(
            J @ J.T + self.damping ** 2 * np.eye(4), error)
        peak = np.max(np.abs(command))
        if peak > self.max_qdot:
            command *= self.max_qdot / peak
        return command, norm, False
