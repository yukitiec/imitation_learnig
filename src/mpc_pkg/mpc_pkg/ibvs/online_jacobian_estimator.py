"""Time-aligned image/joint secant Jacobian with forgetting-factor RLS."""
import numpy as np


class OnlineJacobianEstimator:
    def __init__(self, forgetting=0.995, covariance=100.0, min_motion=0.002):
        self.rho = float(forgetting)
        if not 0 < self.rho <= 1:
            raise ValueError('forgetting must be in (0,1]')
        self.P = np.eye(6) * float(covariance)
        self.J = np.zeros((4, 6))
        self.min_motion = float(min_motion)
        self.samples = 0
        self.information = np.zeros((6, 6))

    def update(self, dq, ds):
        dq = np.asarray(dq, dtype=float).reshape(6)
        ds = np.asarray(ds, dtype=float).reshape(4)
        if not np.isfinite(dq).all() or not np.isfinite(ds).all():
            return False
        if np.linalg.norm(dq) < self.min_motion:
            return False
        p = self.P @ dq
        denom = self.rho + dq @ p
        if denom <= 1e-12:
            return False
        gain = p / denom
        self.J += np.outer(ds - self.J @ dq, gain)
        self.P = (self.P - np.outer(gain, dq) @ self.P) / self.rho
        self.P = (self.P + self.P.T) / 2
        self.information += np.outer(dq, dq)
        self.samples += 1
        return True

    @property
    def rank(self):
        return int(np.linalg.matrix_rank(self.information, tol=1e-6))

    def save_yaml(self, path, metadata=None):
        """Save a calibrated 4x6 estimate, preserving row/column conventions."""
        from pathlib import Path
        import yaml
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {
            'schema': 'ibvs_jacobian_v1',
            'feature_order': ['cam1_u', 'cam1_v', 'cam2_u', 'cam2_v'],
            'joint_order': ['shoulder_pan_joint', 'shoulder_lift_joint',
                            'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
            'units': 'pixel_per_radian',
            'jacobian': self.J.tolist(),
            'samples': int(self.samples),
            'excitation_rank': self.rank,
            'metadata': metadata or {},
        }
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(yaml.safe_dump(document, sort_keys=False))
        temporary.replace(path)

    def load_yaml(self, path):
        """Reject incompatible, malformed, or nonfinite stored matrices."""
        from pathlib import Path
        import yaml
        doc = yaml.safe_load(Path(path).read_text())
        if doc.get('schema') != 'ibvs_jacobian_v1' or doc.get('units') != 'pixel_per_radian':
            raise ValueError('Unsupported Jacobian calibration schema or units')
        if doc.get('feature_order') != ['cam1_u', 'cam1_v', 'cam2_u', 'cam2_v']:
            raise ValueError('Incompatible feature ordering')
        if doc.get('joint_order') != ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']:
            raise ValueError('Incompatible joint ordering')
        matrix = np.asarray(doc['jacobian'], dtype=float)
        if matrix.shape != (4, 6) or not np.isfinite(matrix).all():
            raise ValueError('Jacobian must be finite 4x6')
        if np.linalg.matrix_rank(matrix) < 4:
            raise ValueError('Saved Jacobian has insufficient row rank')
        self.J = matrix.copy()
        self.samples = max(int(doc.get('samples', 0)), 0)
        return doc
