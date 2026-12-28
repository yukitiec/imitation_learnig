"""Independent camera RLS with canonical four-feature storage and validated YAML."""
from pathlib import Path
import numpy as np
import yaml

CAMERAS = ('cam1', 'cam2')
FEATURES = ['cam1_u', 'cam1_v', 'cam2_u', 'cam2_v']
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

class OnlineJacobianEstimator:
    def __init__(self, forgetting=0.995, covariance=100.0, min_motion=0.002):
        self.rho = float(forgetting)
        self.covariance = float(covariance)
        self.min_motion = float(min_motion)
        if not (0 < self.rho <= 1 and np.isfinite(self.rho)
                and self.covariance > 0 and np.isfinite(self.covariance)
                and self.min_motion >= 0 and np.isfinite(self.min_motion)):
            raise ValueError('Invalid RLS settings')
        self.J = np.zeros((4, 6))
        self.P = np.repeat((np.eye(6) * self.covariance)[None], 2, axis=0)
        self.information = np.zeros((2, 6, 6))
        self.camera_samples = np.zeros(2, dtype=int)
        self.saved_camera_ranks = [0, 0]
        self.loaded_cameras = set()

    @property
    def samples(self):
        return int(self.camera_samples.sum())

    @property
    def camera_ranks(self):
        live = [int(np.linalg.matrix_rank(matrix, tol=1e-6))
                for matrix in self.information]
        return [max(live[i], self.saved_camera_ranks[i]) for i in range(2)]

    @property
    def rank(self):
        # Diagnostic only: do not use for per-camera readiness.
        return min(self.camera_ranks)

    def ready(self, cameras, min_samples, min_rank, loaded=False):
        if not cameras or any(cam not in CAMERAS for cam in cameras):
            return False
        for cam in cameras:
            i = CAMERAS.index(cam)
            block = self.J[2*i:2*i+2]
            if not np.isfinite(block).all() or np.linalg.matrix_rank(block) != 2:
                return False
            if loaded and cam in self.loaded_cameras:
                continue
            if self.camera_samples[i] < min_samples or self.camera_ranks[i] < min_rank:
                return False
        return True

    def update(self, dq, ds, camera_mask=None):
        dq = np.asarray(dq, dtype=float)
        ds = np.asarray(ds, dtype=float)
        mask = (True, True) if camera_mask is None else tuple(camera_mask)
        if dq.shape != (6,) or ds.shape != (4,) or len(mask) != 2:
            return False
        if not np.isfinite(dq).all() or np.linalg.norm(dq) < self.min_motion:
            return False
        changed = False
        for i, enabled in enumerate(mask):
            y = ds[2*i:2*i+2]
            if not enabled or not np.isfinite(y).all():
                continue
            p = self.P[i] @ dq
            denominator = self.rho + dq @ p
            if not np.isfinite(denominator) or denominator <= 1e-12:
                continue
            gain = p / denominator
            block = self.J[2*i:2*i+2]
            self.J[2*i:2*i+2] = block + np.outer(y - block @ dq, gain)
            covariance = (self.P[i] - np.outer(gain, p)) / self.rho
            self.P[i] = (covariance + covariance.T) / 2
            self.information[i] += np.outer(dq, dq)
            self.camera_samples[i] += 1
            changed = True
        return changed

    def save_yaml(self, path, metadata=None):
        path = Path(path)
        document = {
            'schema': 'ibvs_jacobian_v1', 'feature_order': FEATURES,
            'joint_order': JOINTS, 'units': 'pixel_per_radian',
            'jacobian': self.J.tolist(), 'samples': self.samples,
            'camera_samples': self.camera_samples.tolist(),
            'camera_ranks': self.camera_ranks,
            'excitation_rank': self.rank, 'metadata': metadata or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(yaml.safe_dump(document, sort_keys=False))
        temporary.replace(path)

    def load_yaml(self, path):
        document = yaml.safe_load(Path(path).read_text())
        if not isinstance(document, dict) or any((
            document.get('schema') != 'ibvs_jacobian_v1',
            document.get('feature_order') != FEATURES,
            document.get('joint_order') != JOINTS,
            document.get('units') != 'pixel_per_radian',
        )):
            raise ValueError('Incompatible calibration schema, feature order or units')
        matrix = np.asarray(document['jacobian'], dtype=float)
        counts = np.asarray(document.get('camera_samples', [0, 0]))
        ranks = np.asarray(document.get('camera_ranks', [0, 0]))
        if matrix.shape != (4, 6) or not np.isfinite(matrix).all():
            raise ValueError('Invalid Jacobian')
        if (counts.shape != (2,) or ranks.shape != (2,)
                or not np.isfinite(counts).all() or not np.isfinite(ranks).all()
                or np.any(counts < 0) or np.any(ranks < 0)
                or np.any(counts != np.floor(counts))
                or np.any(ranks != np.floor(ranks)) or np.any(ranks > 6)):
            raise ValueError('Invalid per-camera calibration metadata')
        valid = {cam for i, cam in enumerate(CAMERAS)
                 if counts[i] > 0 and ranks[i] > 0
                 and np.linalg.matrix_rank(matrix[2*i:2*i+2]) == 2}
        # Commit only after every field has been validated.
        self.J = matrix.copy()
        self.camera_samples = counts.astype(int)
        self.saved_camera_ranks = ranks.astype(int).tolist()
        self.loaded_cameras = valid
        return document
