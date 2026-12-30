"""Per-camera recursive least squares for a canonical 4 x 6 IBVS Jacobian.

Excitation rank describes diversity of joint increments, not the rank of the
2 x 6 image Jacobian. Saved per-camera ranks are diagnostic metadata; a
loaded camera is trusted only when its saved evidence meets the thresholds.

Supports optional covariance eigenvalue bounds (``min_covariance``,
``max_covariance``) and random-walk ``process_noise`` so continuous online RLS
tracks configuration-dependent J(q) without covariance freezing or windup.
"""
from pathlib import Path
import numpy as np
import yaml

CAMERAS = ('cam1', 'cam2')
FEATURES = ['cam1_u', 'cam1_v', 'cam2_u', 'cam2_v']
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


class OnlineJacobianEstimator:
    def __init__(
        self,
        forgetting=0.995,
        covariance=100.0,
        min_motion=0.002,
        min_covariance=0.0,
        max_covariance=None,
        process_noise=0.0,
    ):
        self.rho = float(forgetting)
        self.covariance = float(covariance)
        self.min_motion = float(min_motion)
        self.min_covariance = float(min_covariance)
        self.max_covariance = None if max_covariance is None else float(max_covariance)
        self.process_noise = float(process_noise)
        if not (
            0 < self.rho <= 1 and np.isfinite(self.rho)
            and self.covariance > 0 and np.isfinite(self.covariance)
            and self.min_motion >= 0 and np.isfinite(self.min_motion)
            and self.min_covariance >= 0 and np.isfinite(self.min_covariance)
            and self.process_noise >= 0 and np.isfinite(self.process_noise)
            and (
                self.max_covariance is None
                or (
                    np.isfinite(self.max_covariance)
                    and self.max_covariance > 0
                    and self.max_covariance >= self.min_covariance
                )
            )
        ):
            raise ValueError('Invalid RLS settings')
        self.J = np.zeros((4, 6))
        self.P = np.stack([np.eye(6) * self.covariance for _ in CAMERAS])
        self.information = np.zeros((2, 6, 6))
        self.camera_samples = np.zeros(2, dtype=int)
        self.saved_camera_ranks = [0, 0]
        self.loaded_cameras = set()

    @property
    def samples(self):
        return int(self.camera_samples.sum())

    @property
    def live_camera_ranks(self):
        return [int(np.linalg.matrix_rank(matrix, tol=1e-6))
                for matrix in self.information]

    @property
    def camera_ranks(self):
        live = self.live_camera_ranks
        return [max(live[i], self.saved_camera_ranks[i]) for i in range(2)]

    @property
    def rank(self):
        # Backward-compatible aggregate diagnostic; not used for readiness.
        return min(self.camera_ranks)

    def ready(self, cameras, min_samples, min_rank, loaded=False):
        if not cameras or any(cam not in CAMERAS for cam in cameras):
            return False
        for camera in cameras:
            index = CAMERAS.index(camera)
            block = self.J[2 * index:2 * index + 2]
            if not np.isfinite(block).all() or np.linalg.matrix_rank(block) != 2:
                return False
            if self.camera_samples[index] < min_samples or self.camera_ranks[index] < min_rank:
                return False
            if loaded and camera not in self.loaded_cameras:
                # Live calibration can also be used before saving.
                if (self.live_camera_ranks[index] < min_rank
                        or self.camera_samples[index] < min_samples):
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
        for index, enabled in enumerate(mask):
            observation = ds[2 * index:2 * index + 2]
            if not enabled or not np.isfinite(observation).all():
                continue
            p = self.P[index] @ dq
            denominator = self.rho + dq @ p
            if not np.isfinite(denominator) or denominator <= 1e-12:
                continue
            gain = p / denominator
            block = self.J[2 * index:2 * index + 2]
            self.J[2 * index:2 * index + 2] = block + np.outer(observation - block @ dq, gain)

            covariance = (self.P[index] - np.outer(gain, p)) / self.rho
            covariance = 0.5 * (covariance + covariance.T)
            if self.process_noise > 0.0:
                covariance = covariance + self.process_noise * np.eye(6)
            if self.min_covariance > 0.0 or self.max_covariance is not None:
                eigvals, eigvecs = np.linalg.eigh(covariance)
                upper = np.inf if self.max_covariance is None else self.max_covariance
                eigvals = np.clip(eigvals, self.min_covariance, upper)
                covariance = (eigvecs * eigvals) @ eigvecs.T
                covariance = 0.5 * (covariance + covariance.T)

            self.P[index] = covariance
            self.information[index] += np.outer(dq, dq)
            self.camera_samples[index] += 1
            changed = True
        return changed

    def save_yaml(self, path, metadata=None):
        path = Path(path)
        document = {
            'schema': 'ibvs_jacobian_v1', 'feature_order': FEATURES,
            'joint_order': JOINTS, 'units': 'pixel_per_radian',
            'jacobian': self.J.tolist(), 'samples': self.samples,
            'camera_samples': self.camera_samples.tolist(),
            'camera_ranks': self.camera_ranks, 'excitation_rank': self.rank,
            'metadata': metadata or {},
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
                document.get('units') != 'pixel_per_radian')):
            raise ValueError('Incompatible calibration schema, feature order or units')
        matrix = np.asarray(document['jacobian'], dtype=float)
        counts = np.asarray(document.get('camera_samples', [0, 0]), dtype=float)
        ranks = np.asarray(document.get('camera_ranks', [0, 0]), dtype=float)
        if matrix.shape != (4, 6) or not np.isfinite(matrix).all():
            raise ValueError('Invalid Jacobian')
        if (counts.shape != (2,) or ranks.shape != (2,)
                or not np.isfinite(counts).all() or not np.isfinite(ranks).all()
                or np.any(counts < 0) or np.any(ranks < 0) or np.any(ranks > 6)
                or np.any(counts != np.floor(counts))
                or np.any(ranks != np.floor(ranks))):
            raise ValueError('Invalid camera calibration metadata')
        valid = {camera for i, camera in enumerate(CAMERAS)
                 if counts[i] > 0 and ranks[i] > 0
                 and np.linalg.matrix_rank(matrix[2 * i:2 * i + 2]) == 2}
        self.J = matrix.copy()
        self.camera_samples = counts.astype(int)
        self.saved_camera_ranks = ranks.astype(int).tolist()
        self.loaded_cameras = valid
        return document