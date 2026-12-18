## I need to elaborate on which metrics to use in evaluation of the model
- I will use 24 episodes for evaluation.
- 24 is composed of three settings:
    - 1~8 (episode idx = 101~108) : same four positions (a,b,c,d) as training but darker conditions (gain = 10 vs. trainining gain = 18-20)
    - 9~16 (episode idx = 109~116) : different four positions (e,f,g,h) from traing but the same brightness conditions (gain = 18)
    - 17~24 (episode idx = 117~124) : different four positions (e,f,g,h) and darker conditions (gain = 10)
- So, I wanna check the performance for 12 sub settings including two samples per setting in addition to holistic score.

## Metrics
### 1. Overall joint angle reconstruction error
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at all time steps.

### 2. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`

### 3. Overall end-effector (EE) pose error
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at all time steps.
- need UR5e forward kinematics.
    - use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 4. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle  at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`
- need UR5e FK : use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 5. (Optional) Wrench (Force/Torque) Prediction and Error
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using wrench error at all time steps.

### 6. (Optional) Wrench (Force/Torque) Prediction and Error at hitting frame
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at 0.5 seconds before and after hitting.
- Peak value difference from the hitting timing

### What I need.
- `workspace/datasets/lerobots/image_frame_index.csv` : Hitting frame index list.
- `workspace/src/act_pkg/act_pkg/robot/ur5e_fk.py` : UR5e FK

## Referential Implementations or Files required to revise

### `/workspace/datasets/raw/image_frame_index.csv`
- You can extract data using episode index to obtain the target file `data.csv` and hitting_frame_index for hitting-frame data
- `/workspace/datasets/raw/episode_{idx_episode:6d}` for example if idx_episode=101 >> `episode_000101`
```csv
idx_episode,hit_time,hit_frame_index
101,14.899768023,848
102,15.173245449,864
103,14.686184811,820
104,14.546492990,813
105,14.633750632,829
106,14.732687390,822
107,14.400227272,803
108,14.449599987,824
109,14.933569085,854
110,14.700291355,836
111,14.817095864,826
112,15.100527154,874
113,14.650573543,854
114,14.733411580,847
115,15.184141131,878
116,14.817429873,846
117,14.983955516,844
118,14.765743869,834
119,14.982453330,846
120,15.133329960,874
121,15.200127506,849
122,15.100376105,854
123,14.783670366,820
124,14.766725580,850
```

### `workspace/src/act_pkg/act_pkg/robot/ur5e_fk.py`
```python
# -*- coding: utf-8 -*-
"""
UR5e
Python rewrite of URCustom forward kinematics and Jacobian.
This is written to preserve the logic and semantics of the provided C++ code
as closely as possible for use inside a ROS2 Python simulator node.
"""

import math
import numpy as np


def rotation_matrix_to_rotation_vector(R: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix to a rotation vector using axis-angle.
    """
    trace_val = np.trace(R)
    cos_theta = (trace_val - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = math.acos(cos_theta)

    if theta < 1.0e-12:
        return np.zeros(3, dtype=float)

    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1.0e-12:
        # Fallback for near-pi cases.
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        if np.linalg.norm(axis) < 1.0e-12:
            return np.zeros(3, dtype=float)
        axis = axis / (np.linalg.norm(axis) + 1.0e-12)
        return axis * theta

    axis = np.array([
        (R[2, 1] - R[1, 2]) / (2.0 * sin_theta),
        (R[0, 2] - R[2, 0]) / (2.0 * sin_theta),
        (R[1, 0] - R[0, 1]) / (2.0 * sin_theta),
    ], dtype=float)

    return axis * theta


def rotvec_to_quaternion_wxyz(rotvec: np.ndarray) -> np.ndarray:
    """
    Convert rotation vector to quaternion in w,x,y,z order.
    """
    angle = np.linalg.norm(rotvec)
    if angle < 1.0e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    axis = rotvec / angle
    half = angle / 2.0
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


class URCustom:
    """
    Python equivalent of the provided C++ URCustom class.
    The pose outputs use the same 6D representation:
        [x, y, z, rx, ry, rz]
    where [rx, ry, rz] is the rotation vector.
    """

    def __init__(self, trans=None, rot=None):
        self.pi = math.pi

        # World-to-base transform copied from the C++ code.
        self._T_world_to_base = np.array([
            [9.99994375e-01, 3.25034125e-03, -1.40389050e-04, -2.63213750e-06],
            [-3.24975125e-03, 9.99986875e-01, 3.89701625e-03, -2.52396375e-03],
            [1.52909712e-04, -3.89673125e-03, 9.99992250e-01, 8.73835250e-04],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        # DH parameters from the C++ code.
		#UR5e.
        self.alpha1 = self.pi / 2.0
        self.alpha2 = 0.0
        self.alpha3 = 0.0
        self.alpha4 = self.pi / 2.0
        self.alpha5 = -self.pi / 2.0
        self.alpha6 = 0.0

        self.a1 = 0.0
        self.a2 = -0.4250
        self.a3 = -0.3922
        self.a4 = 0.0
        self.a5 = 0.0
        self.a6 = 0.0

        self.d1 = 0.1625
        self.d2 = 0.0
        self.d3 = 0.0
        self.d4 = 0.1333
        self.d5 = 0.0997
        self.d6 = 0.0996

        # Jacobian damping settings copied from C++.
        self._det_compensate = 2.0e-2
        self._det_min = 1.8e-2
        self._K_det = 0.1

        # Transform caches.
        self.T01 = np.eye(4)
        self.T12 = np.eye(4)
        self.T23 = np.eye(4)
        self.T34 = np.eye(4)
        self.T45 = np.eye(4)
        self.T56 = np.eye(4)

        self.T02 = np.eye(4)
        self.T03 = np.eye(4)
        self.T04 = np.eye(4)
        self.T05 = np.eye(4)
        self.T06 = np.eye(4)

        self.JA = np.zeros((3, 6), dtype=float)

        self.pose1 = np.zeros(6, dtype=float)
        self.pose2 = np.zeros(6, dtype=float)
        self.pose3 = np.zeros(6, dtype=float)
        self.pose4 = np.zeros(6, dtype=float)
        self.pose5 = np.zeros(6, dtype=float)
        self.pose6 = np.zeros(6, dtype=float)

        self.J = np.zeros((6, 6), dtype=float)

    def mat01(self, theta1: float):
        c1 = math.cos(theta1)
        s1 = math.sin(theta1)

        T = np.array([
            [c1, 0.0, s1, 0.0],
            [s1, 0.0, -c1, 0.0],
            [0.0, 1.0, 0.0, self.d1],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        self.T01 = self._T_world_to_base @ T

    def mat12(self, theta2: float):
        c2 = math.cos(theta2)
        s2 = math.sin(theta2)

        self.T12 = np.array([
            [c2, -s2, 0.0, self.a2 * c2],
            [s2, c2, 0.0, self.a2 * s2],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat23(self, theta3: float):
        c3 = math.cos(theta3)
        s3 = math.sin(theta3)

        self.T23 = np.array([
            [c3, -s3, 0.0, self.a3 * c3],
            [s3, c3, 0.0, self.a3 * s3],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat34(self, theta4: float):
        c4 = math.cos(theta4)
        s4 = math.sin(theta4)

        self.T34 = np.array([
            [c4, 0.0, s4, 0.0],
            [s4, 0.0, -c4, 0.0],
            [0.0, 1.0, 0.0, self.d4],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat45(self, theta5: float):
        c5 = math.cos(theta5)
        s5 = math.sin(theta5)

        self.T45 = np.array([
            [c5, 0.0, -s5, 0.0],
            [s5, 0.0, c5, 0.0],
            [0.0, -1.0, 0.0, self.d5],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat56(self, theta6: float):
        c6 = math.cos(theta6)
        s6 = math.sin(theta6)

        self.T56 = np.array([
            [c6, -s6, 0.0, 0.0],
            [s6, c6, 0.0, 0.0],
            [0.0, 0.0, 1.0, self.d6],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat(self, joints: np.ndarray):
        theta1, theta2, theta3, theta4, theta5, theta6 = joints.tolist()
        self.mat01(theta1)
        self.mat12(theta2)
        self.mat23(theta3)
        self.mat34(theta4)
        self.mat45(theta5)
        self.mat56(theta6)

    def _pose_from_T(self, T: np.ndarray) -> np.ndarray:
        R = T[:3, :3]
        rotvec = rotation_matrix_to_rotation_vector(R)
        pose = np.zeros(6, dtype=float)
        pose[:3] = T[:3, 3]
        pose[3:] = rotvec
        return pose

    def cal_pose1(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.pose1 = self._pose_from_T(self.T01)

    def cal_pose2(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T02 = self.T01 @ self.T12
        self.pose2 = self._pose_from_T(self.T02)

    def cal_pose3(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T03 = self.T01 @ self.T12 @ self.T23
        self.pose3 = self._pose_from_T(self.T03)

    def cal_pose4(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T04 = self.T01 @ self.T12 @ self.T23 @ self.T34
        self.pose4 = self._pose_from_T(self.T04)

    def cal_pose5(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T05 = self.T01 @ self.T12 @ self.T23 @ self.T34 @ self.T45
        self.pose5 = self._pose_from_T(self.T05)

    def cal_pose6(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T06 = self.T01 @ self.T12 @ self.T23 @ self.T34 @ self.T45 @ self.T56
        self.pose6 = self._pose_from_T(self.T06)

    def cal_pose_all(self, joints: np.ndarray):
        self.mat(joints)
        self.cal_pose1(joints, False)
        self.cal_pose2(joints, False)
        self.cal_pose3(joints, False)
        self.cal_pose4(joints, False)
        self.cal_pose5(joints, False)
        self.cal_pose6(joints, False)

    def selectT(self, idx: int) -> np.ndarray:
        if idx <= 0:
            return self._T_world_to_base
        if idx == 1:
            return self.T01
        if idx == 2:
            return self.T02
        if idx == 3:
            return self.T03
        if idx == 4:
            return self.T04
        if idx == 5:
            return self.T05
        if idx == 6:
            return self.T06
        return np.eye(4)

    def cal_jacobian_column(self, col: int) -> np.ndarray:
        if col < 1 or col > 6:
            raise ValueError("col must be in [1,6]")

        T_i_1 = self.selectT(col - 1)
        o_i_1 = T_i_1[:3, 3]
        o_eef = self.T06[:3, 3]
        r = o_eef - o_i_1
        z = self.JA[:, col - 1]
        Jv = np.cross(z, r)

        J_col = np.zeros(6, dtype=float)
        J_col[:3] = Jv
        J_col[3:] = z
        return J_col

    def cal_jacobian(self, joints: np.ndarray):
        self.cal_pose_all(joints)

        for i in range(6):
            T = self.selectT(i)
            self.JA[:, i] = T[:3, 2]

        self.J = np.zeros((6, 6), dtype=float)
        for j in range(6):
            self.J[:, j] = self.cal_jacobian_column(j + 1)

    def make_partial_jacobian(self, joints: np.ndarray, i0: int, ie: int) -> np.ndarray:
        self.cal_pose_all(joints)

        T_list_in_i0 = []
        T_i0 = self.selectT(i0)
        T_i0_inv = np.linalg.inv(T_i0)

        for i in range(i0, ie + 1):
            T_list_in_i0.append(T_i0_inv @ self.selectT(i))

        J_return = np.zeros((6, ie - i0), dtype=float)
        index_ee = ie - i0

        for i in range(1, len(T_list_in_i0)):
            T_i_1 = T_list_in_i0[i - 1]
            T_ee = T_list_in_i0[index_ee]

            o_i_1 = T_i_1[:3, 3]
            o_eef = T_ee[:3, 3]
            r = o_eef - o_i_1
            z = T_i_1[:3, 2]

            Jv = np.cross(z, r)
            J_col = np.zeros(6, dtype=float)
            J_col[:3] = Jv
            J_col[3:] = z
            J_return[:, i - 1] = J_col

        return J_return

    def determinant(self, j: np.ndarray) -> float:
        jtj = j.T @ j
        det = math.sqrt(max(np.linalg.det(jtj), 0.0))
        return det

    def compute_velocity(self, joints_robot: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        J = self.make_partial_jacobian(joints_robot, 0, 6)
        return J @ qdot

    def funcC(self, c: float, n_joint: int) -> float:
        factor = float(n_joint) / 6.0
        threshold_max = self._det_compensate ** factor
        threshold_min = self._det_min ** factor

        if threshold_min <= c <= threshold_max:
            return self._K_det * math.cos((self.pi / 2.0) * ((c - threshold_min) / (threshold_max - threshold_min)))
        if c < threshold_min:
            return self._K_det
        return 0.0

    def inv_jacobian(self, J: np.ndarray) -> np.ndarray:
        rows = J.shape[0]
        n_joint = J.shape[1]

        JT = J.T
        JtJ = JT @ J

        det_val = np.linalg.det(JtJ)
        det_val = max(det_val, 0.0)
        c = math.sqrt(det_val)

        lambda_base = self.funcC(c, n_joint)
        det_compensate = self._det_compensate ** (n_joint / 6.0)

        if c > det_compensate:
            return np.linalg.pinv(J)

        lam = lambda_base
        A = JtJ + lam * np.eye(n_joint)
        A_inv = np.linalg.pinv(A)
        return A_inv @ JT

    def compute_pose7(self, joints: np.ndarray) -> np.ndarray:
        """
        Return [x, y, z, qw, qx, qy, qz] from pose6.
        """
        self.cal_pose_all(joints)
        pose6 = self.pose6.copy()
        q = rotvec_to_quaternion_wxyz(pose6[3:])
        pose7 = np.zeros(7, dtype=float)
        pose7[:3] = pose6[:3]
        pose7[3:] = q
        return pose7
```
- how to use it
```python
from act_pkg.robot.ur5e_fk import URCustom
ur_model = URCustom()
# UR joint angle.
q_robot  = np.array(
            [0.0, -0.314, -self.PI / 2.0, -0.48, self.PI / 2.0, 0.0],
            dtype=float)
# (x,y,z,qw,qx,qy,qz)
robot_pose7 = self.ur_model.compute_pose7(self.q_robot)
```

### `/src/act_pkg/act_pkg/evaluate_act.py`
```python
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import finite_difference, load_yaml, lowpass_zero_phase, write_json
from .splits import select_episode_directories, validate_disjoint_splits

DOF = 6
JOINT_LABELS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def six_vector(value: Any, name: str, *, positive: bool = True) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (DOF,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must contain six finite values")
    if positive and np.any(vector <= 0.0):
        raise ValueError(f"{name} must contain six positive values")
    return vector


def resolve_validation_dataset(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Use dataset.yaml validation split; fall back to evaluate_act.yaml."""
    evaluation_dataset = dict(require(config, "dataset", "root"))
    dataset_path = config_path.with_name("dataset.yaml")
    if not dataset_path.is_file():
        root = Path(require(evaluation_dataset, "root", "dataset")).expanduser().resolve()
        return {
            "repo_id": str(require(evaluation_dataset, "repo_id", "dataset")),
            "root": root,
            "raw_root": Path(require(evaluation_dataset, "raw_root", "dataset")),
            "fps": float(require(evaluation_dataset, "fps", "dataset")),
            "raw_episodes": [],
            "source": str(config_path),
        }

    dataset_document = load_yaml(dataset_path)
    dataset_config = require(dataset_document, "dataset", str(dataset_path))
    splits = require(dataset_config, "splits", "dataset")
    validate_disjoint_splits(splits)
    validation = require(splits, "validation", "dataset.splits")
    raw_root = Path(require(dataset_config, "raw_root", "dataset")).expanduser().resolve()
    raw_episodes = select_episode_directories(
        raw_root,
        str(dataset_config.get("episode_glob", "episode_*")),
        require(validation, "ranges", "dataset.splits.validation"),
    )
    return {
        "repo_id": str(require(validation, "repo_id", "dataset.splits.validation")),
        "root": Path(
            require(validation, "output_root", "dataset.splits.validation")
        ).expanduser().resolve(),
        "raw_root": raw_root,
        "fps": float(require(dataset_config, "fps", "dataset")),
        "raw_episodes": raw_episodes,
        "ranges": validation["ranges"],
        "source": str(dataset_path),
    }


def validate_lerobot_dataset_root(root: Path) -> None:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"Validation LeRobot dataset is missing {info_path}. "
            "Convert the validation split first with: "
            "act_runner convert --config /workspace/src/act_pkg/config/dataset.yaml "
            "--split validation"
        )


def read_raw_episode(episode_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    csv_path = episode_dir / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 3:
        raise ValueError(f"Episode needs at least three rows: {episode_dir}")
    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    positions = np.asarray(
        [[float(row[f"q_robot_{joint}"]) for joint in range(DOF)] for row in rows],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(times)) or np.any(~np.isfinite(positions)):
        raise ValueError(f"Non-finite data in {episode_dir}")
    if abs(times[0]) > 1e-6 or np.any(np.diff(times) <= 0.0):
        raise ValueError(f"Invalid elapsed times in {episode_dir}")
    return times, positions


def style_axis(axis: plt.Axes, ylabel: str, *, xlabel: str | None = None) -> None:
    axis.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    if xlabel is not None:
        axis.set_xlabel(xlabel, fontsize=16, fontweight="bold")
    axis.tick_params(axis="both", which="major", labelsize=13, width=1.5, length=6)
    axis.tick_params(axis="both", which="minor", labelsize=11, width=1.2, length=3)
    for tick_label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        tick_label.set_fontweight("bold")
    for spine in axis.spines.values():
        spine.set_linewidth(1.5)
    axis.grid(True, alpha=0.3, linewidth=1.0)


def save_joint_figure(
    times: np.ndarray,
    primary: np.ndarray,
    output_path: Path,
    title: str,
    ylabel: str,
    *,
    secondary: np.ndarray | None = None,
    primary_label: str = "Ground truth",
    secondary_label: str = "Reconstructed",
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    axes_flat = axes.ravel()
    for joint, axis in enumerate(axes_flat):
        axis.plot(
            times,
            primary[:, joint],
            linewidth=2.2,
            label=primary_label,
        )
        if secondary is not None:
            axis.plot(
                times,
                secondary[:, joint],
                linewidth=2.0,
                linestyle="--",
                label=secondary_label,
            )
        axis.set_title(JOINT_LABELS[joint], fontsize=16, fontweight="bold")
        style_axis(
            axis,
            ylabel,
            xlabel="Elapsed time [s]" if joint >= 4 else None,
        )
        if joint == 0:
            legend = axis.legend(fontsize=13, frameon=True)
            for text in legend.get_texts():
                text.set_fontweight("bold")
    figure.suptitle(title, fontsize=20, fontweight="bold")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def integrate_velocity(
    initial_position: np.ndarray,
    velocity: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    if velocity.shape != (len(times), DOF):
        raise ValueError(
            f"Velocity shape {velocity.shape} does not match ({len(times)}, {DOF})"
        )
    reconstructed = np.empty_like(velocity, dtype=np.float64)
    reconstructed[0] = initial_position
    delta_time = np.diff(times)
    # Trapezoidal integration reduces the phase error relative to forward Euler.
    increments = 0.5 * (velocity[:-1] + velocity[1:]) * delta_time[:, None]
    reconstructed[1:] = initial_position + np.cumsum(increments, axis=0)
    return reconstructed


def plot_episode_reconstruction(
    episode_dir: Path,
    output_dir: Path,
    predicted_velocity: np.ndarray,
    lowpass_hz: float,
    limits: np.ndarray,
) -> dict[str, Any]:
    times, ground_truth_position = read_raw_episode(episode_dir)
    if len(predicted_velocity) != len(times):
        raise ValueError(
            f"Prediction/frame mismatch for {episode_dir.name}: "
            f"{len(predicted_velocity)} predictions versus {len(times)} raw frames"
        )

    measured_hz = float(1.0 / np.median(np.diff(times)))
    raw_ground_truth_velocity = finite_difference(ground_truth_position, times)
    ground_truth_velocity = lowpass_zero_phase(
        raw_ground_truth_velocity, lowpass_hz, measured_hz
    )
    clipped_predicted_velocity = np.clip(predicted_velocity, -limits, limits)
    reconstructed_position = integrate_velocity(
        ground_truth_position[0], clipped_predicted_velocity, times
    )
    reconstruction_error = reconstructed_position - ground_truth_position

    ground_truth_acceleration = finite_difference(ground_truth_velocity, times)
    predicted_acceleration = finite_difference(clipped_predicted_velocity, times)

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / episode_dir.name
    paths = {
        "joint_angles": prefix.with_name(f"{episode_dir.name}_01_joint_angles.png"),
        "joint_angle_error": prefix.with_name(
            f"{episode_dir.name}_02_joint_angle_error.png"
        ),
        "joint_velocity": prefix.with_name(f"{episode_dir.name}_03_joint_velocity.png"),
        "joint_acceleration": prefix.with_name(
            f"{episode_dir.name}_04_joint_acceleration.png"
        ),
    }

    save_joint_figure(
        times,
        ground_truth_position,
        paths["joint_angles"],
        f"Joint-angle reconstruction: {episode_dir.name}",
        "Joint angle [rad]",
        secondary=reconstructed_position,
    )
    save_joint_figure(
        times,
        reconstruction_error,
        paths["joint_angle_error"],
        f"Joint-angle reconstruction error: {episode_dir.name}",
        "Error [rad]",
        primary_label="Reconstructed - ground truth",
    )
    save_joint_figure(
        times,
        ground_truth_velocity,
        paths["joint_velocity"],
        f"Joint velocity: {episode_dir.name}",
        "Joint velocity [rad/s]",
        secondary=clipped_predicted_velocity,
        secondary_label="ACT prediction",
    )
    save_joint_figure(
        times,
        ground_truth_acceleration,
        paths["joint_acceleration"],
        f"Joint acceleration: {episode_dir.name}",
        "Joint acceleration [rad/s²]",
        secondary=predicted_acceleration,
        secondary_label="ACT-derived",
    )

    return {
        "episode": episode_dir.name,
        "frames": int(len(times)),
        "measured_fps": measured_hz,
        "maximum_gap_sec": float(np.max(np.diff(times))),
        "figures": {name: str(path) for name, path in paths.items()},
        "joint_angle_rmse": np.sqrt(
            np.mean(reconstruction_error ** 2, axis=0)
        ).tolist(),
        "joint_angle_max_abs_error": np.max(
            np.abs(reconstruction_error), axis=0
        ).tolist(),
        "velocity_rmse": np.sqrt(
            np.mean(
                (clipped_predicted_velocity - ground_truth_velocity) ** 2,
                axis=0,
            )
        ).tolist(),
        "acceleration_rmse": np.sqrt(
            np.mean(
                (predicted_acceleration - ground_truth_acceleration) ** 2,
                axis=0,
            )
        ).tolist(),
        "predicted_velocity_clipped_fraction": np.mean(
            np.abs(predicted_velocity) > limits, axis=0
        ).tolist(),
    }


def checkpoint_has_weights(path: Path) -> bool:
    return path.is_dir() and any((path / name).is_file() for name in MODEL_FILENAMES)


def resolve_checkpoint(path: Path) -> Path:
    candidate = path.expanduser().resolve()
    if checkpoint_has_weights(candidate):
        return candidate

    # Accept a checkpoint directory containing pretrained_model.
    nested = candidate / "pretrained_model"
    if checkpoint_has_weights(nested):
        return nested

    raise FileNotFoundError(
        f"No loadable policy weights found under {candidate}. Expected one of "
        f"{MODEL_FILENAMES}, possibly inside pretrained_model/."
    )


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def episode_index_array(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value).reshape(-1).astype(np.int64)


@torch.inference_mode()
def evaluate(config_path: str) -> None:
    path = Path(config_path).expanduser().resolve()
    config = load_yaml(path)
    eval_config = require(config, "evaluation", "root")
    dataset_config = resolve_validation_dataset(path, config)
    validate_lerobot_dataset_root(dataset_config["root"])

    device = torch.device(str(eval_config.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested, but CUDA is unavailable")

    velocity_limits = six_vector(
        require(eval_config, "maximum_joint_velocity", "evaluation"),
        "evaluation.maximum_joint_velocity",
    )
    acceleration_limits = six_vector(
        require(eval_config, "maximum_joint_acceleration", "evaluation"),
        "evaluation.maximum_joint_acceleration",
    )
    uncertainty_limits = six_vector(
        require(eval_config, "uncertainty_stop_threshold", "evaluation"),
        "evaluation.uncertainty_stop_threshold",
    )

    reconstruction_config = require(eval_config, "reconstruction", "evaluation")
    reconstruction_limits = six_vector(
        require(reconstruction_config, "action_abs_limits", "evaluation.reconstruction"),
        "evaluation.reconstruction.action_abs_limits",
    )
    plot_directory = Path(
        require(reconstruction_config, "plot_directory", "evaluation.reconstruction")
    ).expanduser().resolve()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy

    # The converted validation dataset contains validation episodes only.
    # Evaluate every frame; do not re-filter by raw episode number or by a
    # train-dataset episode_index.
    dataset = LeRobotDataset(
        dataset_config["repo_id"],
        root=dataset_config["root"],
    )
    if len(dataset) == 0:
        raise ValueError("Validation dataset contains no frames")

    loader = DataLoader(
        dataset,
        batch_size=int(eval_config.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(eval_config.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    checkpoint_paths = [
        resolve_checkpoint(Path(value))
        for value in require(eval_config, "checkpoints", "evaluation")
    ]
    if not checkpoint_paths:
        raise ValueError("evaluation.checkpoints must not be empty")

    from .optflow import resolve_image_processing
    image_method, _ = resolve_image_processing(load_yaml(dataset_config["source"])["dataset"])
    expected = {"observation.images.left", "observation.images.right"}
    if image_method == "dis":
        expected |= {"observation.images.left_flow", "observation.images.right_flow"}
    policies = []
    for checkpoint in checkpoint_paths:
        policy = ACTPolicy.from_pretrained(checkpoint)
        if set(policy.config.image_features) != expected:
            raise ValueError("Checkpoint image features do not match evaluation dataset mode")
        policy.eval().to(device)
        policies.append(policy)

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    latency_by_model: list[list[float]] = [[] for _ in policies]
    episode_ids: list[int] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        target = batch["action"]
        model_predictions = []

        for model_index, policy in enumerate(policies):
            policy.reset()
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = policy.select_action(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_by_model[model_index].append(
                (time.perf_counter() - started) * 1000.0
            )
            model_predictions.append(prediction)

        stacked = torch.stack(model_predictions)
        mean_prediction = stacked.mean(dim=0)
        std_prediction = (
            stacked.std(dim=0, unbiased=True)
            if len(policies) > 1
            else torch.zeros_like(mean_prediction)
        )
        predictions.append(mean_prediction.cpu().numpy())
        uncertainties.append(std_prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
        episode_ids.extend(episode_index_array(batch["episode_index"]).tolist())

    predicted = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    uncertainty = np.concatenate(uncertainties, axis=0)
    error = predicted - target

    acceleration_rows = []
    episode_ids_array = np.asarray(episode_ids)
    for episode_index in sorted(set(episode_ids)):
        episode_prediction = predicted[episode_ids_array == episode_index]
        if len(episode_prediction) > 1:
            acceleration_rows.append(
                np.diff(episode_prediction, axis=0) * dataset_config["fps"]
            )
    acceleration = (
        np.concatenate(acceleration_rows, axis=0)
        if acceleration_rows
        else np.empty((0, DOF), dtype=np.float64)
    )

    # Match each validation LeRobot episode index to the raw validation episode
    # selected from dataset.yaml. Conversion preserves this sorted order.
    raw_episodes = dataset_config["raw_episodes"]
    internal_episode_indices = sorted(set(episode_ids))
    if len(raw_episodes) != len(internal_episode_indices):
        raise ValueError(
            "Validation episode mapping mismatch: "
            f"{len(raw_episodes)} raw episodes versus "
            f"{len(internal_episode_indices)} LeRobot episodes"
        )

    reconstruction_reports = []
    for raw_episode, episode_index in zip(
        raw_episodes, internal_episode_indices, strict=True
    ):
        mask = episode_ids_array == episode_index
        reconstruction_reports.append(
            plot_episode_reconstruction(
                raw_episode,
                plot_directory,
                predicted[mask],
                float(reconstruction_config.get("lowpass_hz", 8.0)),
                reconstruction_limits,
            )
        )

    per_episode_metrics: dict[str, Any] = {}
    for episode_index in sorted(set(episode_ids)):
        mask = episode_ids_array == episode_index
        episode_error = error[mask]
        per_episode_metrics[str(episode_index)] = {
            "frames": int(np.sum(mask)),
            "per_joint_mae": np.mean(np.abs(episode_error), axis=0).tolist(),
            "per_joint_rmse": np.sqrt(
                np.mean(episode_error ** 2, axis=0)
            ).tolist(),
        }

    metrics = {
        "validation_dataset": {
            "repo_id": dataset_config["repo_id"],
            "root": str(dataset_config["root"]),
            "ranges": dataset_config.get("ranges"),
            "configuration_source": dataset_config["source"],
            "frames": int(len(predicted)),
            "episodes": int(len(set(episode_ids))),
        },
        "checkpoints": [str(path) for path in checkpoint_paths],
        "ensemble_size": len(policies),
        "per_joint_mae": np.mean(np.abs(error), axis=0).tolist(),
        "per_joint_rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "maximum_abs_predicted_velocity": np.max(
            np.abs(predicted), axis=0
        ).tolist(),
        "velocity_limit_violation_fraction": np.mean(
            np.abs(predicted) > velocity_limits, axis=0
        ).tolist(),
        "acceleration_limit_violation_fraction": (
            np.mean(np.abs(acceleration) > acceleration_limits, axis=0).tolist()
            if len(acceleration)
            else [0.0] * DOF
        ),
        "mean_inference_latency_ms_per_model": [
            float(np.mean(values)) for values in latency_by_model
        ],
        "mean_ensemble_inference_latency_ms": float(
            sum(np.mean(values) for values in latency_by_model)
        ),
        "per_joint_ensemble_std_mean": np.mean(
            uncertainty, axis=0
        ).tolist(),
        "uncertainty_threshold_exceedance_fraction": np.mean(
            uncertainty > uncertainty_limits, axis=0
        ).tolist(),
        "per_episode": per_episode_metrics,
        "action_reconstruction": reconstruction_reports,
    }

    output_path = Path(require(eval_config, "output", "evaluation")).expanduser().resolve()
    write_json(output_path, metrics)
    print(json.dumps(metrics, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ACT on the converted validation-only LeRobot split."
    )
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args(argv)
    evaluate(arguments.config)


if __name__ == "__main__":
    main()
```

### `/src/act_pkg/act_pkg/runner.py`
```python
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

# Store module names rather than importing every command at process startup.
# Training images intentionally do not contain ROS 2 Python packages such as
# rclpy, cv_bridge, or cam_pkg. Lazy importing allows convert/train/evaluate to
# run there while infer/filter remain available in the ROS runtime image.
COMMAND_MODULES: dict[str, str] = {
    "convert": "act_pkg.dataset_converter",
    "train": "act_pkg.train_act",
    "evaluate": "act_pkg.evaluate_act",
    "infer": "act_pkg.inference_node",
    "filter": "act_pkg.filter_node",
}


def load_handler(command: str) -> Callable[[Sequence[str] | None], None]:
    module_name = COMMAND_MODULES[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # Give a targeted explanation only when the selected runtime command
        # needs ROS dependencies that are absent from the training image.
        if command in {"infer", "filter"} and error.name in {
            "rclpy",
            "cv_bridge",
            "cam_pkg",
            "sensor_msgs",
            "geometry_msgs",
            "std_msgs",
            "std_srvs",
        }:
            raise RuntimeError(
                f"The '{command}' command requires the ROS runtime image; "
                "launch with 'python3 scripts/launch.py runtime -- ...'. "
                f"Missing module: {error.name}"
            ) from error
        raise

    handler = getattr(module, "main", None)
    if not callable(handler):
        raise RuntimeError(f"{module_name} does not expose a callable main()")
    return handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description=(
            "ACT dataset conversion, training, evaluation, ROS inference, "
            "and command filtering."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMAND_MODULES))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    arguments, remaining = parser.parse_known_args(argv)
    load_handler(arguments.command)(list(remaining))


if __name__ == "__main__":
    main()
```

### `/src/act_pkg/config/evaluate_act.yaml`
```yaml
dataset:
  # The evaluator obtains the validation repo_id, root, raw episodes,
  # and FPS from the sibling dataset.yaml.
  repo_id: local/ur5e_batting_ximea_validation
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_validation
  raw_root: /workspace/datasets/raw
  fps: 60


evaluation:
  # For single model
  checkpoints:
    - /workspace/outputs/act/batting_v1/seed_0/checkpoints/last/pretrained_model
  # For ensemble models
  #checkpoints:
  #- /workspace/outputs/act/batting_v1/seed_0/checkpoints/last/pretrained_model
  #- /workspace/outputs/act/batting_v1/seed_1/checkpoints/last/pretrained_model
  #- /workspace/outputs/act/batting_v1/seed_2/checkpoints/last/pretrained_model
  #- /workspace/outputs/act/batting_v1/seed_3/checkpoints/last/pretrained_model
  #- /workspace/outputs/act/batting_v1/seed_4/checkpoints/last/pretrained_model

  device: cuda

  batch_size: 1

  num_workers: 4

  maximum_joint_velocity:
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14

  maximum_joint_acceleration:
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71

  uncertainty_stop_threshold:
    - 0.03
    - 0.03
    - 0.03
    - 0.05
    - 0.05
    - 0.05

  reconstruction:
    lowpass_hz: 10.0 # target action lowpass_hz = 5.0 Hz.

    action_abs_limits:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    plot_directory:
      /workspace/outputs/act/batting_v1/reconstruction_plots

  output:
    /workspace/outputs/act/batting_v1/evaluation.json
```

### `/src/touch_pkg/touch_pkg/step7_config.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .force import ForceTorqueSpec


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML configuration as a mapping.

    The returned dictionary is intentionally not mutated by validation.
    """

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved}")

    with resolved.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)

    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(
            f"Configuration must contain a top-level mapping: {resolved}; "
            f"got {type(value).__name__}"
        )
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric; got {value!r}") from error
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive; got {parsed}")
    return parsed


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got boolean {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer; got {value!r}") from error
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1; got {parsed}")
    return parsed


def build_force_torque_spec(value: Any) -> ForceTorqueSpec:
    """Construct ForceTorqueSpec without requiring a from_mapping method.

    This keeps configuration parsing in config.py and the numerical processing
    implementation in force.py. It is compatible with the fully reimplemented
    dataclass whose public fields are calibration_samples, low_pass_alpha,
    clip_force_newton, and clip_torque_newton_meter.
    """

    force_config = _mapping(value, "force_torque")

    dimension = _positive_int(force_config.get("dimension", 6), "force_torque.dimension")
    if dimension != 6:
        raise ValueError(
            "force_torque.dimension must be 6 for [fx, fy, fz, tx, ty, tz]; "
            f"got {dimension}"
        )

    frame = str(force_config.get("frame", "tool")).strip()
    if not frame:
        raise ValueError("force_torque.frame must be a non-empty string")

    calibration_samples = _positive_int(
        force_config.get("calibration_samples", 10),
        "force_torque.calibration_samples",
    )
    low_pass_alpha = _positive_float(
        force_config.get("low_pass_alpha", 1.0),
        "force_torque.low_pass_alpha",
    )
    if low_pass_alpha > 1.0:
        raise ValueError(
            "force_torque.low_pass_alpha must lie in (0, 1]; "
            f"got {low_pass_alpha}"
        )

    clip_force = _positive_float(
        force_config.get("clip_force_newton", 200.0),
        "force_torque.clip_force_newton",
    )
    clip_torque = _positive_float(
        force_config.get("clip_torque_newton_meter", 20.0),
        "force_torque.clip_torque_newton_meter",
    )

    # The current ForceTorqueSpec intentionally contains only parameters used by
    # preprocessing. dimension and frame remain validated configuration metadata.
    return ForceTorqueSpec(
        calibration_samples=calibration_samples,
        low_pass_alpha=low_pass_alpha,
        clip_force_newton=clip_force,
        clip_torque_newton_meter=clip_torque,
    )


def validate_step7_config(value: dict[str, Any]) -> ForceTorqueSpec:
    """Validate the complete force-conditioned ACT Step 7 contract."""

    phase = value.get("phase")
    step = value.get("step")
    if phase != 4 or step != 7:
        raise ValueError(
            f"Configuration must declare phase: 4 and step: 7; got phase={phase!r}, step={step!r}"
        )

    policy = _mapping(value.get("policy"), "policy")
    if policy.get("type") != "act":
        raise ValueError(
            f"Step 7 supports policy.type: act; got {policy.get('type')!r}"
        )

    dataset = _mapping(value.get("dataset"), "dataset")
    state_features = dataset.get("state_features")
    expected_features = ["observation.q_robot", "observation.ft"]
    if state_features != expected_features:
        raise ValueError(
            "dataset.state_features must be exactly "
            f"{expected_features} in that order; got {state_features!r}"
        )

    output_feature = dataset.get("output_state_feature", "observation.state")
    if output_feature != "observation.state":
        raise ValueError(
            "dataset.output_state_feature must be 'observation.state'; "
            f"got {output_feature!r}"
        )

    prestandardize = dataset.get("prestandardize_force_torque", False)
    if prestandardize is not False:
        raise ValueError(
            "dataset.prestandardize_force_torque must be false because LeRobot ACT "
            "applies MEAN_STD normalization to observation.state"
        )

    normalization_owner = dataset.get("normalization_owner", "lerobot_act")
    if normalization_owner != "lerobot_act":
        raise ValueError(
            "dataset.normalization_owner must be 'lerobot_act'; "
            f"got {normalization_owner!r}"
        )

    return build_force_torque_spec(value.get("force_torque"))

```

### `/src/touch_pkg/touch_pkg/evaluate_force_act.py`
```python
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .step7_config import (
    load_yaml,
    validate_step7_config,
)

EXPECTED_STATE_DIM = 12


def require_mapping(
    value: Any,
    name: str,
) -> dict[str, Any]:
    if not isinstance(
        value,
        dict,
    ):
        raise ValueError(
            f"{name} must be a YAML mapping"
        )

    return value


def validation_root(
    dataset_document: dict[str, Any],
) -> Path:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    output_root = validation.get(
        "output_root"
    )

    if not output_root:
        raise ValueError(
            "dataset.splits.validation."
            "output_root is required"
        )

    return Path(
        output_root
    ).expanduser().resolve()


def validation_ranges(
    dataset_document: dict[str, Any],
) -> list[list[int]]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    ranges = validation.get(
        "ranges"
    )

    if (
        not isinstance(
            ranges,
            list,
        )
        or not ranges
    ):
        raise ValueError(
            "dataset.splits.validation."
            "ranges must be nonempty"
        )

    return ranges


def verify_force_dataset(
    root: Path,
) -> None:
    info_path = (
        root
        / "meta"
        / "info.json"
    )

    if not info_path.is_file():
        raise FileNotFoundError(
            "Force-conditioned validation "
            "dataset is missing: "
            f"{info_path}. Run "
            "`touch_runner convert "
            "--split validation` first."
        )

    info = json.loads(
        info_path.read_text(
            encoding="utf-8"
        )
    )

    features = info.get(
        "features",
        {}
    )

    state_feature = features.get(
        "observation.state",
        {},
    )

    shape = state_feature.get(
        "shape"
    )

    if shape != [
        EXPECTED_STATE_DIM
    ]:
        raise ValueError(
            "Expected force-conditioned "
            "observation.state shape [12], "
            f"but {info_path} reports "
            f"{shape!r}"
        )

    total_episodes = int(
        info.get(
            "total_episodes",
            0,
        )
    )

    if total_episodes < 1:
        raise ValueError(
            "Validation dataset contains "
            "no episodes: "
            f"{root}"
        )


def verify_raw_episode_mapping(
    dataset_document: dict[str, Any],
) -> list[Path]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    raw_root = Path(
        dataset.get(
            "raw_root",
            "",
        )
    ).expanduser().resolve()

    if not raw_root.is_dir():
        raise FileNotFoundError(
            "Raw dataset root is missing: "
            f"{raw_root}"
        )

    ranges = validation_ranges(
        dataset_document
    )

    selected: list[Path] = []

    for episode_dir in sorted(
        raw_root.glob(
            "episode_*"
        )
    ):
        if not episode_dir.is_dir():
            continue

        suffix = (
            episode_dir.name
            .removeprefix(
                "episode_"
            )
        )

        if not suffix.isdigit():
            continue

        episode_number = int(
            suffix
        )

        if any(
            int(first)
            <= episode_number
            <= int(last)
            for first, last
            in ranges
        ):
            selected.append(
                episode_dir
            )

    if not selected:
        raise ValueError(
            "The validation ranges "
            f"{ranges} selected no raw "
            f"episodes under {raw_root}"
        )

    for episode_dir in selected:
        csv_path = (
            episode_dir
            / "data.csv"
        )

        if not csv_path.is_file():
            raise FileNotFoundError(
                csv_path
            )

    return selected


def materialize_evaluation_configs(
    evaluation_path: Path,
    dataset_path: Path,
) -> tuple[
    tempfile.TemporaryDirectory[str],
    Path,
]:
    temporary = (
        tempfile.TemporaryDirectory(
            prefix=(
                "touch_force_evaluation_"
            )
        )
    )

    directory = Path(
        temporary.name
    )

    temporary_evaluation = (
        directory
        / "evaluate_force_act.yaml"
    )

    temporary_dataset = (
        directory
        / "dataset.yaml"
    )

    shutil.copy2(
        evaluation_path,
        temporary_evaluation,
    )

    shutil.copy2(
        dataset_path,
        temporary_dataset,
    )

    return (
        temporary,
        temporary_evaluation,
    )


def main(
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        prog=(
            "touch_runner evaluate"
        ),
        description=(
            "Evaluate force-conditioned "
            "ACT using act_pkg metrics "
            "and reconstruction plots."
        ),
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Force-ACT evaluation YAML"
        ),
    )

    parser.add_argument(
        "--dataset-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/dataset_force_act.yaml"
        ),
        help=(
            "Force dataset split YAML"
        ),
    )

    parser.add_argument(
        "--step7-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/step7_force_act.yaml"
        ),
        help=(
            "Step 7 preprocessing YAML"
        ),
    )

    arguments = parser.parse_args(
        argv
    )

    step7_path = Path(
        arguments.step7_config
    ).expanduser().resolve()

    evaluation_path = Path(
        arguments.config
    ).expanduser().resolve()

    dataset_path = Path(
        arguments.dataset_config
    ).expanduser().resolve()

    for path in (
        step7_path,
        evaluation_path,
        dataset_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    validate_step7_config(
        load_yaml(
            step7_path
        )
    )

    evaluation_document = (
        load_yaml(
            evaluation_path
        )
    )

    dataset_document = (
        load_yaml(
            dataset_path
        )
    )

    force_validation_root = (
        validation_root(
            dataset_document
        )
    )

    verify_force_dataset(
        force_validation_root
    )

    raw_episodes = (
        verify_raw_episode_mapping(
            dataset_document
        )
    )

    evaluation_dataset = (
        require_mapping(
            evaluation_document.get(
                "dataset"
            ),
            "evaluation dataset",
        )
    )

    configured_root = Path(
        evaluation_dataset.get(
            "root",
            "",
        )
    ).expanduser().resolve()

    if (
        configured_root
        != force_validation_root
    ):
        raise ValueError(
            "Evaluation dataset root does "
            "not match validation split: "
            f"{configured_root} != "
            f"{force_validation_root}"
        )

    print(
        "[touch_pkg] Force validation "
        f"dataset: {force_validation_root}"
    )

    print(
        "[touch_pkg] Raw validation "
        "episodes: "
        + ", ".join(
            episode.name
            for episode
            in raw_episodes
        )
    )

    temporary, temporary_config = (
        materialize_evaluation_configs(
            evaluation_path,
            dataset_path,
        )
    )

    from act_pkg.evaluate_act import (
        main as evaluate_act_main,
    )

    try:
        evaluate_act_main(
            [
                "--config",
                str(
                    temporary_config
                ),
            ]
        )
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()
```

### `/src/touch_pkg/touch_pkg/runner.py`
```python
from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

COMMANDS = {
    "validate": "touch_pkg.dataset_validator",
    "prepare": "touch_pkg.prepare_force",
    "convert": "touch_pkg.dataset_converter",
    "train": "touch_pkg.train_force_act",
    "evaluate": "touch_pkg.evaluate_force_act",
    "dream-train": "touch_pkg.train_force_dreaming",
    "infer": "touch_pkg.inference_node",
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner")
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ["--"]:
        remainder = remainder[1:]
    module = importlib.import_module(COMMANDS[args.command])
    entrypoint = getattr(module, "main", None)
    if not callable(entrypoint):
        raise RuntimeError(f"{COMMANDS[args.command]} has no callable main")
    entrypoint(list(remainder))


if __name__ == "__main__":
    main()

```

### `/src/touch_pkg/config/evaluate_force_act.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60

evaluation:
  checkpoints:
    - /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step7_force_act/seed_1/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step7_force_act/seed_2/checkpoints/last/pretrained_model
  device: cuda
  batch_size: 1
  num_workers: 4
  maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  maximum_joint_acceleration: [4.71, 4.71, 4.71, 4.71, 4.71, 4.71]
  uncertainty_stop_threshold: [0.03, 0.03, 0.03, 0.05, 0.05, 0.05]
  reconstruction:
    lowpass_hz: 25.0
    action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
    plot_directory: /workspace/outputs/touch/step7_force_act/reconstruction_plots
  output: /workspace/outputs/touch/step7_force_act/evaluation.json

```

### `/src/touch_pkg/config/evaluate_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60

evaluation:
  checkpoints:
    - /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/seed_0/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_1/checkpoints/050000/pretrained_model
    #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_2/checkpoints/050000/pretrained_model

  device: cuda
  batch_size: 1
  num_workers: 4

  maximum_joint_velocity:
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14

  maximum_joint_acceleration:
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71

  uncertainty_stop_threshold:
    - 0.03
    - 0.03
    - 0.03
    - 0.05
    - 0.05
    - 0.05

  reconstruction:
    lowpass_hz: 20.0

    action_abs_limits:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    plot_directory: /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/evaluation/reconstruction_plots

  output: /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/evaluation/evaluation.json
```