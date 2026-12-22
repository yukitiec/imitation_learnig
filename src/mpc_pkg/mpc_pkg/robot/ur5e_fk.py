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