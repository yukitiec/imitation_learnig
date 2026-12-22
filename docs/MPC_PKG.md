# MPC Package
- model predictive control based local controller
- MPC is implemented based on [CASADi](https://web.casadi.org/docs/)
	- Specifically, acados is fast for optimal control problem.
	- [This] (https://gitingest.com/proxima-technology/casadi_mpc_nyuumon/tree/master) is useful to understand how to implement CASADi-compatible files.
	- Pinocchio is also recommended, but I guess pinocchio is compatible with ROS1, so I will not use this.
		- This is why I use my custom UR5e driver.
	- CASADi requires us to implement in a symbolic style.
	- Proper formatting is necessary for objectives, variables, constraints formulation, as well as transition function.
- MPC is mainly formulated as tracking global path while complying with robot kinematic specifications and safe set.

## Quick Run
```bash
## Launch Docker Image 
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

## Only render
export MUJOCO_GL=osmesa && python3 -m mpc_pkg.step2_tracking \
  --config /workspace/src/mpc_pkg/config/mpc_step2.yaml \
  --output /workspace/outputs/mpc_step2 \
  --render-only

## Run offline tracking experiment under MuJoCo env.
export MUJOCO_GL=osmesa && python3 -m mpc_pkg.step2_tracking \
  --config /workspace/src/mpc_pkg/config/mpc_step2.yaml \
  --output /workspace/outputs/mpc_step2 \
  --seconds 24 \
  --video
```

## Problem Formulation
- Global path is obtained from imitation learning
- ACT (`act_pkg`, `touch_pkg`), Diffusion Policy (`diffusion_pkg`), Flow Matching (`flow_pkg`)
	- current action chunk will be the global path (=`n_action_steps`)
- safety : consider self-collision and collision avoidance from static obstacle
	- implemented in `mpc_pkg/mpc_pkg/safety/*`
	- check [here](UR5e_Runtime_Collision_Checker.md)
- local planner is implemented by the following two methods according to yaml file `mpc_pkg/config/mpc.yaml`:
	- (First start with this) : If `mode_controller : imitation `
		- simple joint angular velocity-based transition.
		- imitation learning output actions of joint angular velocity. so initial action would be based on action chunk from deep learning model.
	- (Last imlementation) : If `mode_controller : ibvs`
		- I will later implement [Image-Based Visual Servo](https://ieeexplore.ieee.org/document/4650615/) to match the racket Center of Mass (CoM) to the ball CoM.
		- In this case, I will add the image based distance from racket CoM to ball CoM for two cameras.

## Procedure to implement this in runtime docker
1. Update `~/imitation_ws/docker/Dockerfile.runtime`
	- include `mujoco` to run `mpc_pkg/mpc_pkg/safety/*`
	- include CASADi-related libraries to implement CASADi-based MPC controller.
	- Please carefully check the version compatibility with the current `Dockerfile.runtime`
2. Simple tracking performance implementation in MuJoco environment using `mpc_pkg/mpc_pkg/safety/model/ur5e_with_racket.model` and `mpc_pkg/mpc_pkg/safety/model/assets/*` for rendering.
	- referential trajectory is rectangle pose tracking from z=-0.1 to z=0.70 with x=(-0.2,0.2), y=(0.0,0.0.0). quaternion is 0.1 radian away from the inital pose.
	- record self-collision-based distance and distance from the wall.
		- safety measures are implemented as simple distance-based cost and hard minimum distance constraint.
	- joint transition.
	- MPC computation time.
	- robot EE pose tracking error.
	- render the simulation and make a video in .mp4 format.
3. Real-world transfer.
4. Add `mode_controller : ibvs`
	-  based on [this paper](https://ieeexplore.ieee.org/document/4650615)
	- object tracking and robot racket tracking
		- template matching / Background Subtraction (BGS) / Optical flow
	- online jacobian estimation from robot joint angular velocity to velocity in camera image pixel.
		- match the racket CoM ball CoM.
5. Integrate `mode_controller : ibvs` into MPC framework and real-world deployment
	- at this stage, global path is constant joint velocity from the output of ibvs controller.
	- main purpose is avoid self-collision and collision with external obstacles.
6. Add `mode_controller : imitation_ibvs`
	- global path is based on imitation learning model-based global path.
	- also need to consider the deviation in image pixel-based deviation from IBVS controller.
	- safety constraint.
7. Real-world deployment of `mode_controller : imitation_ibvs`



## Cost function
- **tracking error** : robot EE pose error (3D position + orientation)
	- 3D position error ($w_{\mathrm{pos}}$ : weight for position): $w_{\mathrm{pos}} \cdot \left|\bm{p}_{\mathrm{ref}}-\bm{p}_{\mathrm{mpc}}\right|^{2}$
	- orientation error ($w_{\mathrm{ori}}$ : weight for orientation): $w_{\mathrm{ori}} \cdot \left|2 \mathrm{arccos}\left(\left|\bm{q}_{\mathrm{ref}}\cdot\bm{q}_{\mathrm{mpc}}\right|\right)\right|^{2}$
- **action regularization** : action = joint angular velocity ($\bm{u} = \dot{q} \in \mathbb{R}^{6}$).
	- reduce the magnitude ($w_{u}$ : weight for velocity): $w_{u} \cdot \left|\bm{u}\right|^{2}$
	- reduce the magnitude ($w_{a}$ : weight for acceleration): $w_{a} \cdot \left|\bm{u}(k)-\bm{u}(k-1)\right|^{2}$
- **minimum distance-based cost function** : based on control barrier function or simple safe separation boundary.
	- minimum distance collision checker is implemented in `mpc_pkg/mpc_pkg/safety/*`
	- control barrier function in MPC can be based on [this paper](https://link.springer.com/article/10.1007/s10846-024-02202-3)
	- this can be constraint or included in cost function
		- if this is included in cost function.
		- CBF-based formulation as in [here](https://link.springer.com/article/10.1007/s10846-024-02202-3) 
		- or simply  ($w_{\mathrm{safety}}$ : weight for acceleration): $0 if left(\left(d_{\min}-\mathrm{d}_{\max}right) \leq 0 \right) w_{\mathrm{safety}} \cdot \frac{1.0}{\left|clip(d_{\min}-\mathrm{d}_{\max},0)\right|^{2}}$
			-  $\mathrm{d}_{\max}(=0.03 m)$ : threshold to turn on safe boundary.
			- Control barrier functio : check the section 4.2 and 5.2.2 of [this paper](https://link.springer.com/article/10.1007/s10846-024-02202-3)

## Constraint 
- **robot specifications**
	- joint angle limitations:
```yaml
predictive_horizon : 3 # 0.03 sec.
control_rate_hz: 100.0
maximum_joint : [6.28, 6.28, 6.28, 6.28, 6.28, 6.28]
maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
maximum_joint_acceleration: [4.71, 4.71, 4.71, 4.71, 4.71, 4.71]
```
- **safety constraint** :  if not included in cost function. $d_{\min}>0.01$ m.

## Variables
- **action**
	- robot joint velocity : $\dot{\bm{q}} \in \mathbb{R}^{6}$
- **state**
	- robot joint angle : $\bm{q} \in \mathbb{R}^{6}$
	- robot referential joint angle : $\bm{q}_{\mathrm{ref}} \in \mathbb{R}^{6}$
		- computed from referential joint angle velocity $\dot{\bm{q}}_{\mathrm{ref}} \in \mathbb{R}^{6}$
	- robot EE pose		: $\bm{p}_{\mathrm{EE}} \in \mathbb{R}^{3}$, $\bm{\mathrm{quat}}_{\mathrm{EE}} \in \mathbb{R}^{4}$
	- obstacle (wall; optional state if necessary) : $z=0.0, 1.3$ m.
	- robot jacobian : $J_{\mathrm{robot}} \in \mathbb{R}^{6 \times 6}$
- **function**
	- robot forward kinematics	: `cal_pose_all(self, joints: np.ndarray)` in `/mpc_pkg/mpc_pkg/robot/ur5e_fk.py`
	- robot jacobian 			: `cal_jacobian(self, joints: np.ndarray)` in `/mpc_pkg/mpc_pkg/robot/ur5e_fk.py`

## Reference

### `mpc_pkg/mpc_pkg/robot/ur5e_fk.py`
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

### `mpc_pkg/mpc_pkg/safety/runtime_collision_checker.py`
```python
"""Low-overhead static collision query for UR5e + racket.

Uses the existing offline CollisionChecker geometry model, but skips TCP pose
serialization and returns only the safety-critical metrics. This is a *query*
engine, not a certified real-time safety controller.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
import mujoco
from .collision import CollisionChecker

@dataclass(frozen=True)
class CollisionResult:
    safe: bool
    label: int
    environment_clearance: float
    self_distance: float
    obstacle_distance: float
    lower_clearance: float
    upper_clearance: float
    closest_self_pair: tuple[int,int]
    closest_obstacle_pair: tuple[int,int]
    elapsed_ns: int
    fk_ns: int
    environment_ns: int
    self_ns: int
    obstacle_ns: int

class RuntimeCollisionChecker:
    """One instance per thread. Robot/MjData are mutable and not thread-safe."""
    def __init__(self, robot, cfg):
        self.robot=robot
        self.offline=CollisionChecker(robot,cfg)
        self.model=robot.model
        self.data=robot.data
        self.margin=self.offline.margin
        self.obstacle_margin=float(cfg.get('runtime_collision',{}).get('obstacle_margin_m',self.margin))
        if not np.isfinite(self.obstacle_margin) or self.obstacle_margin<0:
            raise ValueError('obstacle_margin_m must be finite and >=0')
        # Only explicitly named obstacle geoms; never silently classify world geoms
        # as obstacles (e.g. lights, ground plane, non-collision decorations).
        names=cfg.get('runtime_collision',{}).get('obstacle_geom_names',[])
        if not isinstance(names,list) or any(not isinstance(x,str) for x in names):
            raise ValueError('obstacle_geom_names must be a list of strings')
        self.obstacle_ids=[]
        for name in names:
            gid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,name)
            if gid<0:raise ValueError(f'Obstacle geom not found: {name}')
            if gid in self.offline.geomids:raise ValueError(f'Obstacle {name} is part of the robot collision set')
            if int(self.model.geom_type[gid])==int(mujoco.mjtGeom.mjGEOM_PLANE):
                raise ValueError('Use z_min/z_max for horizontal planes; explicit plane obstacle not supported')
            self.obstacle_ids.append(gid)
        self.obstacle_pairs=[(g,o) for g in self.offline.geomids for o in self.obstacle_ids]
        self.fromto=np.zeros(6,dtype=np.float64)
        self.cutoff=max(self.offline.cutoff,self.obstacle_margin+0.001)

    def check(self,q,profile=False):
        """Compute full static distances; label bits 1,2,4,8.

        Obstacle bit 8 is additional to offline labels. An absent obstacle list
        means no external obstacle is evaluated (only the two Z boundaries).
        """
        t0=perf_counter_ns()
        self.robot.set_q(q)  # includes mj_forward
        t1=perf_counter_ns()
        lower_z=np.inf;upper_z=-np.inf
        for gid in self.offline.geomids:
            a,b=self.offline._z_extent(gid)
            lower_z=min(lower_z,a);upper_z=max(upper_z,b)
        lower=lower_z-self.offline.zmin
        upper=self.offline.zmax-upper_z
        env=min(lower,upper)
        t2=perf_counter_ns()
        self_distance=np.inf;self_pair=(-1,-1)
        for a,b in self.offline.pairs:
            d=self.offline._distance(a,b)
            if d<self_distance:self_distance,self_pair=d,(a,b)
        t3=perf_counter_ns()
        obstacle_distance=np.inf;obstacle_pair=(-1,-1)
        for a,b in self.obstacle_pairs:
            d=float(mujoco.mj_geomDistance(self.model,self.data,a,b,self.cutoff,self.fromto))
            if np.isnan(d):raise RuntimeError(f'NaN obstacle distance for {a},{b}')
            if d<obstacle_distance:obstacle_distance,obstacle_pair=d,(a,b)
        t4=perf_counter_ns()
        label=(1 if lower<0 else 0)|(2 if upper<0 else 0)|\
              (4 if self_distance<self.margin else 0)|\
              (8 if obstacle_distance<self.obstacle_margin else 0)
        return CollisionResult(label==0,label,env,self_distance,obstacle_distance,
            lower,upper,self_pair,obstacle_pair,t4-t0,t1-t0,t2-t1,t3-t2,t4-t3)
```

### `mpc_pkg/mpc_pkg/safety/collision.py`
```python
"""UR5e static safety: geometry-to-horizontal-plane clearance and self-distance.

For a horizontal plane, min/max world Z of a convex geom gives exact plane
clearance. Mesh support is evaluated over compiled MuJoCo mesh vertices.
"""
from __future__ import annotations
import numpy as np
import mujoco

class CollisionChecker:
    def __init__(self, robot, cfg):
        self.robot, self.model, self.data = robot, robot.model, robot.data
        c, e = cfg['collision'], cfg['environment']
        self.margin = float(c.get('minimum_separation_m', 0.01))
        self.zmin, self.zmax = float(e['z_min']), float(e['z_max'])
        self.cutoff = float(c.get('distance_cutoff_m', 10.0))
        if not np.isfinite([self.margin,self.zmin,self.zmax,self.cutoff]).all():
            raise ValueError('Safety parameters must be finite')
        if self.margin < 0 or self.zmin >= self.zmax or self.cutoff <= self.margin:
            raise ValueError('Require margin>=0, z_min<z_max, distance_cutoff>margin')
        m = self.model
        # Collision geoms only: avoid counting visual-only racket copies.
        self.geomids = [i for i in range(m.ngeom)
                        if int(m.geom_bodyid[i]) != 0 and
                        (int(m.geom_contype[i]) != 0 or int(m.geom_conaffinity[i]) != 0)]
        if not self.geomids:
            raise ValueError('No collision geoms in model')
        self.pairs = []
        for index, a in enumerate(self.geomids):
            ba = int(m.geom_bodyid[a])
            for b in self.geomids[index+1:]:
                bb = int(m.geom_bodyid[b])
                if ba == bb or int(m.body_parentid[ba]) == bb or int(m.body_parentid[bb]) == ba:
                    continue
                # Explicit bitmask compatibility. Parent-child exclusions are intentional.
                if not ((int(m.geom_contype[a]) & int(m.geom_conaffinity[b])) or
                        (int(m.geom_contype[b]) & int(m.geom_conaffinity[a]))):
                    continue
                self.pairs.append((a,b))
        self.fromto = np.zeros(6, dtype=np.float64)
        self._mesh_vertices = {}
        for gid in self.geomids:
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                start = int(m.mesh_vertadr[mid]); count = int(m.mesh_vertnum[mid])
                if count < 1: raise ValueError(f'Mesh geom {gid} has no vertices')
                # Compiled mesh_vert coordinates are in the compiled mesh geom frame.
                self._mesh_vertices[gid] = np.array(m.mesh_vert[start:start+count],copy=True)
        self._supported = {
            int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_BOX),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID), int(mujoco.mjtGeom.mjGEOM_MESH),
        }
        for gid in self.geomids:
            if int(m.geom_type[gid]) not in self._supported:
                raise NotImplementedError(f'Unsupported collision geom {gid}: {m.geom_type[gid]}')

    def _z_extent(self, gid):
        """Exact min/max world Z for the compiled convex geom representation."""
        m,d = self.model,self.data
        typ = int(m.geom_type[gid]); size = m.geom_size[gid]
        z = float(d.geom_xpos[gid,2]); R = d.geom_xmat[gid].reshape(3,3)
        row = R[2,:]
        if typ == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent = float(size[0])
        elif typ == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent = float(size[0] + abs(row[2])*size[1])
        elif typ == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            extent = float(size[1]*abs(row[2]) + size[0]*np.hypot(row[0],row[1]))
        elif typ == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = float(np.dot(np.abs(row),size[:3]))
        elif typ == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            extent = float(np.linalg.norm(row*size[:3]))
        elif typ == int(mujoco.mjtGeom.mjGEOM_MESH):
            # No bounding sphere: project each compiled vertex onto world Z.
            # For nonconvex meshes this is still exact for vertical extrema.
            local_z = self._mesh_vertices[gid] @ row
            return z + float(np.min(local_z)), z + float(np.max(local_z))
        else:
            raise NotImplementedError(f'Unsupported geom type: {typ}')
        return z-extent, z+extent

    def _distance(self, a, b):
        d = float(mujoco.mj_geomDistance(self.model,self.data,int(a),int(b),
                                         self.cutoff,self.fromto))
        if np.isnan(d): raise RuntimeError(f'NaN geom distance for {a},{b}')
        # MuJoCo versions may return a large sentinel for pairs outside cutoff.
        # This is safely above the minimum separation threshold.
        return d

    def evaluate(self, q):
        self.robot.set_q(q)
        low,high = np.inf,-np.inf
        for gid in self.geomids:
            a,b = self._z_extent(gid)
            low = min(low,a); high = max(high,b)
        lower = low-self.zmin
        upper = self.zmax-high
        envdist = min(lower,upper)
        dself,pair = np.inf,(-1,-1)
        for a,b in self.pairs:
            dist = self._distance(a,b)
            if dist < dself:
                dself,pair = dist,(a,b)
        self_bad = dself < self.margin
        label = (1 if lower<0 else 0) | (2 if upper<0 else 0) | (4 if self_bad else 0)
        return {'safe': label==0, 'label':label,
                'environment_clearance':envdist,
                'lower_clearance':lower,'upper_clearance':upper,
                'self_distance':dself,'pair':pair,
                'tcp':self.robot.pose(),
                'tip':self.data.site_xpos[self.robot.tip].copy(),
                'bottom':self.data.site_xpos[self.robot.bottom].copy()}
```

### `mpc_pkg/mpc_pkg/safety/model.py`
```python
"""Load the pre-augmented UR5e MJCF and expose FK and joint bounds.

The racket is defined exactly once in ur5e_with_racket.xml. This module never
modifies the MJCF or adds collision geoms. All positions are in meters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
EXPECTED_SITES = {
    "racket_attachment": np.array([0.0, 0.0, 0.0]),
    "racket_tip": np.array([0.0, 0.215, 0.050]),
    "racket_bottom": np.array([0.0, -0.045, 0.050]),
}


def build_model(xml_path: str | Path, stl_path: Optional[str | Path] = None,
                use_stl: bool = False) -> mujoco.MjModel:
    """Load a complete MJCF with a racket already attached to the TCP.

    `use_stl` does not dynamically inject an STL. If enabled, the XML must
    already contain a visual mesh geom named `racket_stl_visual`.
    """
    path = Path(xml_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"UR5e racket MJCF not found: {path}")
    if use_stl and stl_path is not None and not Path(stl_path).expanduser().is_file():
        raise FileNotFoundError(f"Racket STL not found: {stl_path}")
    model = mujoco.MjModel.from_xml_path(str(path))
    required_bodies = ("wrist_3_link", "racket")
    required_sites = ("attachment_site", *EXPECTED_SITES)
    for name in required_bodies:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
            raise ValueError(f"MJCF is missing body '{name}'")
    for name in required_sites:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) < 0:
            raise ValueError(f"MJCF is missing site '{name}'")
    if use_stl and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                     "racket_stl_visual") < 0:
        raise ValueError("use_stl_visual=true, but racket_stl_visual is not enabled in MJCF")
    return model


class Robot:
    """Six-joint UR5e with fixed racket geometry defined in its MJCF."""

    def __init__(self, cfg: dict):
        settings = cfg["robot"]
        self.model = build_model(
            settings["xml_path"],
            settings.get("stl_path"),
            bool(settings.get("use_stl_visual", False)),
        )
        self.data = mujoco.MjData(self.model)
        self.joints = tuple(settings.get("joint_names", JOINTS))
        if len(self.joints) != 6 or len(set(self.joints)) != 6:
            raise ValueError("joint_names must contain six distinct UR5e joints")
        self.jids = []
        for name in self.joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' is missing from MJCF")
            if self.model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Joint '{name}' must be a hinge")
            self.jids.append(jid)
        self.qadr = np.asarray([self.model.jnt_qposadr[i] for i in self.jids], dtype=int)
        self.dadr = np.asarray([self.model.jnt_dofadr[i] for i in self.jids], dtype=int)

        fallback = np.asarray(settings.get("unlimited_joint_bounds", [-2*np.pi, 2*np.pi]), dtype=float)
        if fallback.shape != (2,) or not np.isfinite(fallback).all() or fallback[0] >= fallback[1]:
            raise ValueError("unlimited_joint_bounds must be a finite increasing pair")
        bounds = np.tile(fallback, (6, 1))
        for k, jid in enumerate(self.jids):
            if self.model.jnt_limited[jid]:
                bounds[k] = self.model.jnt_range[jid]
        self.lower, self.upper = bounds[:, 0].copy(), bounds[:, 1].copy()
        if np.any(self.lower >= self.upper):
            raise ValueError("Invalid UR5e joint limits")

        self.tcp = self.model.site("attachment_site").id
        self.attachment = self.model.site("racket_attachment").id
        self.tip = self.model.site("racket_tip").id
        self.bottom = self.model.site("racket_bottom").id
        self.racket_body = self.model.body("racket").id
        self.set_q(np.clip(np.zeros(6), self.lower, self.upper))
        self.validate_attachment()

    def set_q(self, q: Sequence[float]) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("q must be a finite six-element vector")
        if np.any(q < self.lower - 1e-8) or np.any(q > self.upper + 1e-8):
            raise ValueError("Joint configuration exceeds the configured limits")
        self.data.qpos[self.qadr] = q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def pose(self, site: Optional[int] = None) -> np.ndarray:
        """World pose [x,y,z,rotation-vector XYZ] of a site."""
        sid = self.tcp if site is None else int(site)
        rotation = Rotation.from_matrix(self.data.site_xmat[sid].reshape(3, 3))
        return np.r_[self.data.site_xpos[sid].copy(), rotation.as_rotvec()]

    def transform(self, site: int) -> np.ndarray:
        """4x4 homogeneous world-from-site transformation."""
        sid = int(site)
        matrix = np.eye(4)
        matrix[:3, :3] = self.data.site_xmat[sid].reshape(3, 3)
        matrix[:3, 3] = self.data.site_xpos[sid]
        return matrix

    def validate_attachment(self, atol: float = 1e-6) -> None:
        """Verify all three reference sites against the actual TCP frame."""
        world_tcp = self.transform(self.tcp)
        inv_tcp = np.linalg.inv(world_tcp)
        for name, expected in EXPECTED_SITES.items():
            sid = self.model.site(name).id
            tcp_to_site = inv_tcp @ self.transform(sid)
            if not np.allclose(tcp_to_site[:3, 3], expected, atol=atol, rtol=0):
                raise ValueError(
                    f"{name} TCP translation mismatch: got {tcp_to_site[:3, 3]}, "
                    f"expected {expected}"
                )
            if not np.allclose(tcp_to_site[:3, :3], np.eye(3), atol=atol, rtol=0):
                raise ValueError(f"{name} orientation differs from TCP orientation")
```
### `mpc_pkg/mpc_pkg/safety/benchmark_runtime.py`
```python
"""Reproducible offline latency benchmark of the runtime query path."""
from __future__ import annotations
import argparse,csv,json,platform
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import yaml
from scipy.stats import qmc
from .model import Robot
from .runtime_collision import RuntimeCollisionChecker


def stats_ms(values):
    a=np.asarray(values,dtype=np.float64)/1e6
    if not len(a):raise ValueError('No timing samples')
    return {'p1_ms':float(np.percentile(a,1)),
            'mean_ms':float(np.mean(a)),
            'median_ms':float(np.median(a)),
            'q3_ms':float(np.percentile(a,75)),
            'p99_ms':float(np.percentile(a,99)),
            'max_ms':float(np.max(a)),
            'min_ms':float(np.min(a))}

def run_benchmark(cfg,output,source=None,n=2048,warmup=100,seed=42,repeat=1):
    if n<1 or warmup<0 or repeat<1:raise ValueError('Invalid benchmark sizes')
    robot=Robot(cfg)
    checker=RuntimeCollisionChecker(robot,cfg)
    if source:
        with np.load(source,allow_pickle=False) as f:qs=np.asarray(f['q'],dtype=float)
        if qs.ndim!=2 or qs.shape[1]!=6 or not len(qs):raise ValueError('NPZ q must be (N,6)')
        if not np.isfinite(qs).all():raise ValueError('Nonfinite q')
        qs=qs[np.arange(n)%len(qs)]
        sample_source=str(source)
    else:
        sampler=qmc.Sobol(d=6,scramble=True,seed=seed)
        qs=qmc.scale(sampler.random(n),robot.lower,robot.upper)
        sample_source='scrambled_sobol'
    # Warm-up uses same distribution and does not enter reported timings.
    for i in range(warmup):checker.check(qs[i%len(qs)])
    records=[]
    for r in range(repeat):
        for i,q in enumerate(qs):
            result=checker.check(q)
            records.append({'repeat':r,'sample':i,'label':result.label,
                'safe':int(result.safe),'elapsed_ns':result.elapsed_ns,
                'fk_ns':result.fk_ns,'environment_ns':result.environment_ns,
                'self_ns':result.self_ns,'obstacle_ns':result.obstacle_ns,
                'environment_clearance_m':result.environment_clearance,
                'self_distance_m':result.self_distance,
                'obstacle_distance_m':result.obstacle_distance})
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    with (out/'runtime_latency_samples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    summary={
        'n_queries':len(records),'warmup_queries':warmup,'repeat':repeat,
        'sample_source':sample_source,'seed':seed,
        'robot_collision_geoms':len(checker.offline.geomids),
        'self_pairs':len(checker.offline.pairs),
        'obstacle_pairs':len(checker.obstacle_pairs),
        'safe_queries':sum(x['safe'] for x in records),
        'dangerous_queries':sum(not x['safe'] for x in records),
        'timings':{name:stats_ms([x[name] for x in records]) for name in
                   ('elapsed_ns','fk_ns','environment_ns','self_ns','obstacle_ns')},
        'system':{'platform':platform.platform(),'python':platform.python_version()},
        'interpretation':'Python sequential static-query latency, not hard real-time worst-case execution time.'}
    (out/'runtime_latency_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(description='Benchmark UR5e runtime collision queries')
    p.add_argument('--config',required=True)
    p.add_argument('--output',default='/gello/outputs/offline_safety/runtime_benchmark')
    p.add_argument('--npz',default=None)
    p.add_argument('--samples',type=int,default=2048)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    with open(a.config) as f:cfg=yaml.safe_load(f)
    summary=run_benchmark(cfg,a.output,a.npz,a.samples,a.warmup,a.seed,a.repeat)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
```

### `mpc_pkg/mpc_pkg/package.xml`
```xml
<?xml version="1.0"?>
<package format="3">
  <name>mpc_pkg</name>
  <version>0.1.0</version>
  <description>Conditional flow-matching policy for UR5e</description>
  <maintainer email="maintainer@example.com">Workspace maintainer</maintainer>
  <license>BSD-3-Clause</license>
  <buildtool_depend>ament_python</buildtool_depend>
  <exec_depend>rclpy</exec_depend>
  <exec_depend>std_msgs</exec_depend>
  <exec_depend>std_srvs</exec_depend>
  <exec_depend>act_pkg</exec_depend>
  <exec_depend>touch_pkg</exec_depend>
  <exec_depend>diffusion_pkg</exec_depend>
  <exec_depend>flow_pkg</exec_depend>
  <exec_depend>cam_pkg</exec_depend>
  <export><build_type>ament_python</build_type></export>
</package>
```

### `mpc_pkg/mpc_pkg/pyproject.toml`
```text
[build-system]
requires = [
    "setuptools>=71,<80",
    "wheel",
]
build-backend = "setuptools.build_meta"
```

### `mpc_pkg/mpc_pkg/setup.cfg`
```config
[develop]
script_dir=$base/lib/mpc_pkg

[install]
install_scripts=$base/lib/mpc_pkg
```

### `mpc_pkg/mpc_pkg/setup.py`
```python
"""ROS 2 package setup for the MPC-based safe controller including Image-based Visual Servo."""

from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_NAME = "mpc_pkg"
PACKAGE_VERSION = "0.1.0"

PACKAGE_ROOT = Path(__file__).resolve().parent


def collect_config_files():
    """Collect all YAML configuration files."""

    config_dir = PACKAGE_ROOT / "config"

    if not config_dir.is_dir():
        return []

    return sorted(
        str(path.relative_to(PACKAGE_ROOT))
        for path in config_dir.glob("*.yaml")
        if path.is_file()
    )


setup(
    name=PACKAGE_NAME,
    version=PACKAGE_VERSION,

    packages=find_packages(
        exclude=[
            "test",
            "test.*",
            "tests",
            "tests.*",
        ]
    ),

    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [f"resource/{PACKAGE_NAME}"],
        ),
        (
            f"share/{PACKAGE_NAME}",
            ["package.xml"],
        ),
        (
            f"share/{PACKAGE_NAME}/config",
            collect_config_files(),
        ),
    ],

    install_requires=[
        "setuptools",
    ],

    zip_safe=False,

    maintainer="yuki",
    maintainer_email="kawawaki-yuki628@g.ecc.u-tokyo.ac.jp",

    description=(
        "Unified MPC Controller"
        "for UR5e robotic batting"
    ),

    license="Apache-2.0",

    tests_require=[
        "pytest",
    ],

    entry_points={
        "console_scripts": [
            #"flow_runner = mpc_pkg.runner:main",
            #"flow_infer = mpc_pkg.inference_node:main",
        ],
    },
)
```
### `mpc_pkg/mpc_pkg/safety/render_examples.py` : Reference for rendering simulated cases.

```python
#!/usr/bin/env python3
"""Headless full-body UR5e + racket snapshots, including all sampled classes.

The free camera is fitted to the world-space bounding spheres of *visible*
robot geometries for every configuration. No racket-only close-up is generated.
"""
from __future__ import annotations
import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')
import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw

JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
INITIAL = np.array([0., 0., 0., 4.712, -4.722, -1.571])


def get_site_id(model, name):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        raise ValueError(f'Missing site: {name}')
    return sid


def validate_attachment(model, data):
    tcp = get_site_id(model, 'attachment_site')
    origin = data.site_xpos[tcp]
    rotation = data.site_xmat[tcp].reshape(3, 3)
    expected = {
        'racket_attachment': (0., 0., 0.),
        'racket_tip': (0., .215, .05),
        'racket_bottom': (0., -.045, .05),
    }
    for name, offset in expected.items():
        sid = get_site_id(model, name)
        actual = rotation.T @ (data.site_xpos[sid] - origin)
        if not np.allclose(actual, offset, atol=1e-6, rtol=0):
            raise RuntimeError(f'Invalid TCP-to-{name} offset: {actual} vs {offset}')


def visible_geom_ids(model, show_collision):
    groups = (2, 3) if show_collision else (2,)
    ids = np.flatnonzero(np.isin(model.geom_group, groups))
    if not len(ids):
        raise RuntimeError('No visible robot geoms found in groups 2/3')
    # Require both racket and UR5e geometry to be present.
    racket = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'racket')
    if racket < 0 or not np.any(model.geom_bodyid[ids] == racket):
        raise RuntimeError('Racket has no visible geometry in the selected groups')
    if not np.any((model.geom_bodyid[ids] != racket) & (model.geom_bodyid[ids] != 0)):
        raise RuntimeError('UR5e visual geometry is missing')
    return ids


def fitted_camera(model, data, geom_ids, width, height, azimuth, elevation, padding):
    """Fit bounding spheres inside a conservative 40-degree vertical FOV.

    The distance formula bounds the complete model by a sphere and accommodates
    narrow images; this avoids cropping in extreme joint configurations.
    """
    centers = data.geom_xpos[geom_ids]
    radii = np.maximum(model.geom_rbound[geom_ids], 0.)
    if not np.isfinite(centers).all() or not np.isfinite(radii).all():
        raise RuntimeError('Invalid world geometry bounds')
    low = np.min(centers - radii[:, None], axis=0)
    high = np.max(centers + radii[:, None], axis=0)
    center = (low + high) / 2.
    radius = float(np.max(np.linalg.norm(centers - center, axis=1) + radii))
    radius = max(radius, .05)
    vfov = math.radians(40.)
    hfov = 2 * math.atan((width / height) * math.tan(vfov / 2))
    half_fov = min(vfov, hfov) / 2
    distance = max(1.0, padding * radius / math.sin(half_fov))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def render_pose(model, data, renderer, q, qpos_indices, geom_ids, path, title,
                width, height, azimuth, elevation, padding, show_collision):
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint angles')
    data.qpos[qpos_indices] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    camera = fitted_camera(model, data, geom_ids, width, height,
                           azimuth, elevation, padding)
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[2] = 1
    if show_collision:
        options.geomgroup[3] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    image = Image.fromarray(renderer.render()).convert('RGB')
    canvas = Image.new('RGB', (image.width, image.height + 58), 'white')
    canvas.paste(image, (0, 58))
    pen = ImageDraw.Draw(canvas)
    color = '#a32626' if title.startswith('DANGEROUS') else '#147345' if title.startswith('SAFE') else '#222222'
    pen.text((12, 7), title, fill=color)
    pen.text((12, 31), 'q [rad]: ' + ', '.join(f'{x:.3f}' for x in q), fill='#222222')
    canvas.save(path)
    print('Saved', path)


def main():
    p = argparse.ArgumentParser(description='Render complete UR5e and green racket')
    p.add_argument('--xml', required=True)
    p.add_argument('--npz', default=None)
    p.add_argument('--out', default='/gello/outputs/offline_safety/rendered_examples')
    p.add_argument('--per-class', type=int, default=3)
    p.add_argument('--width', type=int, default=1000)
    p.add_argument('--height', type=int, default=750)
    p.add_argument('--azimuth', type=float, default=140.)
    p.add_argument('--elevation', type=float, default=-20.)
    p.add_argument('--padding', type=float, default=1.35)
    p.add_argument('--show-collision', action='store_true')
    args = p.parse_args()
    if args.per_class < 1 or min(args.width, args.height) < 1:
        p.error('per-class, width and height must be positive')
    if not np.isfinite([args.azimuth, args.elevation, args.padding]).all() or args.padding < 1.0:
        p.error('camera angles must be finite and padding >= 1')
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(Path(args.xml).expanduser().resolve()))
    if args.width > model.vis.global_.offwidth or args.height > model.vis.global_.offheight:
        p.error('Image dimensions exceed MJCF offscreen framebuffer')
    data = mujoco.MjData(model)
    indices = np.array([model.jnt_qposadr[model.joint(n).id] for n in JOINTS])
    data.qpos[indices] = INITIAL
    mujoco.mj_forward(model, data)
    validate_attachment(model, data)
    geoms = visible_geom_ids(model, args.show_collision)
    manifest = []
    def save(renderer, q, filename, title):
        render_pose(model, data, renderer, q, indices, geoms, out / filename, title,
                    args.width, args.height, args.azimuth, args.elevation,
                    args.padding, args.show_collision)
    with mujoco.Renderer(model, width=args.width, height=args.height) as renderer:
        save(renderer, INITIAL, 'initial_ur5e_racket.png', 'INITIAL UR5e + RACKET')
        if args.npz:
            with np.load(args.npz, allow_pickle=False) as samples:
                q = np.asarray(samples['q'], dtype=float)
                safe = np.asarray(samples['safe'], dtype=bool)
                if q.ndim != 2 or q.shape[1] != 6 or safe.shape != (len(q),):
                    raise ValueError('NPZ q must be (N,6), safe must be (N,)')
                labels = samples['label'] if 'label' in samples.files else None
                for flag, category in ((True, 'SAFE'), (False, 'DANGEROUS')):
                    candidates = np.flatnonzero(safe == flag)
                    if not len(candidates):
                        print('No examples in class', category)
                        continue
                    chosen = candidates[np.linspace(0, len(candidates)-1,
                                         min(args.per_class, len(candidates)), dtype=int)]
                    for number, idx in enumerate(chosen, 1):
                        filename = f'{category.lower()}_{number:02d}.png'
                        save(renderer, q[idx], filename, f'{category} | sample {idx}')
                        manifest.append({'category': category, 'sample_index': int(idx),
                                         'q_rad': q[idx].tolist(), 'image': filename,
                                         'label_bits': int(labels[idx]) if labels is not None else None})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
```

### Exampl for `mpc_ss_ex.py`

```Python
import casadi as csd
import matplotlib.pyplot as plt
import numpy as np
import timeit
from matplotlib import animation

# Model parameters
sampling_time   = 0.1                  # Sampling time [s]
n_steps         = 50                   # Prediction horizon steps [-]
time_initial    = 0                    # Simulation start time [s]
time_span       = 7.5                  # Simulation end time [s]
map_limits      = (-3.0, 3.0)          # Map extents in the X direction
state_initial   = [0.0, 0.0, 0.0]      # AGV initial state
state_reference = [2.0, -1.0, np.pi/4] # AGV final state
v_max           = 0.5                  # Minimum longitudinal speed [m/s]
v_min           = -0.5                 # Maximum longitudinal speed [m/s]
omega_min       = -np.pi/3             # Minimum angular speed [m/s]
omega_max       = np.pi/3              # Maximum angular speed [m/s]
solver_linear   = 'ma27'               # IPOPT linear solver (mumps, ma27)

# Define the states
x = csd.SX.sym('x')
y = csd.SX.sym('y')
theta = csd.SX.sym('theta')
states = csd.vertcat(x, y, theta)
n_states = states.shape[0]

# Define the controls
v = csd.SX.sym('v')
omega = csd.SX.sym('omega')
controls = csd.vertcat(v, omega)
n_controls = controls.shape[0]

# Define the RHS of the motion model equation.
rhs = csd.vertcat(v * csd.cos(theta), v * csd.sin(theta), omega)

# Define a function for the robot kinematics.
# The function receives the state of the robot and the controls and
# returns the RHS of the model equation.
f = csd.Function('f', [states, controls], [rhs])

############################################
# Optimal control problem (OCP) definition #
############################################

# Define the decision variables (controls).
# There are as many control actions as prediction steps.
U = csd.SX.sym('U', n_controls, n_steps)

# Define the problem parameters.
# These include the initial state and the reference state of the robot.
P = csd.SX.sym('P', 2 * n_states)

# Define the states over the optimisation problem.
# The size is n_states x (1 + n_steps) as it stores all states for the initial
# state of the robot and all prediction steps.
X = csd.SX.sym('X', n_states, (1 + n_steps))

# Initialise the prediction states with the initial state of the robot.
X[:, 0] = P[0:3]

# Perform integration using Euler method.
for k in range(0, n_steps):
    current_state = X[:, k]
    current_control = U[:, k]
    f_linearised = f(current_state, current_control)
    X[:,k + 1] = current_state + (sampling_time * f_linearised)

Q = np.zeros((3, 3)) # Reference state weights
Q[0, 0] = 5.0
Q[1, 1] = 5.0
Q[2, 2] = 0.5

R = np.zeros((2, 2)) # Control weights
R[0, 0] = 0.5
R[1, 1] = 0.05

# Sum up all the contributions to the objective function.
phi = 0
for k in range(0, n_steps):
    current_state = X[:,k]
    current_control = U[:,k]
    phi += (
        (current_state - P[3:6]).T @ Q @ (current_state - P[3:6]) +
        current_control.T @ R @ current_control
    )

# Add state constraints.
g = [] 
for k in range(0, n_steps + 1):
    g = csd.vertcat(g, X[0,k]) # Constraint for the X position
    g = csd.vertcat(g, X[1,k]) # Constraint for the Y position

# Define a nonlinear programming problem (NLP).
variables = csd.reshape(U, 2 * n_steps, 1)
nlp = {'f': phi, 'x': variables, 'g': g, 'p': P}
opts = {
    'ipopt.print_level': 0,
    'ipopt.sb': 'yes',
    'print_time': 0,
    'ipopt.tol': 1e-3,
    'ipopt.max_iter': 20,
    'ipopt.linear_solver': solver_linear
}

solver = csd.nlpsol('solver', 'ipopt', nlp, opts)

lbx = np.zeros(2*n_steps)
ubx = np.zeros(2*n_steps)
lbx[0::2] = v_min
ubx[0::2] = v_max
lbx[1::2] = omega_min
ubx[1::2] = omega_max

args = {
    'lbg': map_limits[0],
    'ubg': map_limits[1],
    'lbx': lbx,
    'ubx': ubx
}

###################
# Simulation loop #
###################

time_solver_start = timeit.default_timer()

x0 = csd.vertcat(state_initial)   # Initial state
xs = csd.vertcat(state_reference) # Reference state

# Initialise history of the states.
states_simulated = np.zeros((x0.shape[0], int(time_span / sampling_time) + 1))
states_simulated[:, :0] = x0[:, 0]

t = np.zeros(int(time_span / sampling_time))
t[0] = time_initial
u0 = np.zeros((n_steps, 2))

i = 0
u_cl = np.zeros((1, 2))

while (csd.norm_2(x0 - xs) > 1e-2 and i < time_span / sampling_time):
    # Set the values of the parameters vector.
    args['p'] = csd.vertcat(x0, xs)

    # Initial value of the optimisation.
    args['x0'] = csd.reshape(u0.T, 2 * n_steps, 1)

    sol = solver(
        x0=args['x0'],
        lbx=args['lbx'],
        ubx=args['ubx'],
        lbg=args['lbg'],
        ubg=args['ubg'],
        p=args['p']
    )

    u = csd.reshape((sol['x']).T, 2, n_steps).T

    # Save first control action
    if i == 0:
        u_cl[0] = u[0, :]
    else:
        u_cl = csd.vertcat(u_cl, u[0,:])

    # Set the initial state and control.
    state = x0
    control = u[0,:].T

    # Compute the function for the given state and control.
    f_value = f(state, control)

    # Advance the state using an Euler integration step.
    state = state + (sampling_time * f_value)

    # Advance time.
    x0 = state.full()
    u0 = csd.vertcat(u[1::u.shape[1]], u[u.shape[0]:])

    # Store the current time and state.
    t[i] = time_initial
    states_simulated[:, i:i+1] = x0

    # Advance time and i counter.
    time_initial += 1
    i += 1

time_solver_end = timeit.default_timer()
elapsed_time = time_solver_end - time_solver_start

print(f'''
MPC with linear solver {solver_linear.upper()} took {(elapsed_time):0.2f} s
for {time_span} s of simulation
''')

################
# Plot results #
################

plt.style.use('bmh')

# Robot controls plot.
figure, axes = plt.subplots(2, 1,
    figsize=(8.0, 6.0)
)
axes[0].plot(t, u_cl[:, 0])
axes[0].set_xlim((0, None))
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Speed (m/s)')
axes[1].plot(t, u_cl[:, 1])
axes[1].set_xlim((0, None))
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Yaw rate (rad/s)')
figure.tight_layout()
figure.align_ylabels()
figure.savefig('assets/img/dd-controls.png')

# Robot states plot.
figure, axes = plt.subplots(3, 1,
    figsize=(8.0, 6.0)
)
axes[0].plot(t, states_simulated[0, :-1])
axes[0].set_xlim((t[0], t[-1]))
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('X coordinate (m)')
axes[1].plot(t, states_simulated[1, :-1])
axes[1].set_xlim((t[0], t[-1]))
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Y coordinate (m)')
axes[2].plot(t, states_simulated[2, :-1])
axes[2].set_xlim((t[0], t[-1]))
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Yaw (rad)')
figure.tight_layout()
figure.align_ylabels()
figure.savefig('assets/img/dd-states.png')

########################
# Trajectory animation #
########################

figure, axes = plt.subplots(1, 1,
    figsize=(8.0, 8.0)
)
figure.tight_layout()
axes.set_xlim(map_limits[0], map_limits[1])
axes.set_ylim(map_limits[0], map_limits[1])
axes.set_aspect('equal', 'box')
axes.set_xlabel('X coordinate (m)')
axes.set_ylabel('Y coordinate (m)')
line, = axes.plot([], [])
patch_robot_envelope = plt.Circle((0.0,0.0), 0.45)
patch_robot_orientation = plt.Circle((0.1,0.0), 0.1,
    color=(1.0, 1.0, 0.0)
)

# Add an arrow for the reference state.
axes.add_patch(
    plt.Arrow(
        state_reference[0],
        state_reference[1],
        0.5 * csd.cos(state_reference[2]),
        0.5 * csd.sin(state_reference[2]),
        width=0.25,
        color=[1.0, 0.0, 0.0],
        zorder=100
    )
)

def initialise_animation():

    axes.add_patch(patch_robot_envelope)
    axes.add_patch(patch_robot_orientation)
    line.set_data([], [])
    
    return []

def animate_envelope(i):

    x = states_simulated[0,:i]
    y = states_simulated[1,:i]
    line.set_data(x, y)
    patch_robot_envelope.center = (states_simulated[0,i], states_simulated[1,i])
    
    return patch_robot_envelope, 

def animate_orientation(i):

    patch_robot_orientation.center = (
        states_simulated[0,i] + 0.25 * csd.cos(states_simulated[2,i]),
        states_simulated[1,i] + 0.25 * csd.sin(states_simulated[2,i])
    )

    return patch_robot_orientation,

def animate_robot(i):

    animate_envelope(i)
    animate_orientation(i)

    return []

animation_function = animation.FuncAnimation(figure, animate_robot,
    init_func=initialise_animation,
    frames=len(states_simulated[0,:]),
    interval=100,
    blit=True
)

animation_function.save('assets/img/dd-trajectory.gif',
    writer='imagemagick',
    fps=5
)
```