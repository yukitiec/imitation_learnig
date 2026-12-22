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
