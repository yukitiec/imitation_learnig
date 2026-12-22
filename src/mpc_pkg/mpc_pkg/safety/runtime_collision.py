"""Low-overhead static collision query for UR5e + racket.

Uses the existing offline CollisionChecker geometry model, but skips TCP pose
serialization and returns only the safety-critical metrics. This is a *query*
engine, not a certified real-time safety controller.

The lower/upper Z work envelope is applied to selected moving bodies only.
The full robot/racket set is still used for self and obstacle distances.
Intentional fixed attachment overlap may be excluded by explicit body pair,
but never automatically based on small measured distance.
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
    closest_self_pair: tuple[int, int]
    closest_obstacle_pair: tuple[int, int]
    elapsed_ns: int
    fk_ns: int
    environment_ns: int
    self_ns: int
    obstacle_ns: int


def _body_id(model, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise ValueError(f'Unknown body in collision configuration: {name}')
    return int(bid)


class RuntimeCollisionChecker:
    """One instance per thread. Robot/MjData are mutable and not thread-safe."""
    def __init__(self, robot, cfg):
        self.robot = robot
        self.offline = CollisionChecker(robot, cfg)
        self.model = robot.model
        self.data = robot.data
        self.margin = self.offline.margin
        rc = cfg.get('runtime_collision', {})
        self.obstacle_margin = float(rc.get('obstacle_margin_m', self.margin))
        if not np.isfinite(self.obstacle_margin) or self.obstacle_margin < 0:
            raise ValueError('obstacle_margin_m must be finite and >=0')

        # The horizontal planes describe the workspace for the moving arm and
        # racket, not a mandatory 10 mm gap beneath the stationary mounting base.
        # Exclude only the fixed proximal body geometries from Z extrema.
        # shoulder_pan_joint and shoulder_lift_joint are joints, not geoms;
        # the selected body names are therefore the appropriate interface.
        z_excluded = rc.get('z_excluded_body_names', ['base', 'shoulder_link'])
        if not isinstance(z_excluded, list) or any(not isinstance(x, str) for x in z_excluded):
            raise ValueError('z_excluded_body_names must be a list of body names')
        excluded_ids = {_body_id(self.model, name) for name in z_excluded}
        self.environment_geomids = [gid for gid in self.offline.geomids
                                    if int(self.model.geom_bodyid[gid]) not in excluded_ids]
        if not self.environment_geomids:
            raise ValueError('No moving collision geoms remain for Z boundary checks')

        # The racket is rigidly mounted to the wrist. Collision proxies can
        # overlap at this intentional connection. Only an explicitly declared
        # body pair is excluded; all other UR5e/racket pairs remain checked.
        # The pair is NOT excluded by default until the physical mount is verified.
        ignored = rc.get('excluded_self_body_pairs', [])
        if not isinstance(ignored, list):
            raise ValueError('excluded_self_body_pairs must be a list')
        excluded_pairs = set()
        for pair in ignored:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(not isinstance(x, str) for x in pair):
                raise ValueError('Each excluded_self_body_pairs entry must contain two body names')
            a, b = (_body_id(self.model, name) for name in pair)
            if a == b:
                raise ValueError('Self pair exclusion requires distinct bodies')
            excluded_pairs.add(frozenset((a, b)))
        self.self_pairs = [(a, b) for a, b in self.offline.pairs
                           if frozenset((int(self.model.geom_bodyid[a]),
                                         int(self.model.geom_bodyid[b]))) not in excluded_pairs]
        # Keep the original offline checker and its pair list unchanged.

        # Only explicitly named obstacle geoms; never silently classify world geoms
        # as obstacles (e.g. lights, ground plane, non-collision decorations).
        names = rc.get('obstacle_geom_names', [])
        if not isinstance(names, list) or any(not isinstance(x, str) for x in names):
            raise ValueError('obstacle_geom_names must be a list of strings')
        self.obstacle_ids = []
        for name in names:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise ValueError(f'Obstacle geom not found: {name}')
            if gid in self.offline.geomids:
                raise ValueError(f'Obstacle {name} is part of the robot collision set')
            if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                raise ValueError('Use z_min/z_max for horizontal planes; explicit plane obstacle not supported')
            if gid in self.obstacle_ids:
                raise ValueError(f'Duplicate obstacle geom: {name}')
            self.obstacle_ids.append(gid)
        self.obstacle_pairs = [(g, o) for g in self.offline.geomids for o in self.obstacle_ids]
        self.fromto = np.zeros(6, dtype=np.float64)
        self.cutoff = max(self.offline.cutoff, self.obstacle_margin + 0.001)

    def check(self, q, profile=False):
        """Compute full static distances; label bits 1,2,4,8.

        Obstacle bit 8 is additional to offline labels. An absent obstacle list
        means no external obstacle is evaluated (only the two Z boundaries).
        """
        t0 = perf_counter_ns()
        self.robot.set_q(q)  # includes mj_forward
        t1 = perf_counter_ns()
        lower_z = np.inf; upper_z = -np.inf
        for gid in self.environment_geomids:
            a, b = self.offline._z_extent(gid)
            lower_z = min(lower_z, a); upper_z = max(upper_z, b)
        lower = lower_z - self.offline.zmin
        upper = self.offline.zmax - upper_z
        env = min(lower, upper)
        t2 = perf_counter_ns()
        self_distance = np.inf; self_pair = (-1, -1)
        for a, b in self.self_pairs:
            d = self.offline._distance(a, b)
            if d < self_distance:
                self_distance, self_pair = d, (a, b)
        t3 = perf_counter_ns()
        obstacle_distance = np.inf; obstacle_pair = (-1, -1)
        for a, b in self.obstacle_pairs:
            d = float(mujoco.mj_geomDistance(self.model, self.data, a, b, self.cutoff, self.fromto))
            if np.isnan(d):
                raise RuntimeError(f'NaN obstacle distance for {a},{b}')
            if d < obstacle_distance:
                obstacle_distance, obstacle_pair = d, (a, b)
        t4 = perf_counter_ns()
        label = ((1 if lower < 0 else 0) | (2 if upper < 0 else 0) |
                 (4 if self_distance < self.margin else 0) |
                 (8 if obstacle_distance < self.obstacle_margin else 0))
        return CollisionResult(label == 0, label, env, self_distance, obstacle_distance,
            lower, upper, self_pair, obstacle_pair, t4-t0, t1-t0, t2-t1, t3-t2, t4-t3)
