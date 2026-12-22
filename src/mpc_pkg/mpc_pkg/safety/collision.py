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
        if not np.isfinite([self.margin, self.zmin, self.zmax, self.cutoff]).all():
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
        # Geometry IDs are compiled-model dependent. Never cache IDs across XML revisions.
        self.pairs = []
        for index, a in enumerate(self.geomids):
            ba = int(m.geom_bodyid[a])
            for b in self.geomids[index+1:]:
                bb = int(m.geom_bodyid[b])
                # IMPORTANT: body_parentid contains BODY IDs, not GEOM IDs.
                # Preserve the original same-body and direct parent-child
                # exclusion policy. Never infer exclusions from geom indices.
                if (ba == bb or int(m.body_parentid[ba]) == bb or
                        int(m.body_parentid[bb]) == ba):
                    continue
                # Explicit bitmask compatibility. Parent-child exclusions are intentional.
                if not ((int(m.geom_contype[a]) & int(m.geom_conaffinity[b])) or
                        (int(m.geom_contype[b]) & int(m.geom_conaffinity[a]))):
                    continue
                self.pairs.append((a, b))
        self.fromto = np.zeros(6, dtype=np.float64)
        self._mesh_vertices = {}
        for gid in self.geomids:
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                start = int(m.mesh_vertadr[mid]); count = int(m.mesh_vertnum[mid])
                if count < 1:
                    raise ValueError(f'Mesh geom {gid} has no vertices')
                # Compiled mesh_vert coordinates are in the compiled mesh geom frame.
                # MuJoCo's compiled mesh offset/orientation is incorporated into
                # geom_xpos/geom_xmat, not reapplied to these vertices.
                self._mesh_vertices[gid] = np.array(m.mesh_vert[start:start+count], copy=True)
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
        m, d = self.model, self.data
        typ = int(m.geom_type[gid]); size = m.geom_size[gid]
        z = float(d.geom_xpos[gid, 2]); R = d.geom_xmat[gid].reshape(3, 3)
        row = R[2, :]
        if typ == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent = float(size[0])
        elif typ == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent = float(size[0] + abs(row[2])*size[1])
        elif typ == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            extent = float(size[1]*abs(row[2]) + size[0]*np.hypot(row[0], row[1]))
        elif typ == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = float(np.dot(np.abs(row), size[:3]))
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
        d = float(mujoco.mj_geomDistance(self.model, self.data, int(a), int(b),
                                         self.cutoff, self.fromto))
        if np.isnan(d):
            raise RuntimeError(f'NaN geom distance for {a},{b}')
        # MuJoCo versions may return a large sentinel for pairs outside cutoff.
        # This is safely above the minimum separation threshold.
        return d

    def evaluate(self, q):
        self.robot.set_q(q)
        low, high = np.inf, -np.inf
        for gid in self.geomids:
            a, b = self._z_extent(gid)
            low = min(low, a); high = max(high, b)
        lower = low-self.zmin
        upper = self.zmax-high
        envdist = min(lower, upper)
        dself, pair = np.inf, (-1, -1)
        for a, b in self.pairs:
            dist = self._distance(a, b)
            if dist < dself:
                dself, pair = dist, (a, b)
        self_bad = dself < self.margin
        label = (1 if lower < 0 else 0) | (2 if upper < 0 else 0) | (4 if self_bad else 0)
        return {'safe': label == 0, 'label': label,
                'environment_clearance': envdist,
                'lower_clearance': lower, 'upper_clearance': upper,
                'self_distance': dself, 'pair': pair,
                'tcp': self.robot.pose(),
                'tip': self.data.site_xpos[self.robot.tip].copy(),
                'bottom': self.data.site_xpos[self.robot.bottom].copy()}
