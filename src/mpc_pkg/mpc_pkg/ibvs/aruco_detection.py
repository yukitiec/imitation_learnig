"""Five-marker image-space estimate of the racket hitting-plane center.

Implements the camera-specific priorities and two fallback formulas in the
attached racket_hitting_plane_tracking.pdf, pp. 2-3. This is a projected
hitting-plane reference, NOT a calibrated 3-D mass center. A single visible
front/back marker is assumed centered on that reference in its own image.
"""
from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np

SIDES = ('back', 'front', 'top', 'right', 'left')


@dataclass
class MarkerResult:
    found: bool = False
    x: float = float('nan')
    y: float = float('nan')
    marker_id: int = -1
    side: str = ''
    area_px2: float = float('nan')
    corners: object = None
    reference_valid: bool = False
    method: str = 'none'
    used_sides: list = field(default_factory=list)
    visible_sides: list = field(default_factory=list)
    markers: list = field(default_factory=list)
    rejected_reason: str = ''


def estimate_hitting_center(observations, priorities, min_axis_norm=2.0):
    """Return (point, method, used sides), or (None, 'none', []).

    Observations map side to {'center': (u,v), 'ey': (du,dv)}.
    For side i in {right,left} and top:
        c = p_i + (I - e_iy e_iy.T)(p_top - p_i).
    For right+left:
        c = (p_right + p_left)/2.
    """
    for choice in priorities:
        if any(side not in observations for side in choice):
            continue
        if len(choice) == 1 and choice[0] in ('back', 'front'):
            return np.asarray(observations[choice[0]]['center'], dtype=float), choice[0], list(choice)
        if len(choice) == 2 and 'top' in choice:
            side = next(s for s in choice if s != 'top')
            base = np.asarray(observations[side]['center'], dtype=float)
            top = np.asarray(observations['top']['center'], dtype=float)
            axis = np.asarray(observations[side]['ey'], dtype=float)
            norm = float(np.linalg.norm(axis))
            if norm < min_axis_norm or not np.isfinite(norm):
                continue
            axis /= norm
            delta = top - base
            return base + delta - np.dot(delta, axis) * axis, f'{side}_top', list(choice)
        if set(choice) == {'right', 'left'}:
            right = np.asarray(observations['right']['center'], dtype=float)
            left = np.asarray(observations['left']['center'], dtype=float)
            return (right + left) / 2, 'right_left', list(choice)
    return None, 'none', []


class RacketArucoDetector:
    def __init__(self, cfg, camera):
        if not hasattr(cv2, 'aruco') or not hasattr(cv2.aruco, 'ArucoDetector'):
            raise RuntimeError('OpenCV ArUco unavailable: use a GUI-enabled opencv-contrib-python wheel')
        aruco = cv2.aruco
        dictionary_name = cfg.get('dictionary', 'DICT_4X4_50')
        if not hasattr(aruco, dictionary_name):
            raise ValueError(f'Unknown ArUco dictionary: {dictionary_name}')
        self.dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
        self.detector = aruco.ArucoDetector(self.dictionary, aruco.DetectorParameters())
        self.ids = {side: int(cfg['marker_ids'][side]) for side in SIDES}
        if len(set(self.ids.values())) != len(SIDES):
            raise ValueError('The five marker IDs must be distinct')
        self.id_to_side = {identifier: side for side, identifier in self.ids.items()}
        self.priorities = [tuple(item) for item in cfg['camera_priority'][camera]]
        valid_choices = {('back',), ('front',), ('right', 'top'),
                         ('left', 'top'), ('right', 'left')}
        if set(self.priorities) != valid_choices or len(self.priorities) != 5:
            raise ValueError(f'Invalid camera_priority for {camera}: {self.priorities}')
        self.min_side = float(cfg.get('min_marker_side_px', 8))
        self.min_axis = float(cfg.get('min_axis_norm_px', 2))
        self.max_jump = float(cfg.get('max_reference_jump_px', 0))
        self.previous = None
        # Optional camera/side-specific offsets are experimental approximations.
        self.offsets = cfg.get('reference_offset_px', {}).get(camera, {})
        self.require_calibration = bool(cfg.get('require_reference_calibration', False))

    def reset(self):
        self.previous = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self.detector.detectMarkers(gray)
        observations = {}
        markers = []
        if ids is not None:
            for raw_corners, identifier in zip(corners, ids.flatten()):
                identifier = int(identifier)
                side = self.id_to_side.get(identifier)
                if side is None:
                    continue
                points = np.asarray(raw_corners, dtype=np.float64).reshape(4, 2)
                edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
                if not np.isfinite(points).all() or float(edges.min()) < self.min_side:
                    continue
                area = abs(float(cv2.contourArea(points.astype(np.float32))))
                # ArUco corners are TL, TR, BR, BL; local +y points BL->TL.
                ey = (points[0] + points[1] - points[2] - points[3]) / 2
                center = points.mean(axis=0)
                observations[side] = {'center': center, 'ey': ey,
                                      'corners': points, 'area': area}
                # ArUco corner ordering: TL, TR, BR, BL in marker-local axes.
                ex = (points[1] + points[2] - points[0] - points[3]) / 2
                markers.append({'side': side, 'marker_id': identifier,
                                'axis_x': (ex / max(np.linalg.norm(ex), 1e-9)).tolist(),
                                'axis_y': (ey / max(np.linalg.norm(ey), 1e-9)).tolist(),
                                'center': center.tolist(), 'corners': points.tolist(),
                                'area_px2': area})
        point, method, used = estimate_hitting_center(observations, self.priorities,
                                                       self.min_axis)
        visible = [side for side in SIDES if side in observations]
        if point is None:
            self.previous = None
            return MarkerResult(visible_sides=visible, markers=markers,
                                rejected_reason='insufficient_marker_combination')
        selected = used[0]
        chosen = observations[selected]
        offset = self.offsets.get(method)
        calibrated = offset is not None and len(offset) == 2
        if calibrated:
            point = point + np.asarray(offset, dtype=float)
        if self.require_calibration and not calibrated:
            return MarkerResult(marker_id=self.ids[selected], side=selected,
                                area_px2=chosen['area'], corners=chosen['corners'],
                                method=method, used_sides=used, visible_sides=visible,
                                markers=markers, rejected_reason='uncalibrated_reference')
        if self.max_jump > 0 and self.previous is not None:
            if float(np.linalg.norm(point - self.previous)) > self.max_jump:
                return MarkerResult(marker_id=self.ids[selected], side=selected,
                                    area_px2=chosen['area'], corners=chosen['corners'],
                                    method=method, used_sides=used, visible_sides=visible,
                                    markers=markers, rejected_reason='reference_jump')
        self.previous = point
        return MarkerResult(found=True, x=float(point[0]), y=float(point[1]),
                            marker_id=self.ids[selected], side=selected,
                            area_px2=chosen['area'], corners=chosen['corners'],
                            reference_valid=calibrated, method=method,
                            used_sides=used, visible_sides=visible, markers=markers)
