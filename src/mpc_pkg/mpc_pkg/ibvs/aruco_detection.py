"""Image-space racket reference from configured ArUco markers.

Only explicitly assigned marker IDs are used. A front/back marker center is
an image-space reference, not a calibrated 3-D contact point.
"""
from dataclasses import dataclass, field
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
    """Apply priority-ordered front/back or legacy multi-marker geometry."""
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
            if not np.isfinite(norm) or norm < min_axis_norm:
                continue
            axis /= norm
            delta = top - base
            return base + delta - np.dot(delta, axis) * axis, f'{side}_top', list(choice)
        if set(choice) == {'right', 'left'}:
            return (np.asarray(observations['right']['center']) +
                    np.asarray(observations['left']['center'])) / 2, 'right_left', list(choice)
    return None, 'none', []


class RacketArucoDetector:
    def __init__(self, cfg, camera):
        if not hasattr(cv2, 'aruco') or not hasattr(cv2.aruco, 'ArucoDetector'):
            raise RuntimeError('OpenCV contrib ArUcoDetector is required')
        aruco = cv2.aruco
        dictionary_name = cfg.get('dictionary', 'DICT_4X4_50')
        if not hasattr(aruco, dictionary_name):
            raise ValueError(f'Unknown ArUco dictionary: {dictionary_name}')
        self.dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
        params = aruco.DetectorParameters()
        configured = dict(cfg.get('detector_parameters') or {})
        configured.setdefault('adaptiveThreshWinSizeMax', 53)
        configured.setdefault('minMarkerPerimeterRate', 0.01)
        refinements = {'NONE': aruco.CORNER_REFINE_NONE, 'SUBPIX': aruco.CORNER_REFINE_SUBPIX,
                       'CONTOUR': aruco.CORNER_REFINE_CONTOUR, 'APRILTAG': aruco.CORNER_REFINE_APRILTAG}
        for key, value in configured.items():
            if not hasattr(params, key):
                raise ValueError(f'Unsupported ArUco parameter: {key}')
            if key == 'cornerRefinementMethod' and isinstance(value, str):
                value = refinements[value.upper()]
            else:
                current = getattr(params, key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                    raise ValueError(f'Invalid ArUco parameter {key}')
                value = int(value) if isinstance(current, int) else float(value)
            setattr(params, key, value)
        if (params.adaptiveThreshWinSizeMin < 3 or params.adaptiveThreshWinSizeMin % 2 != 1 or
                params.adaptiveThreshWinSizeMax < params.adaptiveThreshWinSizeMin or
                params.adaptiveThreshWinSizeMax % 2 != 1 or params.adaptiveThreshWinSizeStep < 1):
            raise ValueError('Invalid adaptive threshold window settings')
        if not 0 < params.minMarkerPerimeterRate < params.maxMarkerPerimeterRate:
            raise ValueError('Invalid marker perimeter limits')
        self.detector = aruco.ArucoDetector(self.dictionary, params)
        raw_ids = cfg.get('marker_ids', {})
        # YAML blank/null means deliberately unassigned. Never cast None to int.
        self.ids = {side: int(value) for side, value in raw_ids.items()
                    if side in SIDES and value is not None and str(value).strip() != ''}
        if not self.ids or len(set(self.ids.values())) != len(self.ids):
            raise ValueError('Assign at least one distinct marker ID')
        self.id_to_side = {identifier: side for side, identifier in self.ids.items()}
        priorities = cfg.get('camera_priority', {}).get(camera, [])
        self.priorities = [tuple(choice) for choice in priorities
                           if choice and all(side in self.ids for side in choice)]
        allowed = {('back',), ('front',), ('right', 'top'), ('left', 'top'), ('right', 'left')}
        if not self.priorities or any(choice not in allowed for choice in self.priorities):
            raise ValueError(f'Invalid configured camera priority for {camera}')
        self.min_side = float(cfg.get('min_marker_side_px', 5))
        self.min_axis = float(cfg.get('min_axis_norm_px', 2))
        self.max_jump = float(cfg.get('max_reference_jump_px', 0))
        self.offsets = cfg.get('reference_offset_px', {}).get(camera, {})
        self.require_calibration = bool(cfg.get('require_reference_calibration', False))
        self.high_contrast = bool(cfg.get('high_contrast', False))
        self.clahe = cv2.createCLAHE(clipLimit=float(cfg.get('clahe_clip_limit', 2.0)),
                                     tileGridSize=(8, 8)) if self.high_contrast else None
        self.previous = None

    def reset(self):
        self.previous = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.dtype != np.uint8:
            raise ValueError('ArUco detector requires uint8 grayscale input')
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        corners, ids, _ = self.detector.detectMarkers(gray)
        observations, markers = {}, []
        if ids is not None:
            for raw_corners, identifier in zip(corners, ids.flatten()):
                identifier = int(identifier)
                side = self.id_to_side.get(identifier)
                if side is None:
                    continue  # Ignore all undesignated markers.
                points = np.asarray(raw_corners, dtype=np.float64).reshape(4, 2)
                edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
                if not np.isfinite(points).all() or float(edges.min()) < self.min_side:
                    continue
                area = abs(float(cv2.contourArea(points.astype(np.float32))))
                center = points.mean(axis=0)
                ey = (points[0] + points[1] - points[2] - points[3]) / 2
                ex = (points[1] + points[2] - points[0] - points[3]) / 2
                observations[side] = {'center': center, 'ey': ey, 'corners': points, 'area': area}
                markers.append({'side': side, 'marker_id': identifier,
                                'axis_x': (ex / max(np.linalg.norm(ex), 1e-9)).tolist(),
                                'axis_y': (ey / max(np.linalg.norm(ey), 1e-9)).tolist(),
                                'center': center.tolist(), 'corners': points.tolist(), 'area_px2': area})
        point, method, used = estimate_hitting_center(observations, self.priorities, self.min_axis)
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
        if self.max_jump > 0 and self.previous is not None and np.linalg.norm(point - self.previous) > self.max_jump:
            return MarkerResult(marker_id=self.ids[selected], side=selected,
                                area_px2=chosen['area'], corners=chosen['corners'],
                                method=method, used_sides=used, visible_sides=visible,
                                markers=markers, rejected_reason='reference_jump')
        self.previous = point
        return MarkerResult(found=True, x=float(point[0]), y=float(point[1]),
                            marker_id=self.ids[selected], side=selected,
                            area_px2=chosen['area'], corners=chosen['corners'],
                            reference_valid=calibrated, method=method, used_sides=used,
                            visible_sides=visible, markers=markers)
