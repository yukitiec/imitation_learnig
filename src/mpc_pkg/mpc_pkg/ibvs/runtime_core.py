"""Per-camera IBVS ball MOT and independent full-image ArUco tracking.

The saved ROI is mandatory. TemplateMatcher versions without `search_roi`
constructor argument are supported by installing the ROI after construction.
Single-object matching is performed on a cropped image to enforce the ROI.
No robot commands are issued here.
"""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from .template_matching import Detection, TemplateMatcher
from .circle_detection import CircleDetector
from .aruco_detection import RacketArucoDetector
from .ball_refinement import BallRefiner
from .search_roi import load_roi
from .association import BallMOT


class CameraTracker:
    def __init__(self, cfg, camera, config_dir):
        self.camera = str(camera)
        config_dir = Path(config_dir).resolve()
        tm = cfg['template_matching']
        self.detection_ball = str(cfg.get('detection_ball', 'template_matching')).lower()
        if self.detection_ball not in ('template_matching', 'circle'):
            raise ValueError('detection_ball must be template_matching or circle')

        root = Path(tm['template_root'])
        if not root.is_absolute():
            root = (config_dir / root).resolve()
        roi_file = Path(tm.get('search_roi_file', 'search_roi.csv'))
        self.roi_path = roi_file if roi_file.is_absolute() else (config_dir / roi_file).resolve()
        self.roi = load_roi(self.roi_path, self.camera)

        mot_cfg = cfg.get('mot', {})
        self.mot_enabled = bool(mot_cfg.get('enabled', False)) and self.detection_ball == 'template_matching'
        self.mot = (
            BallMOT(
                max_distance=mot_cfg.get('max_distance_px', 65),
                max_misses=mot_cfg.get('max_misses', 3),
                min_hits=mot_cfg.get('min_hits', 2),
                frame_past_mot=mot_cfg.get('frame_past_mot', 5),
                pixel_static_mot=mot_cfg.get('pixel_static_mot', 10),
            ) if self.mot_enabled else None
        )
        self.primary_track_id = None

        if self.detection_ball == 'circle':
            circle_cfg = cfg.get('circle_detection', {})
            self.ball = CircleDetector(
                brightness_circle=circle_cfg.get('brightness_circle', 100),
                minimum_size_circle=circle_cfg.get('minimum_size_circle', 10),
                circularity_circle=circle_cfg.get('circularity_circle', 0.25),
                search_roi=self.roi,
            )
        else:
            # The current TemplateMatcher constructor does NOT accept
            # search_roi or frame_lost. Do not pass unsupported arguments.
            self.ball = TemplateMatcher(
                root,
                threshold=float(tm.get('theta_zncc', 0.75)),
                mode_detection=tm.get('mode_detection', 'ROI_BASED'),
                scale_search=float(tm.get('scale_search', 3)),
                use_cropped=bool(tm.get('use_cropped', True)),
                greedy=bool(tm.get('greedy', True)),
                verify_interval=int(tm.get('verify_interval', 15)),
                objects=('ball',),
            )
            # detect_candidates() in the supplied matcher reads this attribute.
            self.ball.search_roi = self.roi
            if self.mot_enabled and not callable(getattr(self.ball, 'detect_candidates', None)):
                raise RuntimeError('MOT requires TemplateMatcher.detect_candidates')

        self.racket = RacketArucoDetector(cfg['aruco'], self.camera)
        self.refiner = (
            BallRefiner(
                tm.get('scale_refine_bgs', 3),
                tm.get('iou_regine_bgs', 0.25),
                tm.get('replace_refine_bgs', False),
                tm.get('scale_refine_template_min', 0.5),
                tm.get('scale_refine_template_max', 2.0),
            ) if self.detection_ball == 'template_matching' and tm.get('refine_bgs', False)
            else None
        )

    def set_roi(self, roi):
        """Replace ROI (top, left, width, height) and clear stale tracking."""
        if roi is None or len(roi) != 4:
            raise ValueError(f'{self.camera}: expected four ROI coordinates')
        top, left, width, height = map(int, roi)
        if min(top, left) < 0 or min(width, height) <= 0:
            raise ValueError(f'{self.camera}: invalid ROI {roi}')
        self.roi = (top, left, width, height)
        self.ball.search_roi = self.roi
        if callable(getattr(self.ball, 'reset', None)):
            self.ball.reset()
        if self.mot is not None:
            self.mot.reset()
        self.primary_track_id = None
        if self.refiner is not None:
            self.refiner.baseline = None

    def _clipped_roi(self, image):
        if self.roi is None:
            raise RuntimeError(f'{self.camera}: select and save a ball ROI first')
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError('Expected a grayscale or BGR image')
        h, w = image.shape[:2]
        top, left, rw, rh = self.roi
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(w, left + rw), min(h, top + rh)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'{self.camera}: ROI outside image bounds')
        return x0, y0, x1, y1

    def _detect_single_template(self, image, bounds):
        """Enforce ROI even though legacy detect() searches its entire input."""
        x0, y0, x1, y1 = bounds
        crop = image[y0:y1, x0:x1]
        detection = self.ball.detect(crop, 'ball')
        if not detection.found:
            return detection
        return Detection(
            detection.object_id, True, detection.score,
            detection.x + x0, detection.y + y0,
            detection.width, detection.height,
            detection.template, detection.search_mode,
        )

    def _detect_mot(self, image):
        candidates = self.ball.detect_candidates(image, 'ball')
        tracks = self.mot.update([
            {'bbox': [d.x, d.y, d.width, d.height], 'score': d.score,
             'template': d.template}
            for d in candidates if d.found and np.isfinite(d.score)
        ])
        confirmed = [track for track in tracks if track.get('confirmed', False)]
        selected = next((track for track in confirmed
                         if track['track_id'] == self.primary_track_id), None)
        if selected is None and confirmed:
            selected = max(confirmed, key=lambda track: (track['hits'], track['score']))
        self.primary_track_id = selected['track_id'] if selected else None
        if selected is None:
            return Detection('ball', False, float('nan')), tracks
        x, y, w, h = selected['bbox']
        return Detection('ball', True, float(selected['score']),
                         float(x), float(y), int(w), int(h), 'MOT', 'ROI_BASED'), tracks

    def process(self, image):
        started = perf_counter()
        bounds = self._clipped_roi(image)
        tracks = []
        refined = False
        if self.mot_enabled:
            ball, tracks = self._detect_mot(image)
        elif self.detection_ball == 'template_matching':
            ball = self._detect_single_template(image, bounds)
            if self.refiner is not None:
                ball, refined = self.refiner.refine(image, ball, self.roi, self.ball)
        else:
            ball = self.ball.detect(image, 'ball')

        # ArUco is independent of the ball search ROI.
        racket = self.racket.detect(image)
        return {
            'tracks': tracks,
            'primary_track_id': self.primary_track_id,
            'ball': {
                'found': bool(ball.found),
                'track_id': self.primary_track_id if self.mot_enabled else None,
                'x': float(ball.x + ball.width / 2) if ball.found else None,
                'y': float(ball.y + ball.height / 2) if ball.found else None,
                'bbox': [float(ball.x), float(ball.y), int(ball.width), int(ball.height)] if ball.found else None,
                'score': float(ball.score) if np.isfinite(ball.score) else None,
                'template': ball.template,
                'bgs_refined': bool(refined),
                'detection_method': self.detection_ball,
                'circularity': float(ball.circularity)
                if self.detection_ball == 'circle' and ball.found else None,
            },
            'racket': {
                'found': bool(racket.found),
                'x': racket.x if racket.found else None,
                'y': racket.y if racket.found else None,
                'marker_id': racket.marker_id,
                'side': racket.side,
                'area_px2': racket.area_px2 if np.isfinite(racket.area_px2) else None,
                'reference_valid': racket.reference_valid,
                'corners': racket.corners.tolist() if racket.corners is not None else None,
                'method': racket.method,
                'used_sides': racket.used_sides,
                'visible_sides': racket.visible_sides,
                'markers': racket.markers,
                'rejected_reason': racket.rejected_reason,
            },
            'processing_ms': (perf_counter() - started) * 1000.0,
        }
