"""Per-camera ball ZNCC+BGS and ArUco tracker; no robot commands.

A valid, explicitly selected ball search ROI is mandatory. ArUco racket
tracking continues on the complete camera image independently of ball ROI.
"""
from pathlib import Path
from time import perf_counter

import numpy as np

from .template_matching import TemplateMatcher
from .aruco_detection import RacketArucoDetector
from .ball_refinement import BallRefiner
from .search_roi import load_roi


class CameraTracker:
    def __init__(self, cfg, camera, config_dir):
        tm = cfg['template_matching']
        root = Path(tm['template_root'])
        if not root.is_absolute():
            root = (Path(config_dir) / root).resolve()

        self.camera = camera
        self.roi_path = Path(tm.get(
            'search_roi_file', Path(config_dir) / 'search_roi.csv'
        ))
        if not self.roi_path.is_absolute():
            self.roi_path = (Path(config_dir) / self.roi_path).resolve()
        self.roi = load_roi(self.roi_path, camera)

        self.ball = TemplateMatcher(
            root,
            threshold=float(tm.get('theta_zncc', 0.75)),
            mode_detection=tm.get('mode_detection', 'ROI_BASED'),
            scale_search=float(tm.get('scale_search', 3)),
            use_cropped=bool(tm.get('use_cropped', True)),
            greedy=bool(tm.get('greedy', True)),
            verify_interval=int(tm.get('verify_interval', 15)),
            objects=('ball',),
            search_roi=self.roi,
            frame_lost=int(tm.get('frame_lost', 3)),
        )
        # DetectorParameters are applied inside RacketArucoDetector.
        self.racket = RacketArucoDetector(cfg['aruco'], camera)
        self.refiner = (
            BallRefiner(
                tm.get('scale_refine_bgs', 3),
                tm.get('iou_regine_bgs', 0.25),
                tm.get('replace_refine_bgs', False),
                tm.get('scale_refine_template_min', 0.5),
                tm.get('scale_refine_template_max', 2.0),
            )
            if tm.get('refine_bgs', False) else None
        )

    def set_roi(self, roi):
        """Install a selected (top,left,width,height) ROI for this camera."""
        if roi is None or len(roi) != 4:
            raise ValueError(f'{self.camera}: ROI must contain four values')
        top, left, width, height = (int(value) for value in roi)
        if top < 0 or left < 0 or width <= 0 or height <= 0:
            raise ValueError(f'{self.camera}: invalid ball search ROI {roi}')
        self.roi = (top, left, width, height)
        self.ball.search_roi = self.roi
        # New ROI invalidates the previous template-matching search state.
        self.ball.reset()
        if self.refiner is not None:
            self.refiner.baseline = None

    def process(self, image):
        started = perf_counter()
        if self.roi is None:
            raise RuntimeError(
                f'{self.camera}: ball search ROI is not initialized; '
                'select and save an ROI before processing'
            )
        height, width = image.shape[:2]
        top, left, roi_width, roi_height = self.roi
        if (top >= height or left >= width or
                min(roi_width, width - left) <= 0 or
                min(roi_height, height - top) <= 0):
            raise ValueError(f'{self.camera}: saved ROI lies outside image')

        ball = self.ball.detect(image, 'ball')
        refined = False
        if self.refiner is not None:
            ball, refined = self.refiner.refine(
                image, ball, self.roi, self.ball
            )
        racket = self.racket.detect(image)
        return {
            'ball': {
                'found': bool(ball.found),
                'x': float(ball.x + ball.width / 2) if ball.found else None,
                'y': float(ball.y + ball.height / 2) if ball.found else None,
                'bbox': [ball.x, ball.y, ball.width, ball.height] if ball.found else None,
                'score': float(ball.score) if np.isfinite(ball.score) else None,
                'template': ball.template,
                'bgs_refined': refined,
            },
            'racket': {
                'found': racket.found,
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
            'processing_ms': (perf_counter() - started) * 1000,
        }
