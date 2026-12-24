"""Per-camera tracking core; one instance per camera worker thread.

Ball ZNCC template matching and five-sided racket ArUco tracking execute on
both camera images. No 3-D reconstruction or robot motion commands.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from .template_matching import TemplateMatcher
from .aruco_detection import RacketArucoDetector


class CameraTracker:
    def __init__(self, cfg, camera, config_dir):
        tm = cfg['template_matching']
        root = Path(tm['template_root'])
        if not root.is_absolute():
            root = (Path(config_dir) / root).resolve()
        self.ball = TemplateMatcher(
            root, threshold=float(tm.get('theta_zncc', 0.75)),
            mode_detection=tm.get('mode_detection', 'ROI_BASED'),
            scale_search=float(tm.get('scale_search', 3)),
            use_cropped=bool(tm.get('use_cropped', True)),
            greedy=bool(tm.get('greedy', True)),
            verify_interval=int(tm.get('verify_interval', 15)),
            objects=('ball',),
        )
        # DetectorParameters are applied inside RacketArucoDetector for each camera.
        self.racket = RacketArucoDetector(cfg['aruco'], camera)

    def process(self, image):
        started = perf_counter()
        ball = self.ball.detect(image, 'ball')
        racket = self.racket.detect(image)
        return {
            'ball': {
                'found': bool(ball.found),
                'x': float(ball.x + ball.width / 2) if ball.found else None,
                'y': float(ball.y + ball.height / 2) if ball.found else None,
                'bbox': [ball.x, ball.y, ball.width, ball.height] if ball.found else None,
                'score': float(ball.score) if np.isfinite(ball.score) else None,
                'template': ball.template,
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
