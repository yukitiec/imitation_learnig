"""Per-camera selectable ball and ArUco tracker; no robot commands.

A valid, explicitly selected ball search ROI is mandatory. ArUco racket
tracking continues on the complete camera image independently of ball ROI.
"""
from pathlib import Path
from time import perf_counter

import numpy as np

from .template_matching import TemplateMatcher
from .circle_detection import CircleDetector
from .aruco_detection import RacketArucoDetector
from .ball_refinement import BallRefiner
from .search_roi import load_roi
from .association import BallMOT


class CameraTracker:
    def __init__(self, cfg, camera, config_dir):
        tm = cfg['template_matching']
        self.detection_ball = str(cfg.get('detection_ball', 'template_matching')).lower()
        if self.detection_ball not in ('template_matching', 'circle'):
            raise ValueError('detection_ball must be template_matching or circle')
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

        if self.detection_ball == 'circle':
            circle_cfg = cfg.get('circle_detection', {})
            self.ball = CircleDetector(
                brightness_circle=circle_cfg.get('brightness_circle', 100),
                minimum_size_circle=circle_cfg.get('minimum_size_circle', 10),
                circularity_circle=circle_cfg.get('circularity_circle', 0.25),
                search_roi=self.roi,
            )
        else:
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
        mot_cfg=cfg.get('mot',{})
        self.mot_enabled=bool(mot_cfg.get('enabled',False)) and self.detection_ball=='template_matching'
        self.mot=BallMOT(max_distance=mot_cfg.get('max_distance_px',65),
            max_misses=mot_cfg.get('max_misses',3),min_hits=mot_cfg.get('min_hits',2),
            frame_past_mot=mot_cfg.get('frame_past_mot',5),
            pixel_static_mot=mot_cfg.get('pixel_static_mot',10)) if self.mot_enabled else None
        self.primary_track_id=None
        # DetectorParameters are applied inside RacketArucoDetector.
        self.racket = RacketArucoDetector(cfg['aruco'], camera)
        self.refiner = (
            BallRefiner(
                tm.get('scale_refine_bgs', 3),
                tm.get('iou_regine_bgs', 0.25),
                tm.get('replace_refine_bgs', False),
            )
            if self.detection_ball == 'template_matching' and tm.get('refine_bgs', False) else None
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
        if self.mot is not None:self.mot.reset();self.primary_track_id=None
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

        tracks=[]
        if self.mot_enabled:
            candidates=self.ball.detect_candidates(image,'ball')
            tracks=self.mot.update([{'bbox':[d.x,d.y,d.width,d.height], 'score':d.score,
                                      'template':d.template} for d in candidates])
            confirmed=[t for t in tracks if t['confirmed']]
            selected=next((t for t in confirmed if t['track_id']==self.primary_track_id),None)
            if selected is None and confirmed:
                selected=max(confirmed,key=lambda t:(t['hits'],t['score']))
            self.primary_track_id=selected['track_id'] if selected else None
            if selected:
                from .template_matching import Detection
                x,y,w,h=selected['bbox']
                ball=Detection('ball',True,selected['score'],x,y,int(w),int(h),'MOT','ROI_BASED')
            else:
                from .template_matching import Detection
                ball=Detection('ball',False,float('nan'))
        else:
            ball = self.ball.detect(image, 'ball')
        refined = False
        if self.refiner is not None and not self.mot_enabled:
            ball, refined = self.refiner.refine(
                image, ball, self.roi, self.ball
            )
        racket = self.racket.detect(image)
        return {
            'tracks': tracks,
            'primary_track_id': self.primary_track_id,
            'ball': {
                'found': bool(ball.found),
                'track_id': self.primary_track_id if self.mot_enabled else None,
                'x': float(ball.x + ball.width / 2) if ball.found else None,
                'y': float(ball.y + ball.height / 2) if ball.found else None,
                'bbox': [ball.x, ball.y, ball.width, ball.height] if ball.found else None,
                'score': float(ball.score) if np.isfinite(ball.score) else None,
                'template': ball.template,
                'bgs_refined': refined,
                'detection_method': self.detection_ball,
                'circularity': float(ball.circularity) if self.detection_ball == 'circle' and ball.found else None,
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
