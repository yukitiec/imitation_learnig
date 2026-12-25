"""Per-camera ball ZNCC+BGS and ArUco tracker; no robot commands."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .template_matching import TemplateMatcher
from .aruco_detection import RacketArucoDetector
from .ball_refinement import BallRefiner
from .search_roi import load_roi


class CameraTracker:
    def __init__(self,cfg,camera,config_dir):
        tm=cfg['template_matching'];root=Path(tm['template_root'])
        if not root.is_absolute():root=(Path(config_dir)/root).resolve()
        self.camera=camera
        self.roi_path=Path(tm.get('search_roi_file',Path(config_dir)/'search_roi.csv'))
        self.roi=load_roi(self.roi_path,camera)
        self.ball=TemplateMatcher(root,threshold=float(tm.get('theta_zncc',.75)),
            mode_detection=tm.get('mode_detection','ROI_BASED'),
            scale_search=float(tm.get('scale_search',3)),
            use_cropped=bool(tm.get('use_cropped',True)),
            greedy=bool(tm.get('greedy',True)),verify_interval=int(tm.get('verify_interval',15)),
            objects=('ball',),search_roi=self.roi,
            frame_lost=int(tm.get('frame_lost',3)))
        self.racket=RacketArucoDetector(cfg['aruco'],camera)
        self.refiner=BallRefiner(tm.get('scale_refine_bgs',3),tm.get('iou_regine_bgs',.25),
            tm.get('replace_refine_bgs',False)) if tm.get('refine_bgs',False) else None

    def set_roi(self,roi):
        self.roi=roi;self.ball.search_roi=roi

    def process(self,image):
        started=perf_counter()
        ball=self.ball.detect(image,'ball')
        refined=False
        if self.refiner is not None and self.roi is not None:
            ball,refined=self.refiner.refine(image,ball,self.roi,self.ball)
        racket=self.racket.detect(image)
        return {'ball':{'found':bool(ball.found),
            'x':float(ball.x+ball.width/2) if ball.found else None,
            'y':float(ball.y+ball.height/2) if ball.found else None,
            'bbox':[ball.x,ball.y,ball.width,ball.height] if ball.found else None,
            'score':float(ball.score) if np.isfinite(ball.score) else None,
            'template':ball.template,'bgs_refined':refined},
            'racket':{'found':racket.found,'x':racket.x if racket.found else None,
            'y':racket.y if racket.found else None,'marker_id':racket.marker_id,
            'side':racket.side,'area_px2':racket.area_px2 if np.isfinite(racket.area_px2) else None,
            'reference_valid':racket.reference_valid,
            'corners':racket.corners.tolist() if racket.corners is not None else None,
            'method':racket.method,'used_sides':racket.used_sides,
            'visible_sides':racket.visible_sides,'markers':racket.markers,
            'rejected_reason':racket.rejected_reason},
            'processing_ms':(perf_counter()-started)*1000}
