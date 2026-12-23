"""Per-camera tracking core; one instance per worker thread."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .template_matching import TemplateMatcher
from .aruco_detection import RacketArucoDetector

class CameraTracker:
    def __init__(self,cfg,camera,config_dir):
        tm=cfg['template_matching'];root=Path(tm['template_root'])
        if not root.is_absolute():root=(Path(config_dir)/root).resolve()
        self.ball=TemplateMatcher(root,threshold=float(tm.get('theta_zncc',.75)),
            mode_detection=tm.get('mode_detection','ROI_BASED'),
            scale_search=float(tm.get('scale_search',3)),use_cropped=bool(tm.get('use_cropped',True)),
            greedy=bool(tm.get('greedy',True)),verify_interval=int(tm.get('verify_interval',15)),objects=('ball',))
        self.racket=RacketArucoDetector(cfg['aruco'],camera)
    def process(self,image):
        t=perf_counter()
        b=self.ball.detect(image,'ball');r=self.racket.detect(image)
        return {'ball':{'found':bool(b.found),'x':float(b.x+b.width/2) if b.found else None,
                         'y':float(b.y+b.height/2) if b.found else None,
                         'bbox':[b.x,b.y,b.width,b.height] if b.found else None,
                         'score':float(b.score) if np.isfinite(b.score) else None,'template':b.template},
                'racket':{'found':r.found,'x':r.x if r.found else None,'y':r.y if r.found else None,
                          'marker_id':r.marker_id,'side':r.side,'area_px2':r.area_px2 if np.isfinite(r.area_px2) else None,
                          'reference_valid':r.reference_valid,
                          'corners':r.corners.tolist() if r.corners is not None else None},
                'processing_ms':(perf_counter()-t)*1000}
