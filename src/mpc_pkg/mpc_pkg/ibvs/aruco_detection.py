"""Two-marker image-space racket tracker; no 3D reconstruction.

Reference point is an explicitly calibrated 2D offset from marker center.
An offset of [0,0] means MARKER center, not racket CoM.
"""
from dataclasses import dataclass
import cv2
import numpy as np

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

class RacketArucoDetector:
    def __init__(self, cfg, camera):
        if not hasattr(cv2,'aruco'):
            raise RuntimeError('OpenCV ArUco unavailable: install opencv-contrib-python (not simultaneous opencv-python)')
        a=cv2.aruco
        name=cfg.get('dictionary','DICT_4X4_50')
        if not hasattr(a,name):raise ValueError('Unknown ArUco dictionary: '+name)
        self.dictionary=a.getPredefinedDictionary(getattr(a,name))
        self.detector=a.ArucoDetector(self.dictionary,a.DetectorParameters())
        self.ids={'top':int(cfg['top_id']),'back':int(cfg['back_id'])}
        if self.ids['top']==self.ids['back']:raise ValueError('Marker IDs must differ')
        self.preference=cfg.get('camera_preference',{}).get(camera,'larger')
        if self.preference not in ('larger','smaller','top','back'):raise ValueError('Invalid preference')
        self.offsets=cfg.get('reference_offset_px',{}).get(camera,{})
        self.require_calibration=bool(cfg.get('require_reference_calibration',True))
        self.min_side=float(cfg.get('min_marker_side_px',8))
    def detect(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        corners,ids,_=self.detector.detectMarkers(gray)
        candidates=[]
        if ids is not None:
            for c,identifier in zip(corners,ids.flatten()):
                identifier=int(identifier)
                side=next((k for k,v in self.ids.items() if v==identifier),None)
                if side is None:continue
                pts=np.asarray(c,dtype=np.float32).reshape(4,2)
                edges=np.linalg.norm(pts-np.roll(pts,-1,axis=0),axis=1)
                if min(edges)<self.min_side:continue
                area=abs(cv2.contourArea(pts))
                candidates.append((side,identifier,pts,area))
        if not candidates:return MarkerResult()
        if self.preference in ('top','back'):
            candidates.sort(key=lambda c:(c[0]!=self.preference,-c[3]))
        else:
            candidates.sort(key=lambda c:c[3],reverse=self.preference=='larger')
        side,identifier,pts,area=candidates[0]
        center=pts.mean(axis=0)
        offset=self.offsets.get(side)
        valid=offset is not None and len(offset)==2
        if self.require_calibration and not valid:
            return MarkerResult(False,marker_id=identifier,side=side,area_px2=area,corners=pts,reference_valid=False)
        dx,dy=map(float,offset if valid else (0,0))
        return MarkerResult(True,float(center[0]+dx),float(center[1]+dy),identifier,side,area,pts,valid)
