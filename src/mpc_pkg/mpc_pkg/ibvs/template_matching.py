"""IBVS Step 2.1.2: cached greedy ZNCC with periodic global verification.

One detection per class. Racket image center is NOT its physical CoM.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

@dataclass(frozen=True)
class Detection:
    object_id: str
    found: bool
    score: float
    x: float = float('nan')
    y: float = float('nan')
    width: int = 0
    height: int = 0
    template: str = ''
    search_mode: str = ''
    @property
    def center(self):
        return (self.x+self.width/2, self.y+self.height/2) if self.found else (float('nan'),float('nan'))

@dataclass(frozen=True)
class Template:
    name: str
    image: np.ndarray
    width: int
    height: int

class TemplateMatcher:
    def __init__(self, template_root: str | Path, threshold: float = .7,
                 mode_detection: str = 'ROI_BASED', scale_search: float = 3.,
                 use_cropped: bool = True, *, greedy: bool = True,
                 verify_interval: int = 15, max_center_jump_factor: float = 2.,
                 min_score_margin: float = 0., objects: tuple[str, ...] = ('ball', 'racket'), search_roi=None, frame_lost: int = 3):
        if not -1 <= threshold <= 1 or scale_search < 1 or verify_interval < 1 or max_center_jump_factor <= 0 or min_score_margin < 0:
            raise ValueError('Invalid matching parameters')
        self.threshold=float(threshold);self.mode=mode_detection.upper()
        if self.mode not in ('ROI_BASED','HOLISTIC'):raise ValueError('Invalid mode_detection')
        self.scale_search=float(scale_search);self.greedy=bool(greedy)
        self.verify_interval=int(verify_interval);self.max_jump=float(max_center_jump_factor)
        self.min_score_margin=float(min_score_margin)
        if isinstance(frame_lost, bool) or int(frame_lost) != frame_lost or frame_lost < 1:
            raise ValueError('frame_lost must be a positive integer')
        self.frame_lost = int(frame_lost)
        root=Path(template_root)
        if use_cropped and (root/'cropped').is_dir():root=root/'cropped'
        self.templates={};self.previous={};self.last_template={};self.frames={}
        self.original_templates = {}
        if not objects or any(label not in ('ball', 'racket') for label in objects):
            raise ValueError('objects must contain ball and/or racket')
        for label in dict.fromkeys(objects):
            bank=[]
            for file in sorted((root/label).glob('*.png')):
                if not file.is_file():continue
                image=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
                if image is None or min(image.shape)<3 or image.std()<1e-6:continue
                h,w=image.shape;bank.append(Template(file.name,image,w,h))
            if not bank:raise FileNotFoundError(f'No usable PNG templates: {root/label}')
            self.templates[label]=bank
            # Immutable disk-loaded originals, unaffected by BGS replacement.
            self.original_templates[label]=tuple(bank)
        self.search_roi=search_roi
        self.reset()

    def reset(self):
        self.previous={k:None for k in self.templates}
        self.last_template={k:None for k in self.templates}
        self.frames={k:0 for k in self.templates}
        self.consecutive_lost={k:0 for k in self.templates}

    def _record_detection(self, label, det, template):
        if det.found:
            self.consecutive_lost[label] = 0
            self.last_template[label] = template
            self.previous[label] = det
            return
        self.previous[label] = None
        self.consecutive_lost[label] += 1
        if self.consecutive_lost[label] >= self.frame_lost:
            # Restore every original candidate, not just the last preferred one.
            # In-memory BGS-updated templates are discarded without touching PNGs.
            self.templates[label] = list(self.original_templates[label])
            self.last_template[label] = None
            self.consecutive_lost[label] = 0

    def _match(self, gray, label, region, *, exhaustive=False):
        x0,y0,x1,y1=region; crop=gray[y0:y1,x0:x1]
        bank=self.templates[label]
        preferred=self.last_template[label]
        ordered=([preferred] if preferred is not None else [])+[t for t in bank if t is not preferred]
        best=None
        for template in ordered:
            if template.width>crop.shape[1] or template.height>crop.shape[0]:continue
            scores=cv2.matchTemplate(crop,template.image,cv2.TM_CCOEFF_NORMED)
            _,score,_,loc=cv2.minMaxLoc(scores)
            if not np.isfinite(score):continue
            det=Detection(label,score>=self.threshold+self.min_score_margin,float(score),
                          float(x0+loc[0]),float(y0+loc[1]),template.width,template.height,
                          template.name,'HOLISTIC' if x0==y0==0 and x1==gray.shape[1] and y1==gray.shape[0] else 'ROI_BASED')
            if best is None or det.score>best.score:best=det
            if self.greedy and not exhaustive and det.found:
                return det,template
        if best is None:return Detection(label,False,float('nan')),None
        return best,next(t for t in bank if t.name==best.template)

    def detect(self,frame,label):
        if label not in self.templates:raise ValueError(label)
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale or BGR image')
        h,w=gray.shape;full=(0,0,w,h)
        if self.search_roi is not None:
            top,left,width,height=map(int,self.search_roi)
            full=(max(0,left),max(0,top),min(w,left+width),min(h,top+height))
            if full[2]<=full[0] or full[3]<=full[1]:
                missing=Detection(label,False,float('nan'))
                self._record_detection(label,missing,None)
                return missing
        prior=self.previous[label];self.frames[label]+=1
        verify=self.frames[label]%self.verify_interval==0
        region=full
        if self.mode=='ROI_BASED' and prior is not None and not verify:
            cx,cy=prior.center;rw=prior.width*self.scale_search;rh=prior.height*self.scale_search
            region=(max(full[0],int(np.floor(cx-rw/2))),max(full[1],int(np.floor(cy-rh/2))),
                    min(full[2],int(np.ceil(cx+rw/2))),min(full[3],int(np.ceil(cy+rh/2))))
        if region[2]<=region[0] or region[3]<=region[1]:region=full
        det,templ=self._match(gray,label,region,exhaustive=verify)
        if prior is not None and det.found and region!=full:
            jump=np.hypot(det.center[0]-prior.center[0],det.center[1]-prior.center[1])
            if jump>self.max_jump*max(prior.width,prior.height):
                det=Detection(label,False,det.score)
        if not det.found and region!=full:
            det,templ=self._match(gray,label,full,exhaustive=True)
        self._record_detection(label,det,templ)
        return det

    def detect_all(self,frame):
        return {label:self.detect(frame,label) for label in self.templates}
