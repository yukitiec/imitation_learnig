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
                 min_score_margin: float = 0., objects: tuple[str, ...] = ('ball', 'racket')):
        if not -1 <= threshold <= 1 or scale_search < 1 or verify_interval < 1 or max_center_jump_factor <= 0 or min_score_margin < 0:
            raise ValueError('Invalid matching parameters')
        self.threshold=float(threshold);self.mode=mode_detection.upper()
        if self.mode not in ('ROI_BASED','HOLISTIC'):raise ValueError('Invalid mode_detection')
        self.scale_search=float(scale_search);self.greedy=bool(greedy)
        self.verify_interval=int(verify_interval);self.max_jump=float(max_center_jump_factor)
        self.min_score_margin=float(min_score_margin)
        root=Path(template_root)
        if use_cropped and (root/'cropped').is_dir():root=root/'cropped'
        self.templates={};self.previous={};self.last_template={};self.frames={}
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
        self.reset()

    def reset(self):
        self.previous={k:None for k in self.templates}
        self.last_template={k:None for k in self.templates}
        self.frames={k:0 for k in self.templates}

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
        prior=self.previous[label];self.frames[label]+=1
        verify=self.frames[label]%self.verify_interval==0
        region=full
        if self.mode=='ROI_BASED' and prior is not None and not verify:
            cx,cy=prior.center;rw=prior.width*self.scale_search;rh=prior.height*self.scale_search
            region=(max(0,int(np.floor(cx-rw/2))),max(0,int(np.floor(cy-rh/2))),
                    min(w,int(np.ceil(cx+rw/2))),min(h,int(np.ceil(cy+rh/2))))
        det,templ=self._match(gray,label,region,exhaustive=verify)
        if prior is not None and det.found and region!=full:
            jump=np.hypot(det.center[0]-prior.center[0],det.center[1]-prior.center[1])
            if jump>self.max_jump*max(prior.width,prior.height):
                det=Detection(label,False,det.score)
        if not det.found and region!=full:
            det,templ=self._match(gray,label,full,exhaustive=True)
        self.previous[label]=det if det.found else None
        if det.found:self.last_template[label]=templ
        return det

    def detect_all(self,frame):
        return {label:self.detect(frame,label) for label in self.templates}

    def detect_candidates(self, frame, label='ball', max_candidates=10, nms_iou=0.35):
        """Extract multiple above-threshold local ZNCC maxima inside saved ROI."""
        if label not in self.templates:raise ValueError(label)
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        h,w=gray.shape[:2]
        if self.search_roi is None:raise RuntimeError('Explicit search ROI required for MOT')
        top,left,rw,rh=map(int,self.search_roi)
        x0,y0,x1,y1=max(0,left),max(0,top),min(w,left+rw),min(h,top+rh)
        if x1<=x0 or y1<=y0:return []
        crop=gray[y0:y1,x0:x1]; proposals=[]
        for t in self.templates[label]:
            if t.width>crop.shape[1] or t.height>crop.shape[0]:continue
            response=cv2.matchTemplate(crop,t.image,cv2.TM_CCOEFF_NORMED)
            peaks=(response>=self.threshold+self.min_score_margin)
            peaks &= response>=cv2.dilate(response,np.ones((3,3),np.uint8))-1e-6
            ys,xs=np.where(peaks)
            if len(xs)>max_candidates*10:
                order=np.argsort(response[ys,xs])[-max_candidates*10:]
                xs,ys=xs[order],ys[order]
            for x,y in zip(xs,ys):
                proposals.append(Detection(label,True,float(response[y,x]),float(x0+x),float(y0+y),t.width,t.height,t.name,'ROI_BASED'))
        proposals.sort(key=lambda d:d.score,reverse=True)
        selected=[]
        for d in proposals:
            def iou(a,b):
                x0=max(a.x,b.x);y0=max(a.y,b.y)
                x1=min(a.x+a.width,b.x+b.width);y1=min(a.y+a.height,b.y+b.height)
                inter=max(0,x1-x0)*max(0,y1-y0)
                return inter/max(1,a.width*a.height+b.width*b.height-inter)
            if all(iou(d,s)<nms_iou for s in selected):selected.append(d)
            if len(selected)>=max_candidates:break
        return selected
