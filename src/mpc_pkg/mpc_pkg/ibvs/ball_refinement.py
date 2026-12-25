"""Fixed-first-frame background subtraction within the template-centered search area."""
import cv2
import numpy as np
from dataclasses import replace


def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);r=min(a[0]+a[2],b[0]+b[2]);d=min(a[1]+a[3],b[1]+b[3])
    overlap=max(0,r-x)*max(0,d-y)
    return overlap/max(1,a[2]*a[3]+b[2]*b[3]-overlap)


class BallRefiner:
    def __init__(self,scale=3.,threshold=.25,replace_template=False):
        if scale<=1 or not 0<=threshold<=1:raise ValueError('Invalid BGS settings')
        self.scale=float(scale);self.threshold=float(threshold)
        self.replace_template=bool(replace_template)
        self.baseline=None

    def refine(self,image,det,roi,matcher):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
        if self.baseline is None:
            self.baseline=gray.copy();return det,False
        if not det.found:return det,False
        h,w=gray.shape;top,left,rw,rh=roi
        cx,cy=det.center;sw=det.width*self.scale;sh=det.height*self.scale
        x0=max(left,int(cx-sw/2));y0=max(top,int(cy-sh/2))
        x1=min(left+rw,w,int(cx+sw/2));y1=min(top+rh,h,int(cy+sh/2))
        if x1<=x0 or y1<=y0:return det,False
        diff=cv2.absdiff(gray[y0:y1,x0:x1],self.baseline[y0:y1,x0:x1])
        _,mask=cv2.threshold(diff,15,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        original=(det.x,det.y,det.width,det.height)
        candidates=[]
        for contour in contours:
            x,y,bw,bh=cv2.boundingRect(contour)
            if bw<3 or bh<3:continue
            bbox=(x+x0,y+y0,bw,bh)
            overlap=iou(original,bbox)
            if overlap>=self.threshold:candidates.append((overlap,bbox))
        if not candidates:return det,False
        _,(x,y,bw,bh)=max(candidates,key=lambda pair:pair[0])
        updated=replace(det,x=float(x),y=float(y),width=bw,height=bh)
        if self.replace_template:
            patch=gray[y:y+bh,x:x+bw].copy()
            if patch.size and patch.std()>1e-6:
                # Replace only the currently preferred template, never the entire bank.
                label=det.object_id;old=matcher.last_template.get(label)
                if old is not None:
                    from .template_matching import Template
                    new=Template(old.name,patch,bw,bh)
                    matcher.templates[label]=[new if t is old else t for t in matcher.templates[label]]
                    matcher.last_template[label]=new
        matcher.previous[det.object_id]=updated
        return updated,True
