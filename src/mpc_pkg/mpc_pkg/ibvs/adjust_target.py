"""Closest point on a fitted image-space curve to the current racket pixel."""
import numpy as np


def closest_point(model, racket, image_shape=None, count=240):
    if not model:
        return None
    origin = np.asarray(model['origin'], float)
    scale = np.asarray(model['scale'], float)
    r = np.asarray(racket, float)
    if r.shape != (2,) or not np.isfinite(r).all():
        return None
    lo, hi = model['range_u']
    # Restrict extrapolation: no target far outside observed flight segment.
    margin = min(40., max(5., (hi-lo)*.2))
    us = np.linspace(lo-margin, hi+margin, count)
    if model['kind'] == 'parabolic':
        a,b,c = model['coefficients']
        x = (us-origin[0])/scale[0]
        vs = (a*x*x+b*x+c)*scale[1]+origin[1]
        pts = np.column_stack([us, vs])
    else:
        # Sample implicit conic via marching squares, avoiding branch ambiguity.
        import cv2
        w,h = image_shape if image_shape else (1280,1024)
        w,h = int(w),int(h)
        if w<2 or h<2 or w*h>4000000:
            return None
        gx,gy=np.meshgrid(np.arange(w),np.arange(h))
        x=(gx-origin[0])/scale[0];y=(gy-origin[1])/scale[1]
        a,b,c,d,e,f=model['coefficients']
        z=a*x*x+b*x*y+c*y*y+d*x+e*y+f
        mask=(z>0).astype(np.uint8)*255
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        pts=np.concatenate([t.reshape(-1,2) for t in contours if len(t)>4],axis=0) if any(len(t)>4 for t in contours) else np.empty((0,2))
        pts=pts[(pts[:,0]>=lo-margin)&(pts[:,0]<=hi+margin)]
    if len(pts)==0:
        return None
    pts=pts[np.isfinite(pts).all(axis=1)]
    if image_shape:
        w,h=image_shape
        pts=pts[(pts[:,0]>=0)&(pts[:,0]<w)&(pts[:,1]>=0)&(pts[:,1]<h)]
    if not len(pts):
        return None
    point=pts[np.argmin(np.sum((pts-r)**2,axis=1))]
    return [float(point[0]),float(point[1])]
