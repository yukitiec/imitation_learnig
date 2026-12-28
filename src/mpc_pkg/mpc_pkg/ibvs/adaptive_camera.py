"""Canonical camera-row selection, no synthetic zero measurements."""
import numpy as np
CAMERAS=('cam1','cam2')

def required_cameras(mode,available):
 available=tuple(c for c in CAMERAS if c in available)
 if mode=='both':return available if len(available)==2 else ()
 if mode=='either':return available
 if mode in CAMERAS:return (mode,) if mode in available else ()
 raise ValueError('required_cam_ibvs must be both/either/cam1/cam2')

def rows(cameras):
  return [i for c in cameras for i in (2*CAMERAS.index(c),2*CAMERAS.index(c)+1)]

def parse_points(data,object_name):
 result={}
 for c in CAMERAS:
  obj=data.get(c,{}).get(object_name,{})
  if obj.get('found') and obj.get('x') is not None and obj.get('y') is not None:
   point=np.array([obj['x'],obj['y']],float)
   if np.isfinite(point).all():result[c]=point
 return result

def parse_targets(data):
 result={}
 for c in CAMERAS:
  if c in data:
   point=np.array([data[c]['x'],data[c]['y']],float)
   if point.shape==(2,) and np.isfinite(point).all():result[c]=point
 return result

def vector(points):
 result=np.full(4,np.nan)
 for c,p in points.items():result[rows((c,))]=p
 return result
