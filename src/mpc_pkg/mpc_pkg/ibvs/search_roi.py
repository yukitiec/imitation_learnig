"""Persist a manually selected per-camera search ROI in top,left,width,height CSV."""
import csv
from pathlib import Path
import cv2


def load_roi(path, camera):
    path=Path(path)
    if not path.exists():return None
    with path.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        if row.get('camera',camera)==camera:
            vals=tuple(int(row[k]) for k in ('top','left','width','height'))
            if min(vals[:2])<0 or min(vals[2:])<=0:raise ValueError('Invalid search ROI')
            return vals
    return None


def save_roi(path,camera,roi):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    if path.exists():
        with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
    rows=[r for r in rows if r.get('camera')!=camera]
    rows.append(dict(camera=camera,top=roi[0],left=roi[1],width=roi[2],height=roi[3]))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['camera','top','left','width','height'])
        writer.writeheader();writer.writerows(rows)


def select_roi(frame,camera,path):
    # Must be invoked outside the camera worker, in an interactive GUI session.
    x,y,w,h=map(int,cv2.selectROI('Select '+camera+' ball search ROI',frame,False,False))
    cv2.destroyWindow('Select '+camera+' ball search ROI')
    if w<=0 or h<=0:raise RuntimeError('ROI selection cancelled')
    roi=(y,x,w,h);save_roi(path,camera,roi)
    return roi
