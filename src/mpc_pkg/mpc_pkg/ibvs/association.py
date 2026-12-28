"""Hungarian MOT with gated position, shape and five-frame static suppression."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

@dataclass
class Track:
    id: int
    box: tuple
    score: float
    history: deque = field(default_factory=lambda: deque(maxlen=5))
    misses: int = 0
    hits: int = 1
    velocity: tuple = (0., 0.)
    @property
    def center(self):
        x,y,w,h=self.box
        return np.array([x+w/2,y+h/2],float)

class BallMOT:
    def __init__(self, *, max_distance=65., max_misses=3, min_hits=2,
                 frame_past_mot=5, pixel_static_mot=10., max_tracks=20):
        self.max_distance=float(max_distance)
        self.max_misses=int(max_misses)
        self.min_hits=int(min_hits)
        self.frame_past=int(frame_past_mot)
        self.static_px=float(pixel_static_mot)
        self.max_tracks=int(max_tracks)
        if min(self.max_distance,self.frame_past,self.max_tracks,self.min_hits)<=0 or self.max_misses<0:
            raise ValueError('Invalid MOT settings')
        self.tracks={};self.next_id=1
    def reset(self):
        self.tracks.clear();self.next_id=1
    def update(self, detections):
        detections=[d for d in detections if len(d['bbox'])==4 and d['bbox'][2]>0 and d['bbox'][3]>0]
        ids=list(self.tracks)
        costs=np.full((len(ids),len(detections)),1e9)
        for i,k in enumerate(ids):
            t=self.tracks[k]; pred=t.center+np.asarray(t.velocity)
            for j,d in enumerate(detections):
                x,y,w,h=map(float,d['bbox']); center=np.array([x+w/2,y+h/2])
                dist=float(np.linalg.norm(pred-center))
                ow,oh=t.box[2:]; ratio=(w/h)/(ow/oh)
                shape=abs(np.log(max(ratio,1e-8)))
                size=abs(np.log(max((w*h)/(ow*oh),1e-8)))
                if dist<=self.max_distance and shape<1.2 and size<1.5:
                    costs[i,j]=(dist/self.max_distance)**2+0.1*size*max(ratio,1/ratio)+0.1*shape
        matched=set(); assigned=set()
        if costs.size:
            rows,cols=linear_sum_assignment(costs)
            for i,j in zip(rows,cols):
                if costs[i,j]>=1e8:continue
                t=self.tracks[ids[i]]; old=t.center.copy()
                t.box=tuple(map(float,detections[j]['bbox']));t.score=float(detections[j]['score'])
                t.velocity=tuple(0.5*np.asarray(t.velocity)+0.5*(t.center-old))
                t.history.append(t.center.copy());t.hits+=1;t.misses=0
                matched.add(ids[i]);assigned.add(j)
        for k in ids:
            if k not in matched:self.tracks[k].misses+=1
        for j,d in enumerate(detections):
            if j in assigned or len(self.tracks)>=self.max_tracks:continue
            t=Track(self.next_id,tuple(map(float,d['bbox'])),float(d['score']))
            t.history=deque([t.center.copy()],maxlen=self.frame_past)
            self.tracks[t.id]=t;self.next_id+=1
        for k,t in list(self.tracks.items()):
            if t.misses>self.max_misses:
                del self.tracks[k];continue
            if len(t.history)==self.frame_past:
                motion=float(np.max(np.linalg.norm(np.stack(t.history)-t.history[0],axis=1)))
                if motion<self.static_px:del self.tracks[k]
        return [{'track_id':t.id,'bbox':list(t.box),'x':float(t.center[0]),
                 'y':float(t.center[1]),'score':t.score,'hits':t.hits,
                 'misses':t.misses,'confirmed':t.hits>=self.min_hits}
                for t in self.tracks.values() if t.misses==0]
