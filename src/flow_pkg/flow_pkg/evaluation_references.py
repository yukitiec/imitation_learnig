"""Independent GELLO/robot reference selection and trajectory derivatives."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

@dataclass(frozen=True)
class References:
    action_prediction: str = 'q_gello'
    joint_angle_reconstruction: str = 'q_robot'
    acceleration: str = 'q_gello'

    @classmethod
    def from_dict(cls, raw):
        value=cls(**(raw or {}))
        if any(getattr(value,k) not in ('q_gello','q_robot') for k in vars(value)):
            raise ValueError('References must be q_gello or q_robot')
        return value

def raw_trajectories(root: Path, episode: int):
    path=Path(root)/f'episode_{episode:06d}'/'data.csv'
    with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    if len(rows)<3: raise ValueError(f'Insufficient raw rows: {path}')
    names=rows[0]
    tk=next((k for k in ('elapsed_time','time') if k in names),None)
    if tk is None: raise ValueError(f'Missing time column: {path}')
    t=np.array([float(r[tk]) for r in rows])
    sources={}
    for name in ('q_robot','q_gello'):
        cols=[f'{name}_{i}' for i in range(6)]
        if not all(c in names for c in cols): raise ValueError(f'Missing {name} columns: {path}')
        sources[name]=np.array([[float(r[c]) for c in cols] for r in rows])
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid timestamps')
    if any(not np.isfinite(x).all() for x in sources.values()):raise ValueError('Nonfinite joints')
    return t,sources

def derivative(values,t):
    return np.gradient(values,t,axis=0,edge_order=2)

def filtered_velocity(q,t,cutoff):
    v=derivative(q,t)
    if cutoff is None or float(cutoff)<=0:return v
    fs=1/np.median(np.diff(t))
    if float(cutoff)>=fs/2:raise ValueError('Cutoff must be below Nyquist')
    sos=butter(2,float(cutoff),btype='lowpass',fs=fs,output='sos')
    if len(v)<16:raise ValueError('Too few frames for zero-phase filter')
    return sosfiltfilt(sos,v,axis=0)

def integrate(initial,vel,t):
    out=np.empty_like(vel,dtype=float);out[0]=initial
    out[1:]=initial+np.cumsum((vel[1:]+vel[:-1])*.5*np.diff(t)[:,None],axis=0)
    return out
