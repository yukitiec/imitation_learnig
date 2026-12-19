"""Physical wrench forecast metrics and impact peak diagnostics.

Only compares forecasts for the same lead time (t+1). Peak timing is
measured from the sampled prediction series, not from unobserved samples.
"""
from __future__ import annotations
import numpy as np

AXES=('fx','fy','fz','tx','ty','tz')

def describe(values):
    a=np.asarray(values,dtype=float).reshape(-1)
    if not a.size or not np.isfinite(a).all():raise ValueError('Empty/nonfinite wrench errors')
    return {'count':int(a.size),'q1':float(np.quantile(a,.25)),
            'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),
            'q4_max':float(a.max()),'mean':float(a.mean()),
            'mae':float(np.abs(a).mean()),'rmse':float(np.sqrt(np.square(a).mean()))}

def evaluate_wrench(times,predicted,measured,hit_time,window=.5):
    t=np.asarray(times,dtype=float);p=np.asarray(predicted,dtype=float);y=np.asarray(measured,dtype=float)
    if t.ndim!=1 or p.shape!=y.shape or p.shape!=(len(t),6):raise ValueError('Expected time [T], wrench [T,6]')
    if not np.isfinite(t).all() or not np.isfinite(p).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid wrench series/timestamps')
    results={}
    for name,mask in [('overall',np.ones(len(t),bool)),('impact_pm0p5s',np.abs(t-hit_time)<=window)]:
        if not mask.any():raise ValueError(f'No samples in {name}')
        d=p[mask]-y[mask]
        results[name]={'force_norm_error_N':describe(np.linalg.norm(d[:,:3],axis=1)),
                       'torque_norm_error_Nm':describe(np.linalg.norm(d[:,3:],axis=1)),
                       'components':{axis:describe(d[:,j]) for j,axis in enumerate(AXES)}}
    mask=np.abs(t-hit_time)<=window
    peaks={}
    for label,sl,unit in [('force',slice(0,3),'N'),('torque',slice(3,6),'Nm')]:
        a=np.linalg.norm(p[mask,sl],axis=1);b=np.linalg.norm(y[mask,sl],axis=1)
        tt=t[mask];i=int(a.argmax());j=int(b.argmax())
        peaks[label]={'predicted_magnitude':float(a[i]),'measured_magnitude':float(b[j]),
            'signed_magnitude_error':float(a[i]-b[j]),'absolute_magnitude_error':float(abs(a[i]-b[j])),
            'predicted_time_s':float(tt[i]),'measured_time_s':float(tt[j]),
            'signed_timing_error_s':float(tt[i]-tt[j]),
            'absolute_timing_error_s':float(abs(tt[i]-tt[j])),'unit':unit}
    results['impact_peaks']=peaks
    return results
