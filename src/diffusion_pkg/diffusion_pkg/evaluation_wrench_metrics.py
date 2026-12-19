"""Wrench diagnostics with separate force and torque units."""
import numpy as np

def summary(values):
    x=np.asarray(values,dtype=float).reshape(-1)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid wrench samples')
    return dict(n=len(x),q1=float(np.quantile(x,.25)),median=float(np.median(x)),q3=float(np.quantile(x,.75)),maximum=float(x.max()),mae=float(np.mean(np.abs(x))),rmse=float(np.sqrt(np.mean(x*x))))

def wrench_metrics(times,predicted,target,hit_time):
    times=np.asarray(times);p=np.asarray(predicted);y=np.asarray(target)
    if p.shape!=y.shape or p.shape!=(len(times),6): raise ValueError('Expected aligned [T,6] wrench')
    result={}
    for name,mask in [('overall',np.ones(len(times),bool)),('impact_pm0p5s',np.abs(times-hit_time)<=.5)]:
        if not mask.any(): raise ValueError('Empty impact window')
        d=p[mask]-y[mask]
        result[name]={'force_error_N':summary(np.linalg.norm(d[:,:3],axis=1)),
                      'torque_error_Nm':summary(np.linalg.norm(d[:,3:],axis=1))}
    mask=np.abs(times-hit_time)<=.5
    for name,sl in [('force',slice(0,3)),('torque',slice(3,6))]:
        a=np.linalg.norm(p[mask,sl],axis=1);b=np.linalg.norm(y[mask,sl],axis=1)
        ia=int(a.argmax());ib=int(b.argmax());t=times[mask]
        result[name+'_peak']={'magnitude_abs_error':float(abs(a[ia]-b[ib])),
                              'timing_abs_error_s':float(abs(t[ia]-t[ib]))}
    return result
