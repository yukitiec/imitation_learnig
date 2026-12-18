"""Wrench metrics with explicit physical units, event windows and alignment."""
from __future__ import annotations
import numpy as np


def summarize(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Empty or nonfinite metric')
    return {'count': int(len(a)), 'min': float(a.min()),
            'q1': float(np.quantile(a, .25)), 'median': float(np.median(a)),
            'q3': float(np.quantile(a, .75)), 'max': float(a.max()),
            'mae': float(np.mean(np.abs(a))), 'rmse': float(np.sqrt(np.mean(a*a)))}


def evaluate_wrench(times, predicted, measured, hit_time, window=.5):
    t = np.asarray(times, dtype=float)
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(measured, dtype=float)
    if p.shape != y.shape or p.shape != (len(t), 6):
        raise ValueError('Wrench must have shape [T,6]')
    if not np.isfinite(p).all() or not np.isfinite(y).all() or not np.all(np.diff(t)>0):
        raise ValueError('Invalid wrench/timestamps')
    results = {}
    for name, mask in [('overall', np.ones(len(t), dtype=bool)),
                       ('impact_pm0p5s', np.abs(t-hit_time) <= window)]:
        if not mask.any():
            raise ValueError(f'No samples in {name}')
        delta = p[mask]-y[mask]
        results[name] = {
            'force_norm_error_N': summarize(np.linalg.norm(delta[:,:3],axis=1)),
            'torque_norm_error_Nm': summarize(np.linalg.norm(delta[:,3:],axis=1)),
            'force_component_error_N': [summarize(delta[:,j]) for j in range(3)],
            'torque_component_error_Nm': [summarize(delta[:,j]) for j in range(3,6)],
        }
    mask = np.abs(t-hit_time) <= window
    impact_t = t[mask]
    peak = {}
    for name, section, units in [('force',slice(0,3),'N'),('torque',slice(3,6),'Nm')]:
        pred_norm = np.linalg.norm(p[mask,section],axis=1)
        true_norm = np.linalg.norm(y[mask,section],axis=1)
        ip, iy = int(np.argmax(pred_norm)), int(np.argmax(true_norm))
        peak[name] = {'predicted_magnitude':float(pred_norm[ip]),
                      'measured_magnitude':float(true_norm[iy]),
                      'signed_magnitude_error':float(pred_norm[ip]-true_norm[iy]),
                      'absolute_magnitude_error':float(abs(pred_norm[ip]-true_norm[iy])),
                      'predicted_time_s':float(impact_t[ip]),
                      'measured_time_s':float(impact_t[iy]),
                      'signed_timing_error_s':float(impact_t[ip]-impact_t[iy]),
                      'absolute_timing_error_s':float(abs(impact_t[ip]-impact_t[iy])),
                      'units':units}
    results['impact_peaks'] = peak
    return results
