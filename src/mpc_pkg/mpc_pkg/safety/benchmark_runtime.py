"""Reproducible offline latency benchmark of the runtime query path."""
from __future__ import annotations
import argparse,csv,json,platform
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import yaml
from scipy.stats import qmc
from .model import Robot
from .runtime_collision import RuntimeCollisionChecker


def stats_ms(values):
    a=np.asarray(values,dtype=np.float64)/1e6
    if not len(a):raise ValueError('No timing samples')
    return {'p1_ms':float(np.percentile(a,1)),
            'mean_ms':float(np.mean(a)),
            'median_ms':float(np.median(a)),
            'q3_ms':float(np.percentile(a,75)),
            'p99_ms':float(np.percentile(a,99)),
            'max_ms':float(np.max(a)),
            'min_ms':float(np.min(a))}

def run_benchmark(cfg,output,source=None,n=2048,warmup=100,seed=42,repeat=1):
    if n<1 or warmup<0 or repeat<1:raise ValueError('Invalid benchmark sizes')
    robot=Robot(cfg)
    checker=RuntimeCollisionChecker(robot,cfg)
    if source:
        with np.load(source,allow_pickle=False) as f:qs=np.asarray(f['q'],dtype=float)
        if qs.ndim!=2 or qs.shape[1]!=6 or not len(qs):raise ValueError('NPZ q must be (N,6)')
        if not np.isfinite(qs).all():raise ValueError('Nonfinite q')
        qs=qs[np.arange(n)%len(qs)]
        sample_source=str(source)
    else:
        sampler=qmc.Sobol(d=6,scramble=True,seed=seed)
        qs=qmc.scale(sampler.random(n),robot.lower,robot.upper)
        sample_source='scrambled_sobol'
    # Warm-up uses same distribution and does not enter reported timings.
    for i in range(warmup):checker.check(qs[i%len(qs)])
    records=[]
    for r in range(repeat):
        for i,q in enumerate(qs):
            result=checker.check(q)
            records.append({'repeat':r,'sample':i,'label':result.label,
                'safe':int(result.safe),'elapsed_ns':result.elapsed_ns,
                'fk_ns':result.fk_ns,'environment_ns':result.environment_ns,
                'self_ns':result.self_ns,'obstacle_ns':result.obstacle_ns,
                'environment_clearance_m':result.environment_clearance,
                'self_distance_m':result.self_distance,
                'obstacle_distance_m':result.obstacle_distance})
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    with (out/'runtime_latency_samples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    summary={
        'n_queries':len(records),'warmup_queries':warmup,'repeat':repeat,
        'sample_source':sample_source,'seed':seed,
        'robot_collision_geoms':len(checker.offline.geomids),
        'self_pairs':len(checker.offline.pairs),
        'obstacle_pairs':len(checker.obstacle_pairs),
        'safe_queries':sum(x['safe'] for x in records),
        'dangerous_queries':sum(not x['safe'] for x in records),
        'timings':{name:stats_ms([x[name] for x in records]) for name in
                   ('elapsed_ns','fk_ns','environment_ns','self_ns','obstacle_ns')},
        'system':{'platform':platform.platform(),'python':platform.python_version()},
        'interpretation':'Python sequential static-query latency, not hard real-time worst-case execution time.'}
    (out/'runtime_latency_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(description='Benchmark UR5e runtime collision queries')
    p.add_argument('--config',required=True)
    p.add_argument('--output',default='/gello/outputs/offline_safety/runtime_benchmark')
    p.add_argument('--npz',default=None)
    p.add_argument('--samples',type=int,default=2048)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    with open(a.config) as f:cfg=yaml.safe_load(f)
    summary=run_benchmark(cfg,a.output,a.npz,a.samples,a.warmup,a.seed,a.repeat)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
