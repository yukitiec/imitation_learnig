"""Joint-space Sobol exploration, adaptive boundary refinement and 6D pose IK."""
import numpy as np
from scipy.stats import qmc
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .collision import CollisionChecker

def evaluate_samples(robot,checker,qs):
    out={'q':[],'tcp_pose':[],'tip_position':[],'bottom_position':[],
         'safe':[],'label':[],'environment_clearance':[],'self_distance':[],'collision_pair':[]}
    for q in qs:
        v=checker.evaluate(q)
        for k,value in [('q',q),('tcp_pose',v['tcp']),('tip_position',v['tip']),
                        ('bottom_position',v['bottom']),('safe',v['safe']),('label',v['label']),
                        ('environment_clearance',v['environment_clearance']),
                        ('self_distance',v['self_distance']),('collision_pair',v['pair'])]:out[k].append(value)
    return {k:np.asarray(v) for k,v in out.items()}

def combine(a,b):return {k:np.concatenate([a[k],b[k]],axis=0) for k in a}

def refine(robot,checker,results,count,rng):
    """Interpolate opposite-label nearby samples; local search is not certification."""
    from scipy.spatial import cKDTree
    if count<=0:return results
    norm=(results['q']-robot.lower)/(robot.upper-robot.lower)
    safe=np.flatnonzero(results['safe']);bad=np.flatnonzero(~results['safe'])
    if not len(safe) or not len(bad):return results
    tree=cKDTree(norm[bad]);_,indices=tree.query(norm[safe],k=1)
    sidx=safe; bidx=bad[indices]
    distances=np.linalg.norm(norm[sidx]-norm[bidx],axis=1)
    selected=np.argsort(distances)[:min(len(distances),max(1,count))]
    new=[]
    for k in range(count):
        j=selected[k%len(selected)]
        alpha=rng.uniform(0.25,0.75)
        q=(1-alpha)*results['q'][sidx[j]]+alpha*results['q'][bidx[j]]
        new.append(np.clip(q,robot.lower,robot.upper))
    return combine(results,evaluate_samples(robot,checker,np.asarray(new)))

def ik(robot,target,seed,position_tolerance=0.005,orientation_tolerance=0.05,max_nfev=120):
    """Pose is [x,y,z,rotvec_x,rotvec_y,rotvec_z] in world frame."""
    target=np.asarray(target,float);goal=Rotation.from_rotvec(target[3:])
    def residual(q):
        robot.set_q(q);actual=robot.pose()
        delta=(goal*Rotation.from_rotvec(actual[3:]).inv()).as_rotvec()
        return np.r_[actual[:3]-target[:3],0.15*delta]
    fit=least_squares(residual,np.clip(seed,robot.lower,robot.upper),bounds=(robot.lower,robot.upper),
                      max_nfev=max_nfev,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    robot.set_q(fit.x);actual=robot.pose()
    pe=np.linalg.norm(actual[:3]-target[:3]);oe=np.linalg.norm((goal*Rotation.from_rotvec(actual[3:]).inv()).as_rotvec())
    return fit.x,pe<=position_tolerance and oe<=orientation_tolerance,pe,oe

def run(robot,cfg):
    checker=CollisionChecker(robot,cfg);s=cfg['search'];seed=int(s.get('seed',42));rng=np.random.default_rng(seed)
    n=int(s.get('joint_samples',4096));nref=int(s.get('refinement_samples',1024))
    if n<1 or nref<0:raise ValueError('Invalid sample counts')
    sampler=qmc.Sobol(d=6,scramble=True,seed=seed)
    with __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore',UserWarning)
        unit=sampler.random(n)
    qs=qmc.scale(unit,robot.lower,robot.upper)
    results=evaluate_samples(robot,checker,qs)
    results=refine(robot,checker,results,nref,rng)
    # Sample reachable 6D target poses by perturbing FK poses from random seeds.
    # Solve IK; retain multiple branches if sampled. No claim of complete task-space coverage.
    pose_n=int(s.get('task_pose_samples',256));pose_q=[];targets=[];success=[];poserr=[];orierr=[]
    for _ in range(pose_n):
        base=qs[rng.integers(len(qs))];robot.set_q(base);target=robot.pose()
        target[:3]+=rng.normal(0,float(s.get('position_perturbation_m',0.03)),3)
        target[3:]=(Rotation.from_rotvec(rng.normal(0,float(s.get('orientation_perturbation_rad',0.15)),3))*Rotation.from_rotvec(target[3:])).as_rotvec()
        q,ok,pe,oe=ik(robot,target,base)
        targets.append(target);success.append(ok);poserr.append(pe);orierr.append(oe)
        if ok:pose_q.append(q)
    task=evaluate_samples(robot,checker,np.asarray(pose_q).reshape(-1,6))
    task['ik_targets']=np.asarray(targets).reshape(-1,6)
    task['ik_success']=np.asarray(success,dtype=bool)
    task['ik_position_error']=np.asarray(poserr)
    task['ik_orientation_error']=np.asarray(orierr)
    return results,task
