"""Frame-level error distributions; never mix force N and torque Nm."""
import numpy as np

def stats(x):
    a=np.asarray(x,dtype=float).reshape(-1)
    if not len(a) or not np.isfinite(a).all():raise ValueError('Empty/nonfinite distribution')
    return {'count':len(a),'q1':float(np.percentile(a,25)),
            'median':float(np.median(a)),'q3':float(np.percentile(a,75)),
            'q4_max':float(a.max()),'mean':float(a.mean()),
            'rmse':float(np.sqrt(np.mean(a*a)))}

def fk_errors(pred,truth):
    """UR5e FK must use the calibrated implementation in act_pkg.

    A missing or incompatible FK interface is a hard error, not a zero metric.
    """
    from act_pkg import ur5e_fk
    fn=next((getattr(ur5e_fk,n) for n in ('forward_kinematics','fk','ur5e_fk')
             if callable(getattr(ur5e_fk,n,None))),None)
    if fn is None:raise RuntimeError('No recognized callable in act_pkg.ur5e_fk; adapt FK interface')
    pos=[];ori=[]
    for a,b in zip(pred,truth):
        A=np.asarray(fn(a),dtype=float);B=np.asarray(fn(b),dtype=float)
        if A.shape!=(4,4) or B.shape!=(4,4):
            raise ValueError('UR5e FK must return a homogeneous 4x4 matrix')
        pos.append(np.linalg.norm(A[:3,3]-B[:3,3])*1000)
        cosine=np.clip((np.trace(A[:3,:3].T@B[:3,:3])-1)/2,-1,1)
        ori.append(np.degrees(np.arccos(cosine)))
    return np.asarray(pos),np.asarray(ori)
