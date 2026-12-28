"""Variable-dimensional damped least-squares image servo."""
import numpy as np
class IBVSController:
 
 def __init__(self,gain=.8,damping=10.,max_qdot=.03,tolerance_px=5.):
  self.gain=float(gain);self.damping=float(damping);self.max_qdot=float(max_qdot);self.tolerance_px=float(tolerance_px)
  if min(self.gain,self.damping,self.max_qdot,self.tolerance_px)<=0:raise ValueError('Invalid controller settings')
 
 def compute(self,measured,target,jacobian):
  s=np.asarray(measured,float).reshape(-1);t=np.asarray(target,float).reshape(-1);J=np.asarray(jacobian,float)
  if len(s) not in (2,4) or t.shape!=s.shape or J.shape!=(len(s),6):
    raise ValueError('Incompatible IBVS dimensions')
  if not all(np.isfinite(v).all() for v in (s,t,J)):raise ValueError('Nonfinite IBVS input')
  if np.linalg.matrix_rank(J)<len(s):raise ValueError('Insufficient Jacobian row rank')
  e=t-s;norm=float(np.linalg.norm(e))
  if norm<=self.tolerance_px:return np.zeros(6),norm,True
  q=self.gain*J.T@np.linalg.solve(J@J.T+self.damping**2*np.eye(len(s)),e)
  peak=np.max(np.abs(q))
  if peak>self.max_qdot:q*=self.max_qdot/peak
  return q,norm,False
