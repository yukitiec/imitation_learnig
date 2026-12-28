"""Per-camera RLS Jacobian, persistent canonical 4x6 storage."""
import numpy as np
CAMERAS=('cam1','cam2')
FEATURES=['cam1_u','cam1_v','cam2_u','cam2_v']
JOINTS=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
class OnlineJacobianEstimator:
 
 def __init__(self,forgetting=.995,covariance=100.,min_motion=.002):
  self.rho=float(forgetting)
  self.covariance=float(covariance)
  self.min_motion=float(min_motion)
  if not 0<self.rho<=1 or self.covariance<=0 or self.min_motion<0:
    raise ValueError('Invalid RLS settings')
  self.J=np.zeros((4,6));self.P=np.stack([np.eye(6)*self.covariance for _ in CAMERAS]);self.information=np.zeros((2,6,6));self.camera_samples=np.zeros(2,dtype=int)
 
 @property
 def samples(self):
    return int(self.camera_samples.sum())
 
 @property
 def rank(self):
    return int(min(self.camera_ranks))
 
 @property
 def camera_ranks(self):
    return [int(np.linalg.matrix_rank(x,tol=1e-6)) for x in self.information]
 
 def ready(self,cameras,min_samples,min_rank,loaded=False):
  return all((loaded or (self.camera_samples[CAMERAS.index(c)]>=min_samples and self.camera_ranks[CAMERAS.index(c)]>=min_rank)) and np.linalg.matrix_rank(self.J[2*CAMERAS.index(c):2*CAMERAS.index(c)+2])==2 for c in cameras)
 
 def update(self,dq,ds,camera_mask=None):
  dq=np.asarray(dq,float).reshape(6);ds=np.asarray(ds,float).reshape(4)
  mask=[True,True] if camera_mask is None else list(camera_mask)
  if len(mask)!=2 or not np.isfinite(dq).all() or np.linalg.norm(dq)<self.min_motion:
    return False
  changed=False
  for i in range(2):
   y=ds[2*i:2*i+2]
   if not mask[i] or not np.isfinite(y).all():continue
   p=self.P[i]@dq;den=self.rho+dq@p
   if den<=1e-12:continue
   k=p/den;self.J[2*i:2*i+2]+=np.outer(y-self.J[2*i:2*i+2]@dq,k)
   self.P[i]=(self.P[i]-np.outer(k,p))/self.rho
   self.P[i]=(self.P[i]+self.P[i].T)/2
   self.information[i]+=np.outer(dq,dq);self.camera_samples[i]+=1;changed=True
  return changed

 def save_yaml(self,path,metadata=None):
  import yaml
  path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
  doc={'schema':'ibvs_jacobian_v1','feature_order':FEATURES,'joint_order':JOINTS,'units':'pixel_per_radian','jacobian':self.J.tolist(),'samples':self.samples,'camera_samples':self.camera_samples.tolist(),'camera_ranks':self.camera_ranks,'excitation_rank':self.rank,'metadata':metadata or {}}
  tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(yaml.safe_dump(doc,sort_keys=False));tmp.replace(path)
 
 def load_yaml(self,path):
  import yaml
  doc=yaml.safe_load(Path(path).read_text())
  if doc.get('schema')!='ibvs_jacobian_v1' or doc.get('units')!='pixel_per_radian' or doc.get('feature_order')!=FEATURES or doc.get('joint_order')!=JOINTS:raise ValueError('Incompatible calibration')
  J=np.asarray(doc['jacobian'],float)
  if J.shape!=(4,6) or not np.isfinite(J).all():raise ValueError('Invalid Jacobian')
  if any(np.linalg.matrix_rank(J[i:i+2])<2 for i in (0,2)):raise ValueError('Camera Jacobian rank insufficient')
  self.J=J.copy()
  counts=doc.get('camera_samples',[doc.get('samples',0)]*2)
  self.camera_samples=np.asarray(counts,int).reshape(2)
  return doc
