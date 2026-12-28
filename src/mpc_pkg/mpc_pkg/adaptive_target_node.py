"""Track-specific image flight diagnostics; publication disabled by default."""
import json,math
from pathlib import Path
import numpy as np,rclpy,yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool
from mpc_pkg.ibvs.trajectory_prediction import MultiTrackPredictor
from mpc_pkg.ibvs.adjust_target import closest_point
CAMERAS=('cam1','cam2')

class AdaptiveTargetNode(Node):
 def __init__(self):
  super().__init__('adaptive_target_node')
  path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
  cfg=yaml.safe_load(path.read_text());tc=cfg.get('adaptive_target',{})
  self.control_hz=float(cfg['ibvs_control']['control_hz'])
  self.time_min=float(tc.get('time_min_to_target',.05));self.time_max=float(tc.get('time_max_to_target',1.))
  self.min_downward=float(tc.get('min_downward_velocity_px_s',0))
  self.max_age=float(tc.get('max_tracking_age_sec',.15))
  self.max_fit_rmse=float(tc.get('max_fit_rmse_px',25.))
  self.min_samples=int(tc.get('min_fit_samples',4))
  self.required=str(cfg.get('ibvs_control',{}).get('required_cam_ibvs','both'))
  if self.required not in ('both','either','cam1','cam2'):raise ValueError('Invalid required_cam_ibvs')
  if not all(math.isfinite(v) for v in (self.control_hz,self.time_min,self.time_max,self.min_downward,self.max_age,self.max_fit_rmse)) or not (0<self.time_min<self.time_max and self.max_age>0 and self.control_hz>0 and self.max_fit_rmse>0):raise ValueError('Invalid target parameters')
  self.predictors={cam:MultiTrackPredictor(tc.get('trajectory_prediction','parabolic'),int(tc.get('num_parabolic',6)),max_gap_sec=self.max_age) for cam in CAMERAS}
  self.enabled=False;self.last_stamp=None
  self.pub=self.create_publisher(String,'/ibvs/adaptive_prediction',10)
  self.target_pub=self.create_publisher(String,'/ibvs/manual_target',10)
  self.sub=self.create_subscription(String,cfg['runtime']['tracking_topic'],self.on_tracking,qos_profile_sensor_data)
  self.enable_srv=self.create_service(SetBool,'/ibvs/adaptive_target_enabled',self.set_enabled)
 def set_enabled(self,request,response):
  self.enabled=bool(request.data);response.success=True;response.message='enabled' if self.enabled else 'disabled';return response
 def _arrival(self,history,current,target):
  if len(history)<3:return None,'insufficient_velocity_samples'
  ts=np.array([x[0] for x in history],float);xy=np.stack([x[1] for x in history]);seconds=(ts-ts[-1])*1e-9
  if np.ptp(seconds)<1e-4:return None,'invalid_timestamps'
  velocity=np.linalg.lstsq(np.column_stack([seconds,np.ones(len(seconds))]),xy,rcond=None)[0][0]
  if not np.isfinite(velocity).all():return None,'invalid_velocity'
  if velocity[1]<=self.min_downward:return None,'ball_not_descending'
  speed2=float(velocity@velocity)
  if speed2<1e-6:return None,'ball_too_slow'
  delta=np.asarray(target)-current;arrival=float(delta@velocity/speed2)
  if not self.time_min<arrival<=self.time_max:return arrival,'arrival_outside_window'
  if np.linalg.norm(delta-velocity*arrival)>max(12.,.15*np.linalg.norm(delta)):return arrival,'target_not_on_forward_motion'
  return arrival,'accepted'
 @staticmethod
 def _fit_error(model):
  if not model or model.get('kind')!='parabolic':return None
  pts=np.asarray(model.get('points',[]),float)
  if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<4:return None
  origin=np.asarray(model['origin']);scale=np.asarray(model['scale']);a,b,c=model['coefficients']
  x=(pts[:,0]-origin[0])/scale[0]
  y=(a*x*x+b*x+c)*scale[1]+origin[1]
  return float(np.sqrt(np.mean((y-pts[:,1])**2)))
 def on_tracking(self,msg):
  try:
   data=json.loads(msg.data);stamp=int(data['stamp_ns'])
   if stamp<=0 or self.last_stamp is not None and stamp<=self.last_stamp:return
   self.last_stamp=stamp
   output={'stamp_ns':stamp,'frame_index':data.get('frame_index'),'enabled':self.enabled,'required_cam_ibvs':self.required,'cameras':{}}
   targets={}
   for cam in CAMERAS:
    info=data[cam];racket=info['racket'];tracks=info.get('tracks',[])
    # Backward-compatible single ball input only if MOT is absent.
    if 'tracks' not in info:
     ball=info.get('ball',{})
     tracks=[{'track_id':int(ball.get('track_id') or 0),'x':ball['x'],'y':ball['y'],'confirmed':True,'misses':0}] if ball.get('found') and ball.get('x') is not None and ball.get('y') is not None else []
    manager=self.predictors[cam];seen=manager.update(stamp,tracks);candidates=[]
    racket_valid=bool(racket.get('found')) and racket.get('x') is not None and racket.get('y') is not None and np.isfinite([racket['x'],racket['y']]).all()
    for tid in sorted(seen):
     model=manager.fit(tid);history=manager.history[tid];current=history[-1][1]
     rmse=self._fit_error(model)
     target=closest_point(model,[racket['x'],racket['y']]) if model and racket_valid else None
     if model is None or model['samples']<self.min_samples:arrival,reason=None,'insufficient_fit_samples'
     elif rmse is not None and rmse>self.max_fit_rmse:arrival,reason=None,'fit_residual_exceeded'
     elif target is None:arrival,reason=None,'missing_racket_or_target'
     else:arrival,reason=self._arrival(history,current,target)
     accepted=reason=='accepted'
     candidates.append({'track_id':tid,'model':model,'target':target,'fit_rmse_px':rmse,'time_to_target_sec':arrival,'target_accepted':accepted,'rejection_reason':None if accepted else reason})
    valid=[c for c in candidates if c['target_accepted']]
    best=min(valid,key=lambda c:(c['time_to_target_sec'],c['track_id'])) if valid else None
    output['cameras'][cam]={'tracks':candidates,'selected_track_id':best['track_id'] if best else None,
      'model':best['model'] if best else None,'target':best['target'] if best else None,
      'target_accepted':bool(best),'time_to_target_sec':best['time_to_target_sec'] if best else None,
      'racket_found':racket_valid,'rejection_reason':None if best else 'no_valid_track'}
    if best:targets[cam]={'x':float(best['target'][0]),'y':float(best['target'][1])}
   self.pub.publish(String(data=json.dumps(output,allow_nan=False)))
   permitted={'both':len(targets)==2,'either':bool(targets),'cam1':'cam1' in targets,'cam2':'cam2' in targets}[self.required]
   if self.enabled and permitted:
    selected=targets if self.required in ('both','either') else {self.required:targets[self.required]}
    # Diagnostic target only; existing controller may still require both cameras.
    self.target_pub.publish(String(data=json.dumps(selected,allow_nan=False)))
  except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:self.get_logger().warning(f'Adaptive prediction rejected: {exc}')

def main():
 rclpy.init();node=AdaptiveTargetNode()
 try:rclpy.spin(node)
 except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
 finally:
  node.destroy_node()
  if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
