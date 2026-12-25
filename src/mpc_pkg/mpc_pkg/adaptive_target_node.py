"""Predict stereo ball flight and publish diagnostic targets.

Publishing /ibvs/manual_target is gated by explicit /ibvs/adaptive_target_enabled.
A target is not an authorization to move the robot.
"""
import json
from pathlib import Path
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool
from mpc_pkg.ibvs.trajectory_prediction import FlightPredictor
from mpc_pkg.ibvs.adjust_target import closest_point


class AdaptiveTargetNode(Node):
    def __init__(self):
        super().__init__('adaptive_target_node')
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text())
        tc=cfg.get('adaptive_target',{})
        self.predictors={cam:FlightPredictor(tc.get('trajectory_prediction','parabolic'),tc.get('num_parabolic',10)) for cam in ('cam1','cam2')}
        self.enabled=False
        self.last_stamp=None
        self.max_age=float(tc.get('max_tracking_age_sec',.15))
        self.min_downward=float(tc.get('min_downward_velocity_px_s',0))
        self.pub=self.create_publisher(String,'/ibvs/adaptive_prediction',10)
        self.target_pub=self.create_publisher(String,'/ibvs/manual_target',10)
        self.sub=self.create_subscription(String,cfg['runtime']['tracking_topic'],self.on_tracking,qos_profile_sensor_data)
        self.enable_srv=self.create_service(SetBool,'/ibvs/adaptive_target_enabled',self.set_enabled)
        self.get_logger().info('Adaptive prediction available; target publication disabled')

    def set_enabled(self,request,response):
        self.enabled=bool(request.data)
        response.success=True
        response.message='Adaptive target publication '+('enabled' if self.enabled else 'disabled')
        return response

    def on_tracking(self,msg):
        try:
            data=json.loads(msg.data);stamp=int(data['stamp_ns'])
            if self.last_stamp is not None and stamp<=self.last_stamp:
                return
            self.last_stamp=stamp
            output={'stamp_ns':stamp,'frame_index':data.get('frame_index'),'cameras':{}}
            targets={}
            for cam in ('cam1','cam2'):
                ball=data[cam]['ball'];racket=data[cam]['racket']
                predictor=self.predictors[cam]
                if ball.get('found') and ball.get('x') is not None and ball.get('y') is not None:
                    predictor.add(stamp,float(ball['x']),float(ball['y']))
                else:
                    predictor.clear()
                fit=predictor.fit()
                target=closest_point(fit,[racket['x'],racket['y']]) if fit and racket.get('found') else None
                output['cameras'][cam]={'model':fit,'target':target,'racket_found':bool(racket.get('found'))}
                if target is not None:
                    targets[cam]={'x':target[0],'y':target[1]}
            self.pub.publish(String(data=json.dumps(output,allow_nan=False)))
            # Both camera targets must exist in the same synchronized pair.
            if self.enabled and len(targets)==2:
                self.target_pub.publish(String(data=json.dumps(targets,allow_nan=False)))
        except (ValueError,TypeError,KeyError) as exc:
            self.get_logger().warning(f'Adaptive prediction rejected frame: {exc}')


def main():
    rclpy.init();node=AdaptiveTargetNode()
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
