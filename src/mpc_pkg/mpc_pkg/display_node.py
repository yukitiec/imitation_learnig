"""IBVS tracking dashboard and timestamped CSV, independent of camera processing."""
import csv
import json
import os
from pathlib import Path
import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from cv_bridge import CvBridge
from cam_pkg.msg import SynchronizedImages

FIELDS=['stamp_ns','frame_index','camera','object','found','x','y','score','marker_id','marker_side','reference_valid','processing_ms','sync_error_sec']
class DisplayNode(Node):
    def __init__(self):
        super().__init__('ibvs_display_node')
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text());self.rt=cfg['runtime'];self.show=bool(cfg.get('show_img',False))
        self.root=Path(self.rt['output_root']);self.root.mkdir(parents=True,exist_ok=True)
        self.file=(self.root/'tracking.csv').open('w',newline='');self.csv=csv.DictWriter(self.file,fieldnames=FIELDS);self.csv.writeheader()
        self.bridge=CvBridge();self.images={};self.writer=None;self.last_index=-1
        # HighGUI is separate from cv_bridge; an OpenCV headless wheel cannot show windows.
        gui_lines=[line.strip() for line in cv2.getBuildInformation().splitlines() if line.strip().startswith('GUI:')]
        self.highgui_available=bool(gui_lines) and not any('NONE' in line for line in gui_lines)
        self.get_logger().info(f'OpenCV: {cv2.__file__} | {gui_lines} | DISPLAY={os.environ.get("DISPLAY", "unset")}')
        if self.show and (not self.highgui_available or not os.environ.get('DISPLAY')):
            self.get_logger().error('show_img=true but OpenCV HighGUI or DISPLAY is unavailable. '
                                    'Disabling live window; CSV and MP4 recording remain enabled.')
            self.show=False

        self.sub_img=self.create_subscription(SynchronizedImages,self.rt['input_topic'],self.on_images,qos_profile_sensor_data)
        self.sub_track=self.create_subscription(String,self.rt['tracking_topic'],self.on_tracking,qos_profile_sensor_data)
        self.get_logger().info(f'IBVS display output={self.root} show={self.show}')
    def on_images(self,msg):
        if self.rt.get('require_ximea',True) and msg.source!='ximea':return
        idx=int(msg.frame_index)
        try:
            self.images[idx]=[self.bridge.imgmsg_to_cv2(m,desired_encoding='bgr8') for m in (msg.image1,msg.image2)]
            while len(self.images)>8:self.images.pop(next(iter(self.images)))
        except Exception as exc:self.get_logger().warning(f'Image conversion: {exc}')
    def on_tracking(self,msg):
        try:
            data=json.loads(msg.data);idx=int(data['frame_index'])
            for camera in ('cam1','cam2'):
                result=data[camera]
                for name in ('ball','racket'):
                    obj=result[name]
                    self.csv.writerow(dict(stamp_ns=data['stamp_ns'],frame_index=idx,camera=camera,
                        object=name,found=int(obj['found']),x=obj['x'],y=obj['y'],
                        score=obj.get('score'),marker_id=obj.get('marker_id'),marker_side=obj.get('side'),
                        reference_valid=obj.get('reference_valid'),processing_ms=result['processing_ms'],
                        sync_error_sec=data['sync_error_sec']))
            self.file.flush()
            frames=self.images.pop(idx,None)
            if frames is None:return
            for cam,frame in zip(('cam1','cam2'),frames):
                for label,color in (('ball',(0,255,0)),('racket',(0,170,255))):
                    obj=data[cam][label]
                    if label=='ball' and obj.get('bbox'):
                        x,y,w,h=map(int,obj['bbox']);cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
                    if label=='racket' and obj.get('corners'):
                        pts=np.asarray(obj['corners'],dtype=np.int32).reshape(-1,1,2)
                        cv2.polylines(frame,[pts],True,color,2)
                    if obj['found']:
                        point=(round(obj['x']),round(obj['y']))
                        cv2.circle(frame,point,4,color,-1)
                        cv2.putText(frame,label,point,cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
                cv2.putText(frame,cam,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            height=min(f.shape[0] for f in frames)
            frames=[cv2.resize(f,(round(f.shape[1]*height/f.shape[0]),height)) for f in frames]
            dashboard=np.hstack(frames)
            if self.rt.get('record_video',True):
                if self.writer is None:
                    self.writer=cv2.VideoWriter(str(self.root/'tracking_dashboard.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(self.rt.get('dashboard_fps',30)),(dashboard.shape[1],dashboard.shape[0]))
                    if not self.writer.isOpened():raise RuntimeError('Failed to open dashboard writer')
                self.writer.write(dashboard)
            if self.show:
                try:
                    cv2.imshow('IBVS ball and racket tracking',dashboard)
                    cv2.waitKey(1)
                except cv2.error as error:
                    self.get_logger().error(f'HighGUI failed; continuing CSV/MP4 without window: {error}')
                    self.show=False
        except Exception as exc:self.get_logger().error(f'Display error: {exc}')
    def destroy_node(self):
        if self.writer is not None:self.writer.release()
        self.file.close()
        if self.show and self.highgui_available:
            try:cv2.destroyAllWindows()
            except cv2.error:pass
        return super().destroy_node()
def main():
    rclpy.init();node=DisplayNode()
    try:rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
