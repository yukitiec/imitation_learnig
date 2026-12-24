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

# Preserve original CSV fields; append method and visibility diagnostics.
FIELDS = ['stamp_ns', 'frame_index', 'camera', 'object', 'found', 'x', 'y',
          'score', 'marker_id', 'marker_side', 'reference_valid', 'processing_ms',
          'sync_error_sec', 'method', 'used_sides', 'visible_sides', 'rejected_reason']
class DisplayNode(Node):
    def __init__(self):
        super().__init__('ibvs_display_node')
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text())
        self.rt=cfg['runtime'];self.show=bool(cfg.get('show_img',False))
        self.root=Path(self.rt['output_root']);self.root.mkdir(parents=True,exist_ok=True)
        self.file=(self.root/'tracking.csv').open('w',newline='');self.csv=csv.DictWriter(self.file,fieldnames=FIELDS);self.csv.writeheader()
        self.bridge=CvBridge();self.images={};self.writer=None;self.last_index=-1
        self.debug = cfg.get('debug_overlay', {})
        self.axis_length = max(4, int(self.debug.get('axis_length_px', 25)))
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
                        sync_error_sec=data['sync_error_sec'],
                        method=obj.get('method', ''),
                        used_sides='|'.join(obj.get('used_sides', [])),
                        visible_sides='|'.join(obj.get('visible_sides', [])),
                        rejected_reason=obj.get('rejected_reason', '')))
            self.file.flush()
            frames=self.images.pop(idx,None)
            if frames is None:return
            for cam,frame in zip(('cam1','cam2'),frames):
                for label,color in (('ball',(0,255,0)),('racket',(0,170,255))):
                    obj=data[cam][label]
                    if label=='ball' and obj.get('bbox'):
                        x,y,w,h=map(int,obj['bbox']);cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
                    if label == 'racket':
                        self.draw_racket_debug(frame, obj)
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
    def draw_racket_debug(self, frame, racket):
        """Overlay every detected marker, local XY axes and hitting center."""
        if not self.debug.get('enabled', True):
            return
        for marker in racket.get('markers', []):
            center = marker.get('center')
            corners = marker.get('corners')
            if center is None or corners is None:
                continue
            origin = tuple(int(round(v)) for v in center)
            pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
            cv2.polylines(frame, [np.rint(pts).astype(np.int32)], True, (255, 180, 0), 1)
            if self.debug.get('marker_centers', True):
                cv2.circle(frame, origin, 3, (255, 255, 0), -1)
                label = f"{marker.get('side', '?')}:{marker.get('marker_id', '?')} ({origin[0]},{origin[1]})"
                cv2.putText(frame, label, (origin[0] + 5, origin[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1)
            if self.debug.get('marker_axes', True):
                # Local +X is red and +Y is green, derived from ArUco corners.
                ex = np.asarray(marker.get('axis_x', []), dtype=float)
                ey = np.asarray(marker.get('axis_y', []), dtype=float)
                if ex.shape != (2,) or ey.shape != (2,):
                    ex = (pts[1] + pts[2] - pts[0] - pts[3]) / 2
                    ey = (pts[0] + pts[1] - pts[2] - pts[3]) / 2
                for axis, color, label in ((ex, (0, 0, 255), 'x'),
                                           (ey, (0, 255, 0), 'y')):
                    norm = np.linalg.norm(axis)
                    if not np.isfinite(norm) or norm < 1e-6:
                        continue
                    tip = tuple(np.rint(np.asarray(origin) + axis / norm * self.axis_length).astype(int))
                    cv2.arrowedLine(frame, origin, tip, color, 2, tipLength=0.25)
                    cv2.putText(frame, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        if self.debug.get('hitting_center', True) and racket.get('found'):
            x, y = racket.get('x'), racket.get('y')
            if x is not None and y is not None and np.isfinite([x, y]).all():
                center = (round(x), round(y))
                cv2.drawMarker(frame, center, (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
                method = racket.get('method', 'unknown')
                cv2.putText(frame, f"hitting center ({center[0]},{center[1]}) {method}",
                            (max(0, center[0] - 70), max(14, center[1] - 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1)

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
