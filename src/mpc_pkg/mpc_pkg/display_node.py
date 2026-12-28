"""IBVS tracking dashboard and timestamped CSV, independent of camera processing.

Overlay fresh predicted flight curves and a yellow star at the predicted
image-space target for each camera. Prediction messages are diagnostics, not
robot motion authorization. Keep original tracking CSV columns intact.
"""
import csv
import json
import os
from pathlib import Path
from time import monotonic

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
PREDICTION_FIELDS = ['stamp_ns', 'frame_index', 'camera', 'model_kind', 'samples',
                     'coefficients', 'origin', 'scale', 'target_x', 'target_y',
                     'target_accepted', 'time_to_target_sec', 'rejection_reason', 'track_id', 'selected']


class DisplayNode(Node):
    def __init__(self):
        super().__init__('ibvs_display_node')
        path = Path(self.declare_parameter('config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(path.read_text())
        self.rt = cfg['runtime']
        self.show = bool(cfg.get('show_img', False))
        self.root = Path(self.rt['output_root'])
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = (self.root / 'tracking.csv').open('w', newline='')
        self.csv = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.csv.writeheader()
        self.pred_file = (self.root / 'adaptive_prediction.csv').open('w', newline='')
        self.pred_csv = csv.DictWriter(self.pred_file, fieldnames=PREDICTION_FIELDS)
        self.pred_csv.writeheader()
        self.bridge = CvBridge()
        self.images = {}
        self.writer = None
        self.last_index = -1
        self.debug = cfg.get('debug_overlay', {})
        self.axis_length = max(4, int(self.debug.get('axis_length_px', 25)))
        self.predictions = {}  # Per-camera latest valid prediction with monotonic receipt time.
        self.overlay_max_age_sec = 2.0
        # HighGUI is separate from cv_bridge; an OpenCV headless wheel cannot show windows.
        gui_lines = [line.strip() for line in cv2.getBuildInformation().splitlines()
                     if line.strip().startswith('GUI:')]
        self.highgui_available = bool(gui_lines) and not any('NONE' in line for line in gui_lines)
        self.get_logger().info(f'OpenCV: {cv2.__file__} | {gui_lines} | DISPLAY={os.environ.get("DISPLAY", "unset")}')
        if self.show and (not self.highgui_available or not os.environ.get('DISPLAY')):
            self.get_logger().error('show_img=true but OpenCV HighGUI or DISPLAY is unavailable. '
                                    'Disabling live window; CSV and MP4 recording remain enabled.')
            self.show = False

        self.sub_img = self.create_subscription(SynchronizedImages, self.rt['input_topic'],
                                                self.on_images, qos_profile_sensor_data)
        self.sub_track = self.create_subscription(String, self.rt['tracking_topic'],
                                                  self.on_tracking, qos_profile_sensor_data)
        self.sub_prediction = self.create_subscription(String, '/ibvs/adaptive_prediction',
                                                       self.on_prediction, 10)
        self.get_logger().info(f'IBVS display output={self.root} show={self.show}')

    def on_images(self, msg):
        if self.rt.get('require_ximea', True) and msg.source != 'ximea':
            return
        idx = int(msg.frame_index)
        try:
            self.images[idx] = [self.bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
                                for m in (msg.image1, msg.image2)]
            while len(self.images) > 8:
                self.images.pop(next(iter(self.images)))
        except Exception as exc:
            self.get_logger().warning(f'Image conversion: {exc}')

    def on_prediction(self, msg):
        try:
            data=json.loads(msg.data);stamp=int(data['stamp_ns']);received=monotonic()
            for camera in ('cam1','cam2'):
                item=data.get('cameras',{}).get(camera,{})
                previous=self.predictions.get(camera)
                if previous and stamp<previous['stamp_ns']:continue
                tracks=item.get('tracks')
                if tracks is None:
                    tracks=[{'track_id':None,'model':item.get('model'),'target':item.get('target'),
                             'target_accepted':item.get('target_accepted',False),
                             'time_to_target_sec':item.get('time_to_target_sec'),
                             'rejection_reason':item.get('rejection_reason')}]
                selected=item.get('selected_track_id')
                self.predictions[camera]={'stamp_ns':stamp,'received':received,'tracks':tracks,'selected_track_id':selected}
                for t in tracks:
                    model=t.get('model');target=t.get('target')
                    self.pred_csv.writerow({'stamp_ns':stamp,'frame_index':data.get('frame_index'),'camera':camera,
                     'track_id':t.get('track_id'),'selected':int(t.get('track_id')==selected),
                     'model_kind':model.get('kind') if model else None,
                     'samples':model.get('samples') if model else None,
                     'coefficients':json.dumps(model.get('coefficients')) if model else None,
                     'origin':json.dumps(model.get('origin')) if model else None,
                     'scale':json.dumps(model.get('scale')) if model else None,
                     'target_x':target[0] if target is not None else None,
                     'target_y':target[1] if target is not None else None,
                     'target_accepted':int(bool(t.get('target_accepted'))),
                     'time_to_target_sec':t.get('time_to_target_sec'),
                     'rejection_reason':t.get('rejection_reason')})
            self.pred_file.flush()
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            self.get_logger().warning(f'Prediction rejected: {exc}')

    @staticmethod
    def _sample_curve(model, width, height, n=250):
        """Sample a normalized fitted model into image pixel coordinates."""
        try:
            origin = np.asarray(model['origin'], dtype=float)
            scale = np.asarray(model['scale'], dtype=float)
            coeff = np.asarray(model['coefficients'], dtype=float)
            lo, hi = map(float, model['range_u'])
            if (origin.shape != (2,) or scale.shape != (2,) or
                    not np.isfinite(origin).all() or not np.isfinite(scale).all() or
                    np.any(scale <= 0) or not np.isfinite(coeff).all() or
                    not np.isfinite([lo, hi]).all() or hi <= lo):
                return []
            margin = min(40.0, max(5.0, (hi - lo) * 0.2))
            if model['kind'] == 'parabolic' and coeff.shape == (3,):
                u = np.linspace(max(0, lo-margin), min(width-1, hi+margin), n)
                x = (u-origin[0])/scale[0]
                v = (coeff[0]*x*x+coeff[1]*x+coeff[2])*scale[1]+origin[1]
                return [np.column_stack((u, v))]
            if model['kind'] == 'conic' and coeff.shape == (6,):
                # Evaluate the implicit conic on a bounded grid, then extract
                # its zero-level contour using OpenCV's marching contours.
                stride = max(1, int(np.ceil(max(width, height)/700)))
                xs = np.arange(0, width, stride, dtype=float)
                ys = np.arange(0, height, stride, dtype=float)
                xx, yy = np.meshgrid((xs-origin[0])/scale[0], (ys-origin[1])/scale[1])
                a, b, c, d, e, f = coeff
                z = a*xx*xx+b*xx*yy+c*yy*yy+d*xx+e*yy+f
                if not np.isfinite(z).all():
                    return []
                mask = np.uint8(z >= 0)*255
                contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                paths = []
                for contour in contours:
                    if len(contour) < 5:
                        continue
                    points = contour.reshape(-1, 2).astype(float)*stride
                    valid = (points[:, 0] >= lo-margin) & (points[:, 0] <= hi+margin)
                    if valid.any():
                        # Split paths at gaps to avoid drawing false connectors.
                        indices = np.flatnonzero(valid)
                        for group in np.split(indices, np.where(np.diff(indices) > 1)[0]+1):
                            if len(group) >= 3:
                                paths.append(points[group])
                return paths
        except (ValueError, TypeError, KeyError, cv2.error):
            return []
        return []

    @staticmethod
    def _draw_star(frame, center, radius=12):
        angles = np.arange(10)*np.pi/5 - np.pi/2
        radii = np.where(np.arange(10) % 2 == 0, radius, radius*0.45)
        vertices = np.column_stack((center[0]+radii*np.cos(angles),
                                    center[1]+radii*np.sin(angles)))
        cv2.fillPoly(frame, [np.rint(vertices).astype(np.int32)], (0, 255, 255))
        cv2.polylines(frame, [np.rint(vertices).astype(np.int32)], True, (0, 100, 120), 1)

    def draw_prediction(self, frame, camera, frame_stamp):
        prediction=self.predictions.get(camera)
        if prediction is None:return
        age=monotonic()-prediction['received'];source_age=(frame_stamp-prediction['stamp_ns'])*1e-9
        if not (0<=age<=self.overlay_max_age_sec and 0<=source_age<=self.overlay_max_age_sec):return
        height,width=frame.shape[:2];selected=prediction.get('selected_track_id')
        for item in prediction.get('tracks',[]):
            model=item.get('model');tid=item.get('track_id');is_selected=tid==selected
            color=(255,0,255) if is_selected else (255,180,0)
            if model:
                for path in self._sample_curve(model,width,height):
                    if len(path)<2:continue
                    finite=np.isfinite(path).all(axis=1)
                    inside=finite & (path[:,0]>=0)&(path[:,0]<width)&(path[:,1]>=0)&(path[:,1]<height)
                    indices=np.flatnonzero(inside)
                    for group in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
                        if len(group)>=2:cv2.polylines(frame,[np.rint(path[group]).astype(np.int32)],False,color,2 if is_selected else 1,cv2.LINE_AA)
            target=item.get('target')
            if target is not None and item.get('target_accepted'):
                point=np.asarray(target,float)
                if point.shape==(2,) and np.isfinite(point).all():
                    x,y=np.rint(point).astype(int)
                    if 0<=x<width and 0<=y<height:
                        if is_selected:self._draw_star(frame,(x,y))
                        else:cv2.circle(frame,(x,y),5,(255,180,0),2)
                        cv2.putText(frame,f'ID {tid}',(x+7,y-7),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            idx = int(data['frame_index'])
            for camera in ('cam1', 'cam2'):
                result = data[camera]
                for name in ('ball', 'racket'):
                    obj = result[name]
                    self.csv.writerow(dict(
                        stamp_ns=data['stamp_ns'], frame_index=idx, camera=camera,
                        object=name, found=int(obj['found']), x=obj['x'], y=obj['y'],
                        score=obj.get('score'), marker_id=obj.get('marker_id'),
                        marker_side=obj.get('side'), reference_valid=obj.get('reference_valid'),
                        processing_ms=result['processing_ms'], sync_error_sec=data['sync_error_sec'],
                        method=obj.get('method', ''),
                        used_sides='|'.join(obj.get('used_sides', [])),
                        visible_sides='|'.join(obj.get('visible_sides', [])),
                        rejected_reason=obj.get('rejected_reason', '')))
            self.file.flush()
            frames = self.images.pop(idx, None)
            if frames is None:
                return
            for cam, frame in zip(('cam1', 'cam2'), frames):
                for label, color in (('ball', (0, 255, 0)), ('racket', (0, 170, 255))):
                    obj = data[cam][label]
                    if label == 'ball' and obj.get('bbox'):
                        x, y, w, h = map(int, obj['bbox'])
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    if label == 'racket':
                        self.draw_racket_debug(frame, obj)
                    if label == 'racket' and obj.get('corners'):
                        pts = np.asarray(obj['corners'], dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(frame, [pts], True, color, 2)
                    if obj['found']:
                        point = (round(obj['x']), round(obj['y']))
                        cv2.circle(frame, point, 4, color, -1)
                        cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                for track in data[cam].get('tracks',[]):
                    if track.get('bbox'):
                        x,y,w,h=map(int,track['bbox'])
                        cv2.rectangle(frame,(x,y),(x+w,y+h),(180,180,0),1)
                        cv2.putText(frame,f"ID {track.get('track_id')}",(x,max(12,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,(180,180,0),1)
                self.draw_prediction(frame, cam, int(data['stamp_ns']))
                cv2.putText(frame, cam, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .7,
                            (255, 255, 255), 2)
            height = min(frame.shape[0] for frame in frames)
            frames = [cv2.resize(frame, (round(frame.shape[1]*height/frame.shape[0]), height))
                      for frame in frames]
            dashboard = np.hstack(frames)
            if self.rt.get('record_video', True):
                if self.writer is None:
                    self.writer = cv2.VideoWriter(
                        str(self.root/'tracking_dashboard.mp4'),
                        cv2.VideoWriter_fourcc(*'mp4v'),
                        float(self.rt.get('dashboard_fps', 30)),
                        (dashboard.shape[1], dashboard.shape[0]))
                    if not self.writer.isOpened():
                        raise RuntimeError('Failed to open dashboard writer')
                self.writer.write(dashboard)
            if self.show:
                try:
                    cv2.imshow('IBVS ball and racket tracking', dashboard)
                    cv2.waitKey(1)
                except cv2.error as error:
                    self.get_logger().error(f'HighGUI failed; continuing CSV/MP4 without window: {error}')
                    self.show = False
        except Exception as exc:
            self.get_logger().error(f'Display error: {exc}')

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
                cv2.putText(frame, label, (origin[0]+5, origin[1]-7),
                            cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 0), 1)
            if self.debug.get('marker_axes', True):
                # Local +X is red and +Y is green, derived from ArUco corners.
                ex = np.asarray(marker.get('axis_x', []), dtype=float)
                ey = np.asarray(marker.get('axis_y', []), dtype=float)
                if ex.shape != (2,) or ey.shape != (2,):
                    ex = (pts[1]+pts[2]-pts[0]-pts[3])/2
                    ey = (pts[0]+pts[1]-pts[2]-pts[3])/2
                for axis, color, label in ((ex, (0, 0, 255), 'x'),
                                           (ey, (0, 255, 0), 'y')):
                    norm = np.linalg.norm(axis)
                    if not np.isfinite(norm) or norm < 1e-6:
                        continue
                    tip = tuple(np.rint(np.asarray(origin)+axis/norm*self.axis_length).astype(int))
                    cv2.arrowedLine(frame, origin, tip, color, 2, tipLength=.25)
                    cv2.putText(frame, label, tip, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        if self.debug.get('hitting_center', True) and racket.get('found'):
            x, y = racket.get('x'), racket.get('y')
            if x is not None and y is not None and np.isfinite([x, y]).all():
                center = (round(x), round(y))
                cv2.drawMarker(frame, center, (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
                method = racket.get('method', 'unknown')
                cv2.putText(frame, f'hitting center ({center[0]},{center[1]}) {method}',
                            (max(0, center[0]-70), max(14, center[1]-15)),
                            cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 0, 255), 1)

    def destroy_node(self):
        if self.writer is not None:
            self.writer.release()
        self.file.close()
        self.pred_file.close()
        if self.show and self.highgui_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = DisplayNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
