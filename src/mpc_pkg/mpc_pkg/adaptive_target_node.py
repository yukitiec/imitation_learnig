"""Multi-track image-space flight prediction with fail-closed target publication.

Runs an independent trajectory predictor per MOT track on each camera and selects
the shortest valid arrival time strictly above `time_min_to_target`. Publishes
per-camera diagnostics on `/ibvs/adaptive_prediction` and accepted target(s) on
`/ibvs/manual_target` when enabled. This node never commands robot motion.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool

from mpc_pkg.ibvs.adjust_target import closest_point
from mpc_pkg.ibvs.trajectory_prediction import MultiTrackPredictor

CAMERAS = ("cam1", "cam2")
VALID_CAMERA_MODES = ("both", "either", "cam1", "cam2")


def json_safe(value):
    """Convert NumPy scalars/arrays to strict JSON-compatible Python types."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def finite_point(x, y):
    """Return a finite 2D pixel vector or None."""
    if x is None or y is None:
        return None
    try:
        point = np.asarray([x, y], dtype=float)
    except (TypeError, ValueError):
        return None
    return point if point.shape == (2,) and bool(np.isfinite(point).all()) else None


class AdaptiveTargetNode(Node):
    def __init__(self):
        super().__init__("adaptive_target_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs.yaml"
            ).value
        )
        enable_on_start = bool(self.declare_parameter("enable_on_start", False).value)

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        target_cfg = config.get("adaptive_target", {})

        self.control_hz = float(config["ibvs_control"]["control_hz"])
        self.required_cam = str(
            config["ibvs_control"].get("required_cam_ibvs", "both")
        ).strip().lower()
        self.time_min = float(target_cfg.get("time_min_to_target", 0.05))
        self.time_max = float(target_cfg.get("time_max_to_target", 2.0))
        self.max_age = float(target_cfg.get("max_tracking_age_sec", 0.15))
        self.min_downward = float(target_cfg.get("min_downward_velocity_px_s", 0.0))
        self.max_fit_rmse = float(target_cfg.get("max_fit_rmse_px", 25.0))
        self.min_samples = int(target_cfg.get("min_fit_samples", 4))
        self.max_tracks = int(target_cfg.get("max_tracks", 20))
        self.max_missing_frames = int(target_cfg.get("max_missing_frames", 3))
        self.max_arrival_miss_px = float(target_cfg.get("max_arrival_miss_px", 12.0))

        self._validate_config()

        self.predictors = {
            camera: MultiTrackPredictor(
                target_cfg.get("trajectory_prediction", "parabolic"),
                int(target_cfg.get("num_parabolic", 6)),
                max_tracks=self.max_tracks,
                max_missing_frames=self.max_missing_frames,
                max_gap_sec=self.max_age,
            )
            for camera in CAMERAS
        }

        self.enabled = enable_on_start
        self.last_stamp = None
        self.last_diag_log_mono = 0.0

        self.prediction_pub = self.create_publisher(String, "/ibvs/adaptive_prediction", 10)
        self.target_pub = self.create_publisher(String, "/ibvs/manual_target", 10)
        self.tracking_sub = self.create_subscription(
            String,
            config["runtime"]["tracking_topic"],
            self.on_tracking,
            qos_profile_sensor_data,
        )
        self.enable_srv = self.create_service(
            SetBool,
            "/ibvs/adaptive_target_enabled",
            self.on_set_enabled,
        )

        state_label = "ENABLED" if self.enabled else "DISABLED"
        self.get_logger().info(
            f"AdaptiveTargetNode ready | required_cam={self.required_cam} | "
            f"publication={state_label} | arrival_window=({self.time_min:.2f}, {self.time_max:.2f}]s | "
            f"max_arrival_miss={self.max_arrival_miss_px:.1f}px"
        )

    def _validate_config(self) -> None:
        if self.required_cam not in VALID_CAMERA_MODES:
            raise ValueError(f"Invalid required_cam_ibvs: {self.required_cam}")

        numeric_values = (
            self.control_hz,
            self.time_min,
            self.time_max,
            self.max_age,
            self.min_downward,
            self.max_fit_rmse,
            self.max_arrival_miss_px,
        )
        if (
            not all(math.isfinite(x) for x in numeric_values)
            or not (0.0 < self.time_min < self.time_max)
            or self.control_hz <= 0.0
            or self.max_age <= 0.0
            or self.min_downward < 0.0
            or self.max_fit_rmse <= 0.0
            or self.max_arrival_miss_px <= 0.0
            or self.min_samples < 4
            or self.max_tracks < 1
            or self.max_missing_frames < 0
        ):
            raise ValueError("Invalid adaptive_target configuration")

    def on_set_enabled(self, request, response):
        self.enabled = bool(request.data)
        response.success = True
        response.message = "enabled" if self.enabled else "disabled"
        self.get_logger().info(f"Adaptive target publication {response.message.upper()}.")
        return response

    def _estimate_arrival(self, history, current_pos, target_pos):
        """Estimate time-to-target from measured image velocity along the forward direction."""
        if len(history) < 3:
            return None, "insufficient_velocity_samples"

        times = np.asarray([item[0] for item in history], dtype=np.float64)
        positions = np.stack([item[1] for item in history])
        seconds = (times - times[-1]) * 1e-9
        if np.ptp(seconds) < 1e-4:
            return None, "invalid_timestamps"

        design = np.column_stack([seconds, np.ones(len(seconds))])
        velocity = np.linalg.lstsq(design, positions, rcond=None)[0][0]
        if not bool(np.isfinite(velocity).all()):
            return None, "invalid_velocity"
        if velocity[1] <= self.min_downward:
            return None, "ball_not_descending"

        speed_sq = float(velocity @ velocity)
        if speed_sq < 1e-6:
            return None, "ball_too_slow"

        displacement = np.asarray(target_pos, dtype=float) - current_pos
        arrival = float((displacement @ velocity) / speed_sq)
        if not math.isfinite(arrival) or not (self.time_min < arrival <= self.time_max):
            return (arrival if math.isfinite(arrival) else None), "arrival_outside_window"

        #miss_px = float(np.linalg.norm(displacement - velocity * arrival))
        #tolerance_px = max(self.max_arrival_miss_px, 0.15 * float(np.linalg.norm(displacement)))
        #if miss_px > tolerance_px:
        #    return arrival, "target_not_on_forward_motion"
        return arrival, "accepted"

    @staticmethod
    def _compute_parabolic_rmse(model):
        """Return vertical parabolic fit RMSE in pixels, or None if unavailable."""
        if not model or model.get("kind") != "parabolic":
            return None
        points = np.asarray(model.get("points", []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
            return None

        origin = np.asarray(model["origin"], dtype=float)
        scale = np.asarray(model["scale"], dtype=float)
        a, b, c = model["coefficients"]
        x = (points[:, 0] - origin[0]) / scale[0]
        predicted_y = (a * x * x + b * x + c) * scale[1] + origin[1]
        rmse = float(np.sqrt(np.mean((predicted_y - points[:, 1]) ** 2)))
        return rmse if math.isfinite(rmse) else None

    @staticmethod
    def _extract_tracks(cam_info):
        tracks = cam_info.get("tracks")
        if tracks is not None:
            return tracks
        ball = cam_info.get("ball", {})
        point = finite_point(ball.get("x"), ball.get("y")) if ball.get("found") else None
        if point is None:
            return []
        return [{
            "track_id": int(ball.get("track_id") or 0),
            "x": float(point[0]),
            "y": float(point[1]),
            "confirmed": True,
            "misses": 0,
        }]

    def _predict_camera(self, camera, data, stamp_ns):
        cam_info = data[camera]
        racket = cam_info["racket"]
        racket_point = (
            finite_point(racket.get("x"), racket.get("y")) if racket.get("found") else None
        )
        racket_valid = racket_point is not None

        manager = self.predictors[camera]
        seen_ids = manager.update(stamp_ns, self._extract_tracks(cam_info))

        candidates = []
        for track_id in sorted(seen_ids):
            model = manager.fit(track_id)
            history = manager.history[track_id]
            current_pos = history[-1][1]
            rmse = self._compute_parabolic_rmse(model)
            raw_target = closest_point(model, racket_point) if (model and racket_valid) else None
            target_point = finite_point(*raw_target) if raw_target is not None else None

            if model is None or model["samples"] < self.min_samples:
                arrival, reason = None, "insufficient_fit_samples"
            elif model.get("kind") == "parabolic" and rmse is None:
                arrival, reason = None, "invalid_fit_residual"
            elif rmse is not None and rmse > self.max_fit_rmse:
                arrival, reason = None, "fit_residual_exceeded"
            elif target_point is None:
                arrival, reason = None, "missing_racket_or_target"
            else:
                arrival, reason = self._estimate_arrival(history, current_pos, target_point)

            accepted = reason == "accepted"
            candidates.append({
                "track_id": int(track_id),
                "model": model,
                "target": target_point.tolist() if target_point is not None else None,
                "fit_rmse_px": rmse,
                "time_to_target_sec": arrival,
                "target_accepted": accepted,
                "rejection_reason": None if accepted else reason,
            })

        valid_candidates = [c for c in candidates if c["target_accepted"]]
        best = (
            min(valid_candidates, key=lambda c: (c["time_to_target_sec"], c["track_id"]))
            if valid_candidates
            else None
        )

        # Surface the most specific rejection reason when tracks exist instead of generic no_valid_track.
        if best:
            camera_rejection = None
        elif candidates:
            camera_rejection = candidates[-1]["rejection_reason"] or "no_valid_track"
        else:
            camera_rejection = "no_valid_track"

        return {
            "tracks": candidates,
            "selected_track_id": best["track_id"] if best else None,
            "model": best["model"] if best else None,
            "target": best["target"] if best else None,
            "target_accepted": bool(best),
            "time_to_target_sec": best["time_to_target_sec"] if best else None,
            "racket_found": racket_valid,
            "rejection_reason": camera_rejection,
        }

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp_ns = int(data["stamp_ns"])
            if stamp_ns <= 0 or (self.last_stamp is not None and stamp_ns <= self.last_stamp):
                return
            self.last_stamp = stamp_ns

            output = {
                "stamp_ns": stamp_ns,
                "frame_index": data.get("frame_index"),
                "enabled": bool(self.enabled),
                "required_cam_ibvs": self.required_cam,
                "cameras": {},
            }
            targets = {}
            any_tracks = False
            for camera in CAMERAS:
                prediction = self._predict_camera(camera, data, stamp_ns)
                output["cameras"][camera] = prediction
                if prediction["tracks"]:
                    any_tracks = True
                if prediction["target_accepted"]:
                    x, y = prediction["target"]
                    targets[camera] = {"x": float(x), "y": float(y)}

            # Diagnostics are always published, even when no target is accepted.
            self.prediction_pub.publish(
                String(data=json.dumps(json_safe(output), allow_nan=False))
            )

            # Throttled summary while tracks are visible so rejections are immediately visible.
            now_mono = monotonic()
            if any_tracks and (now_mono - self.last_diag_log_mono) > 1.0:
                self.last_diag_log_mono = now_mono
                summary = {
                    cam: (
                        f"ACCEPTED(t={output['cameras'][cam]['time_to_target_sec']:.2f}s)"
                        if output["cameras"][cam]["target_accepted"]
                        else f"REJECTED({output['cameras'][cam]['rejection_reason']})"
                    )
                    for cam in CAMERAS
                }
                self.get_logger().info(f"Prediction status (enabled={self.enabled}): {summary}")

            camera_requirement_met = {
                "both": len(targets) == 2,
                "either": bool(targets),
                "cam1": "cam1" in targets,
                "cam2": "cam2" in targets,
            }[self.required_cam]

            if self.enabled and camera_requirement_met:
                selected = (
                    targets
                    if self.required_cam in ("both", "either")
                    else {self.required_cam: targets[self.required_cam]}
                )
                self.target_pub.publish(
                    String(data=json.dumps(json_safe(selected), allow_nan=False))
                )
        except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
            self.get_logger().warning(f"Adaptive prediction rejected: {exc}")


def main():
    rclpy.init()
    node = AdaptiveTargetNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()