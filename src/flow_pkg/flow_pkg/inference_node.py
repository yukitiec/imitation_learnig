"""ROS Flow runtime: RGB/DIS, asynchronous ODE sampling, raw-only commands.

The independent ACT command filter remains responsible for arming, watchdogs,
velocity limits and acceleration limits. This node never commands the robot.
"""
from __future__ import annotations
import json
from collections.abc import Sequence
from threading import Lock
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from act_pkg.optflow import DISConfig
from touch_pkg.observation_buffer import ForceCalibrationConfig
from .observation_buffer import make_observation_buffer
from .policy_adapter import AsyncFlowPolicyAdapter


class FlowInferenceNode(Node):
    def __init__(self):
        super().__init__('flow_inference_node')
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._lock = Lock()
        paths = self.declare_parameter('checkpoints', Parameter.Type.STRING_ARRAY).value
        if not paths:
            raise ValueError('At least one Flow checkpoint required')
        mode = str(self.declare_parameter('policy_mode', 'baseline').value)
        device = str(self.declare_parameter('device', 'cuda').value)
        self.executor_threads = int(self.declare_parameter('executor_threads', 4).value)
        rate = float(self.declare_parameter('inference_rate_hz', 60.0).value)
        prefetch = int(self.declare_parameter('prefetch_remaining', 4).value)
        self.max_sampling = float(self.declare_parameter('maximum_sampling_latency_sec', 0.15).value)
        image_age = float(self.declare_parameter('maximum_image_age_sec', 0.10).value)
        state_age = float(self.declare_parameter('maximum_state_age_sec', 0.05).value)
        self.physically_disabled = bool(self.declare_parameter('physically_disabled', True).value)
        size = tuple(int(v) for v in self.declare_parameter('image_size', [512, 512]).value)
        image_mode = str(self.declare_parameter('image_processing_method', 'none').value).lower()
        dis = DISConfig(enabled=image_mode == 'dis',
                        baseline_frames=int(self.declare_parameter('dis_baseline_frames', 3).value),
                        preset=str(self.declare_parameter('dis_preset', 'ULTRAFAST').value),
                        max_visual_motion_px=float(self.declare_parameter('dis_max_visual_motion_px', 40.0).value))
        if (self.executor_threads < 2 or not np.isfinite(rate) or rate <= 0 or
                not np.isfinite(self.max_sampling) or self.max_sampling <= 0 or
                len(size) != 2 or min(size) <= 0):
            raise ValueError('Invalid runtime limits')
        calibration = ForceCalibrationConfig(
            samples=int(self.declare_parameter('ft_calibration_samples', 60).value),
            clip_force_newton=float(self.declare_parameter('clip_force_newton', 200.0).value),
            clip_torque_newton_meter=float(self.declare_parameter('clip_torque_newton_meter', 20.0).value),
            maximum_std_force_newton=float(self.declare_parameter('calibration_max_force_std', 0.5).value),
            maximum_std_torque_newton_meter=float(self.declare_parameter('calibration_max_torque_std', 0.05).value))
        self.adapter = AsyncFlowPolicyAdapter(
            paths, policy_mode=mode, device=device, prefetch_remaining=prefetch,
            image_processing_method=image_mode, action_rate_hz=rate,
            maximum_plan_age_sec=float(self.declare_parameter('maximum_plan_age_sec', 0.25).value),
            expected_sampling_latency_sec=float(self.declare_parameter('expected_sampling_latency_sec', 0.08).value),
            prefetch_margin_sec=float(self.declare_parameter('prefetch_margin_sec', 0.02).value),
            blend_steps=int(self.declare_parameter('blend_steps', 3).value),
            max_transition_jump=float(self.declare_parameter('max_transition_jump', 0.5).value))
        self.buffer = make_observation_buffer(
            self, state_mode=mode, image_size=size,
            maximum_image_age_sec=image_age, maximum_state_age_sec=state_age,
            wrench_topic=str(self.declare_parameter('wrench_topic', '/ur_ft').value),
            calibration=calibration, image_processing_method=image_mode,
            dis_config=dis, callback_group=self._sensor_group)
        self.raw_pub = self.create_publisher(Float64MultiArray, '/learned_qdot_raw', 10)
        self.std_pub = self.create_publisher(Float64MultiArray, '/learning_uncertainty', 10)
        self.status_pub = self.create_publisher(String, '/learning_controller/status', 10)
        self.reset_srv = self.create_service(Trigger, '/flow_policy/reset', self._reset,
                                             callback_group=self._service_group)
        self.timer = self.create_timer(1 / rate, self._infer, callback_group=self._timer_group)
        self.get_logger().warning('Flow publishes raw velocity only; keep the command filter disarmed during tests')

    def _status(self, state, **fields):
        msg = String()
        msg.data = json.dumps({'state': state, **fields}, allow_nan=False)
        self.status_pub.publish(msg)

    def _reset(self, request, response):
        del request
        with self._lock:
            self.adapter.reset()
            if hasattr(self.buffer, 'reset_calibration'):
                self.buffer.reset_calibration()
        response.success = True
        response.message = 'Flow plans, history and calibration reset'
        self._status('RESET')
        return response

    def _infer(self):
        try:
            # Continue the action clock when a new camera frame is unavailable.
            try:
                observation = self.buffer.snapshot()
            except RuntimeError:
                observation = None
            with self._lock:
                result = self.adapter.tick(observation)
            if result['action'] is None:
                self._status('PREFILLING_OR_HANDOFF_MISSED', **{k: v for k, v in result.items()
                    if k not in ('action', 'uncertainty')})
                return
            for publisher, value in ((self.raw_pub, result['action']),
                                     (self.std_pub, result['uncertainty'])):
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise ValueError('Invalid action or uncertainty')
                message = Float64MultiArray()
                message.data = vector.tolist()
                publisher.publish(message)
            fields = {k: v for k, v in result.items() if k not in ('action', 'uncertainty')}
            if result['sampling_latency_sec'] > self.max_sampling:
                self._status('SAMPLING_OVERRUN', **fields)
            self._status('INFERENCE_OK_DISABLED' if self.physically_disabled
                         else 'INFERENCE_OK_RAW_ONLY', **fields)
        except Exception as error:
            self._status('INFERENCE_BLOCKED', reason=str(error))
            self.get_logger().warning(f'Flow inference blocked: {error}')

    def destroy_node(self):
        with self._lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = FlowInferenceNode()
        executor = MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=5.0)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
