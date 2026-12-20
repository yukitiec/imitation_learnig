"""ROS Force ACT: calibrated F/T, optional DIS, smoothstep AsyncACT.

The separate command-filter node owns robot arming and physical safety limits.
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
from .observation_buffer import ForceCalibrationConfig, ForceObservationBuffer
from .policy_adapter import ForceACTPolicyAdapter
from act_pkg.optflow import DISConfig


class ForceACTInferenceNode(Node):
    def __init__(self):
        super().__init__('force_act_inference_node')
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._lock = Lock()
        paths = self.declare_parameter('checkpoints', Parameter.Type.STRING_ARRAY).value
        mode_policy = str(self.declare_parameter('policy_mode', 'force_conditioned').value)
        if not paths:
            raise ValueError('ACT checkpoints required')
        device = str(self.declare_parameter('device', 'cuda').value)
        self.executor_threads = int(self.declare_parameter('executor_threads', 4).value)
        rate = float(self.declare_parameter('inference_rate_hz', 60.0).value)
        prefetch = int(self.declare_parameter('prefetch_remaining', 1).value)
        self.max_sampling = float(self.declare_parameter('maximum_sampling_latency_sec', 0.15).value)
        self.physically_disabled = bool(self.declare_parameter('physically_disabled', True).value)
        image_size = tuple(int(x) for x in self.declare_parameter('image_size', [512, 512]).value)
        image_age = float(self.declare_parameter('maximum_image_age_sec', 0.10).value)
        state_age = float(self.declare_parameter('maximum_state_age_sec', 0.05).value)
        mode = str(self.declare_parameter('image_processing_method', 'none').value).lower()
        dis = DISConfig(enabled=mode == 'dis',
                        baseline_frames=int(self.declare_parameter('dis_baseline_frames', 3).value),
                        preset=str(self.declare_parameter('dis_preset', 'ULTRAFAST').value),
                        max_visual_motion_px=float(self.declare_parameter('dis_max_visual_motion_px', 40.0).value))
        if (self.executor_threads < 2 or not np.isfinite(rate) or rate <= 0 or
                not np.isfinite(self.max_sampling) or self.max_sampling <= 0):
            raise ValueError('Invalid runtime limits')
        self.adapter = ForceACTPolicyAdapter(
            paths, policy_mode=mode_policy, device=device, prefetch_remaining=prefetch,
            image_processing_method=mode, action_rate_hz=rate,
            maximum_plan_age_sec=float(self.declare_parameter('maximum_plan_age_sec', 0.25).value),
            expected_sampling_latency_sec=float(self.declare_parameter('expected_sampling_latency_sec', 0.08).value),
            prefetch_margin_sec=float(self.declare_parameter('prefetch_margin_sec', 0.02).value),
            blend_steps=int(self.declare_parameter('blend_steps', 3).value),
            max_transition_jump=float(self.declare_parameter('max_transition_jump', 0.5).value))
        calibration = ForceCalibrationConfig(
            samples=int(self.declare_parameter('ft_calibration_samples', 60).value),
            clip_force_newton=float(self.declare_parameter('clip_force_newton', 200.0).value),
            clip_torque_newton_meter=float(self.declare_parameter('clip_torque_newton_meter', 20.0).value),
            maximum_std_force_newton=float(self.declare_parameter('calibration_max_force_std', 0.5).value),
            maximum_std_torque_newton_meter=float(self.declare_parameter('calibration_max_torque_std', 0.05).value))
        self.buffer = ForceObservationBuffer(
            self, image_size=image_size, maximum_image_age_sec=image_age,
            maximum_state_age_sec=state_age, calibration=calibration,
            wrench_topic=str(self.declare_parameter('wrench_topic', '/ur_ft').value),
            image_processing_method=mode, dis_config=dis,
            callback_group=self._sensor_group)
        self.raw_pub = self.create_publisher(Float64MultiArray, '/learned_qdot_raw', 10)
        self.std_pub = self.create_publisher(Float64MultiArray, '/learning_uncertainty', 10)
        self.status_pub = self.create_publisher(String, '/learning_controller/status', 10)
        self.reset_srv = self.create_service(Trigger, '/force_policy/reset_calibration', self._reset,
                                             callback_group=self._service_group)
        self.timer = self.create_timer(1 / rate, self._infer, callback_group=self._timer_group)
        self.get_logger().warning('ACT publishes raw actions only; command filter must remain disarmed during validation')

    def _status(self, state, **fields):
        message = String()
        message.data = json.dumps({'state': state, **fields}, allow_nan=False)
        self.status_pub.publish(message)

    def _reset(self, request, response):
        del request
        with self._lock:
            self.adapter.reset()
            self.buffer.reset_calibration()
        response.success = True
        response.message = 'Force ACT plans and F/T calibration reset'
        self._status('RESET')
        return response

    def _infer(self):
        try:
            # Continue the action clock even if the camera has no fresh frame.
            try:
                observation = self.buffer.snapshot()
            except RuntimeError:
                observation = None
            with self._lock:
                result = self.adapter.tick(observation)
            fields = {k: v for k, v in result.items() if k not in ('action', 'uncertainty')}
            if result['action'] is None:
                self._status('PREFILLING_OR_HANDOFF_MISSED', **fields)
                return
            for publisher, value in ((self.raw_pub, result['action']),
                                     (self.std_pub, result['uncertainty'])):
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise RuntimeError('Invalid ACT velocity or uncertainty')
                message = Float64MultiArray()
                message.data = vector.tolist()
                publisher.publish(message)
            if result['sampling_latency_sec'] > self.max_sampling:
                self._status('SAMPLING_OVERRUN', **fields)
            self._status('INFERENCE_OK_DISABLED' if self.physically_disabled
                         else 'INFERENCE_OK_RAW_ONLY', **fields)
        except Exception as error:
            self._status('INFERENCE_BLOCKED', reason=str(error))
            self.get_logger().warning(f'ACT inference blocked: {error}')

    def destroy_node(self):
        with self._lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None):
    rclpy.init(args=args)
    node = executor = None
    try:
        node = ForceACTInferenceNode()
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
