"""Observation buffer factory and F/T calibration status helper for Diffusion deployment.

Delegates directly to the validated ROS 2 buffers in ``act_pkg`` (6D joint state for
baseline) and ``touch_pkg`` (12D joint + calibrated F/T wrench for force-conditioned
and force-dreaming), preserving all ``ur_driver`` topic/QoS and DIS optical-flow logic.
"""
from __future__ import annotations

from typing import Any

from act_pkg.observation_buffer import ObservationBuffer
from touch_pkg.observation_buffer import ForceObservationBuffer

POLICY_MODES: tuple[str, ...] = ("baseline", "force_conditioned", "force_dreaming")


def make_observation_buffer(
    node: Any,
    *,
    state_mode: str,
    image_size: tuple[int, int],
    maximum_image_age_sec: float,
    maximum_state_age_sec: float,
    wrench_topic: str,
    calibration: Any,
    image_processing_method: str = "none",
    dis_config: Any = None,
    callback_group: Any = None,
) -> ObservationBuffer | ForceObservationBuffer:
    """Create the mode-appropriate ROS 2 observation buffer."""
    if state_mode not in POLICY_MODES:
        raise ValueError(
            f"Invalid policy_mode {state_mode!r}; expected one of {POLICY_MODES}"
        )

    common_kwargs = {
        "image_size": image_size,
        "maximum_image_age_sec": maximum_image_age_sec,
        "maximum_state_age_sec": maximum_state_age_sec,
        "image_processing_method": image_processing_method,
        "dis_config": dis_config,
        "callback_group": callback_group,
    }
    if state_mode == "baseline":
        return ObservationBuffer(
            node,
            use_ee_pose=False,
            use_ee_twist=False,
            use_ft=False,
            **common_kwargs,
        )

    # Both force_conditioned and force_dreaming take the identical 12D online input:
    # [q_robot (6), calibrated_wrench (6)].
    return ForceObservationBuffer(
        node,
        calibration=calibration,
        wrench_topic=wrench_topic,
        **common_kwargs,
    )


def inspect_ft_calibration(
    buffer: Any,
    state_mode: str,
    *,
    snapshot_ok: bool,
) -> dict[str, bool]:
    """Report ``ft_required`` and ``ft_calibrated`` for ``/learning_controller/status``.

    Supports baseline (always calibrated since F/T is unused) and inspects standard
    calibration accessors on ``ForceObservationBuffer`` with a safe fallback to
    ``snapshot_ok`` (since ``ForceObservationBuffer.snapshot()`` blocks until calibrated).
    """
    if state_mode == "baseline":
        return {"ft_required": False, "ft_calibrated": True}

    for attr_name in ("ft_calibrated", "is_calibrated", "calibrated"):
        attr = getattr(buffer, attr_name, None)
        if isinstance(attr, bool):
            return {"ft_required": True, "ft_calibrated": attr}
        if callable(attr):
            try:
                return {"ft_required": True, "ft_calibrated": bool(attr())}
            except Exception:
                pass

    status_fn = getattr(buffer, "calibration_status", None)
    if callable(status_fn):
        try:
            payload = status_fn()
            if isinstance(payload, dict):
                for key in ("ft_calibrated", "calibrated", "ready"):
                    if key in payload:
                        return {"ft_required": True, "ft_calibrated": bool(payload[key])}
        except Exception:
            pass

    return {"ft_required": True, "ft_calibrated": bool(snapshot_ok)}