"""Flow Matching observation buffer factory supporting baseline and force modes.

Reuses the validated upstream ROS 2 observation buffers:
  - ``baseline``          : ``act_pkg.observation_buffer.ObservationBuffer`` (6D q_robot)
  - ``force_conditioned`` : ``touch_pkg.observation_buffer.ForceObservationBuffer`` (12D q_robot + calibrated F/T)
  - ``force_dreaming``    : ``touch_pkg.observation_buffer.ForceObservationBuffer`` (12D q_robot + calibrated F/T)

Both upstream buffers support ``image_processing_method`` (``none`` or ``dis``)
and ``dis_config`` so real-time DIS optical flow matches dataset conversion.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from act_pkg.observation_buffer import ObservationBuffer, ObservationSnapshot
from touch_pkg.observation_buffer import ForceCalibrationConfig, ForceObservationBuffer

POLICY_MODES: tuple[str, ...] = ("baseline", "force_conditioned", "force_dreaming")


@runtime_checkable
class FlowObservationBuffer(Protocol):
    """Minimal protocol satisfied by both RGB-only/DIS baseline and force buffers."""

    def snapshot(self) -> ObservationSnapshot: ...


def make_observation_buffer(
    node: Any,
    *,
    state_mode: str,
    image_size: tuple[int, int],
    maximum_image_age_sec: float,
    maximum_state_age_sec: float,
    wrench_topic: str,
    calibration: ForceCalibrationConfig,
    image_processing_method: str = "none",
    dis_config: Any = None,
    callback_group: Any = None,
) -> FlowObservationBuffer:
    """Construct the observation buffer matching ``state_mode`` and image modality."""
    if state_mode not in POLICY_MODES:
        raise ValueError(
            f"Invalid Flow policy mode {state_mode!r}; expected one of {POLICY_MODES}"
        )

    common_kwargs: dict[str, Any] = {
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

    return ForceObservationBuffer(
        node,
        calibration=calibration,
        wrench_topic=wrench_topic,
        **common_kwargs,
    )


def buffer_status(buffer: Any, state_mode: str) -> dict[str, Any]:
    """Extract non-blocking F/T calibration status for ``/learning_controller/status``."""
    if state_mode == "baseline":
        return {"ft_calibrated": True}

    # Check common ForceObservationBuffer calibration accessors defensively.
    for attr in ("ft_calibrated", "is_calibrated", "calibrated"):
        value = getattr(buffer, attr, None)
        if callable(value):
            try:
                return {"ft_calibrated": bool(value())}
            except Exception:
                continue
        if isinstance(value, bool):
            return {"ft_calibrated": value}

    calibrator = getattr(buffer, "calibrator", None) or getattr(buffer, "_calibrator", None)
    if calibrator is not None:
        for attr in ("calibrated", "is_calibrated", "ready"):
            value = getattr(calibrator, attr, None)
            if isinstance(value, bool):
                return {"ft_calibrated": value}

    return {"ft_calibrated": False}