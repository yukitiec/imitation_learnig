from __future__ import annotations

from typing import Protocol, runtime_checkable

from act_pkg.observation_buffer import ObservationBuffer, ObservationSnapshot
from touch_pkg.observation_buffer import ForceCalibrationConfig, ForceObservationBuffer

POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")


@runtime_checkable
class DiffusionObservationBuffer(Protocol):
    def snapshot(self) -> ObservationSnapshot: ...


def make_observation_buffer(
    node,
    *,
    state_mode: str,
    image_size: tuple[int, int],
    maximum_image_age_sec: float,
    maximum_state_age_sec: float,
    wrench_topic: str,
    calibration: ForceCalibrationConfig,
    callback_group=None,
) -> DiffusionObservationBuffer:
    if state_mode not in POLICY_MODES:
        raise ValueError(f"state_mode must be one of {POLICY_MODES}")
    if state_mode == "baseline":
        return ObservationBuffer(
            node,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=False,
            use_ee_twist=False,
            use_ft=False,
            callback_group=callback_group,
        )
    return ForceObservationBuffer(
        node,
        image_size=image_size,
        maximum_image_age_sec=maximum_image_age_sec,
        maximum_state_age_sec=maximum_state_age_sec,
        calibration=calibration,
        wrench_topic=wrench_topic,
        callback_group=callback_group,
    )
