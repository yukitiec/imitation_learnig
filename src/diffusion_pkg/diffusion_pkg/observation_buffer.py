from __future__ import annotations

from typing import Protocol

from act_pkg.observation_buffer import ObservationBuffer, ObservationSnapshot
from touch_pkg.observation_buffer import ForceCalibrationConfig, ForceObservationBuffer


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
) -> DiffusionObservationBuffer:
    """Construct the correct online observation contract for a DP checkpoint."""
    if state_mode == "baseline":
        return ObservationBuffer(
            node,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=False,
            use_ee_twist=False,
            use_ft=False,
        )
    if state_mode in {"force_conditioned", "force_dreaming"}:
        return ForceObservationBuffer(
            node,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            calibration=calibration,
            wrench_topic=wrench_topic,
        )
    raise ValueError(
        "state_mode must be baseline, force_conditioned, or force_dreaming"
    )
