"""Select baseline or calibrated-force observations with optional DIS images."""
from act_pkg.observation_buffer import ObservationBuffer
from touch_pkg.observation_buffer import ForceObservationBuffer

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')

def make_observation_buffer(node, *, state_mode, image_size,
                            maximum_image_age_sec, maximum_state_age_sec,
                            wrench_topic, calibration, image_processing_method='none',
                            dis_config=None, callback_group=None):
    if state_mode not in POLICY_MODES:
        raise ValueError(f'Invalid policy mode: {state_mode}')
    common = dict(image_size=image_size,
                  maximum_image_age_sec=maximum_image_age_sec,
                  maximum_state_age_sec=maximum_state_age_sec,
                  image_processing_method=image_processing_method,
                  dis_config=dis_config, callback_group=callback_group)
    if state_mode == 'baseline':
        return ObservationBuffer(node, use_ee_pose=False, use_ee_twist=False,
                                 use_ft=False, **common)
    return ForceObservationBuffer(node, calibration=calibration,
                                  wrench_topic=wrench_topic, **common)
