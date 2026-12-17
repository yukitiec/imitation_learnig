"""DIS dense optical flow. Stateless pair API for offline and online pipelines.

Inputs/outputs are RGB uint8 HWC. Output is a 3-channel RGB flow visualization;
raw displacement vectors are available via compute_vectors().
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class DISConfig:
    enabled: bool = False
    baseline_frames: int = 3
    preset: str = 'MEDIUM'
    max_visual_motion_px: float = 20.0

    @classmethod
    def from_mapping(cls, data):
        cfg = cls(**data)
        if cfg.baseline_frames < 1 or cfg.preset.upper() not in ('ULTRAFAST','FAST','MEDIUM') or cfg.max_visual_motion_px <= 0:
            raise ValueError('Invalid DIS optical flow settings')
        return cfg

class DISProcessor:
    def __init__(self, config: DISConfig):
        self.config = config
        preset = getattr(cv2, 'DISOPTICAL_FLOW_PRESET_' + config.preset.upper())
        self.engine = cv2.DISOpticalFlow_create(preset)

    def compute_vectors(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        if baseline_rgb.shape != current_rgb.shape or baseline_rgb.ndim != 3 or baseline_rgb.shape[2] != 3:
            raise ValueError('RGB images must share [H,W,3] shape')
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError('RGB images must be uint8')
        a = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        return self.engine.calc(a, b, None)

    def process(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        flow = self.compute_vectors(baseline_rgb, current_rgb)
        magnitude, angle = cv2.cartToPolar(flow[...,0], flow[...,1], angleInDegrees=True)
        hsv = np.empty((*magnitude.shape,3), dtype=np.uint8)
        hsv[...,0] = np.mod(angle / 2, 180).astype(np.uint8)
        hsv[...,1] = 255
        hsv[...,2] = np.clip(magnitude / self.config.max_visual_motion_px * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def resolve_image_processing(dataset_config):
    """Single config contract for converter, evaluation and ROS runtime."""
    mapping = dataset_config.get('image_processing', {})
    method = str(mapping.get('method', 'none')).lower()
    if not mapping.get('enabled', False):
        method = 'none'
    if method not in ('none', 'dis'):
        raise ValueError('ACT model input supports image_processing.method none or dis')
    config = DISConfig.from_mapping(mapping.get('dis', {}))
    return method, config


def flow_feature_names():
    return ('observation.images.left_flow', 'observation.images.right_flow')
