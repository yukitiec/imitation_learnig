"""Deterministic reference-frame differencing with multi-time foreground overlays.

Unlike adaptive MOG2, this intentionally freezes the reference image, so the
same window yields the same result offline and online. RGB uint8 in/out.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class BGSConfig:
    enabled: bool = False
    baseline_frames: int = 30
    n_overlay: int = 4
    threshold: int = 15
    morph_kernel: int = 3
    dilation_iterations: int = 2
    min_bbox_size: int = 15 # length
    max_bbox_size: int = 100 # length

    @classmethod
    def from_mapping(cls, data):
        cfg = cls(**data)
        if cfg.baseline_frames < 1 or not 1 <= cfg.n_overlay <= cfg.baseline_frames or not 0 <= cfg.threshold <= 255:
            raise ValueError('Invalid BGS baseline, overlay count or threshold')
        if (cfg.morph_kernel < 1 or cfg.morph_kernel % 2 == 0 or cfg.dilation_iterations < 0
                or cfg.min_bbox_size < 1 or cfg.max_bbox_size < cfg.min_bbox_size):
            raise ValueError('Invalid BGS morphology or bbox settings')
        return cfg

    def comparison_offsets(self) -> list[int]:
        # For 30/4: [7,15,22,30] after the baseline frame.
        return [int(np.floor(i * self.baseline_frames / self.n_overlay + 0.5))
                for i in range(1, self.n_overlay + 1)]

class BGSProcessor:
    def __init__(self, config: BGSConfig):
        self.config = config
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (config.morph_kernel, config.morph_kernel))

    def mask(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        if baseline_rgb.shape != current_rgb.shape or baseline_rgb.ndim != 3 or baseline_rgb.shape[-1] != 3:
            raise ValueError('RGB images must share [H,W,3] shape')
        a = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        difference = cv2.absdiff(a,b)
        _, mask = cv2.threshold(difference, self.config.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        if self.config.dilation_iterations:
            mask = cv2.dilate(mask, self.kernel, iterations=self.config.dilation_iterations)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = np.zeros_like(mask)
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            if (self.config.min_bbox_size <= w <= self.config.max_bbox_size
                    and self.config.min_bbox_size <= h <= self.config.max_bbox_size):
                cv2.drawContours(result, [contour], -1, 255, cv2.FILLED)
        return result

    def process(self, frames_rgb: list[np.ndarray]) -> np.ndarray:
        """Accept baseline through current inclusive: baseline_frames + 1 frames."""
        if len(frames_rgb) != self.config.baseline_frames + 1:
            raise ValueError('BGS requires exactly baseline_frames + 1 images')
        baseline = frames_rgb[0]
        output = np.zeros((*baseline.shape[:2],3), dtype=np.uint8)
        offsets = self.config.comparison_offsets()
        for i, offset in enumerate(offsets):
            mask = self.mask(baseline, frames_rgb[offset])
            # Later movement is brighter; grayscale temporal trail is RGB-ready.
            intensity = int(np.floor((i+1)*255/len(offsets)))
            output[mask > 0] = np.maximum(output[mask > 0], intensity)
        return output
