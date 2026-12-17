"""Deterministic reference-frame background subtraction with motion overlays.

Inputs and outputs are RGB uint8 HWC. Unlike adaptive MOG2, the reference
frame remains fixed over the comparison window. Both bounding-box width and
height must lie within the configured inclusive pixel-size limits.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Any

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
    min_bbox_size: int = 15
    max_bbox_size: int = 300

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "BGSConfig":
        cfg = cls(**dict(data or {}))
        if cfg.baseline_frames < 1 or not 1 <= cfg.n_overlay <= cfg.baseline_frames:
            raise ValueError("Require baseline_frames >= n_overlay >= 1")
        if not 0 <= cfg.threshold <= 255:
            raise ValueError("threshold must be between 0 and 255")
        if cfg.morph_kernel < 1 or cfg.morph_kernel % 2 == 0:
            raise ValueError("morph_kernel must be a positive odd integer")
        if cfg.dilation_iterations < 0:
            raise ValueError("dilation_iterations must be nonnegative")
        if cfg.min_bbox_size < 1 or cfg.max_bbox_size < cfg.min_bbox_size:
            raise ValueError("Require 1 <= min_bbox_size <= max_bbox_size")
        return cfg

    def comparison_offsets(self) -> list[int]:
        """Evenly spaced integer offsets; e.g. 30/4 -> [8, 15, 23, 30]."""
        return [int(np.floor(i * self.baseline_frames / self.n_overlay + 0.5))
                for i in range(1, self.n_overlay + 1)]


class BGSProcessor:
    def __init__(self, config: BGSConfig):
        self.config = config
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_kernel, config.morph_kernel)
        )

    def mask(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        """Return a binary mask after morphology and bounding-box filtering."""
        if (baseline_rgb.shape != current_rgb.shape or baseline_rgb.ndim != 3
                or baseline_rgb.shape[-1] != 3):
            raise ValueError("RGB images must share [H,W,3] shape")
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError("RGB images must be uint8")
        baseline_gray = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        current_gray = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        difference = cv2.absdiff(baseline_gray, current_gray)
        _, foreground = cv2.threshold(
            difference, self.config.threshold, 255, cv2.THRESH_BINARY
        )
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, self.kernel)
        if self.config.dilation_iterations:
            foreground = cv2.dilate(
                foreground, self.kernel, iterations=self.config.dilation_iterations
            )
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        result = np.zeros_like(foreground)
        for contour in contours:
            _, _, width, height = cv2.boundingRect(contour)
            if (self.config.min_bbox_size <= width <= self.config.max_bbox_size
                    and self.config.min_bbox_size <= height <= self.config.max_bbox_size):
                cv2.drawContours(result, [contour], -1, 255, cv2.FILLED)
        return result

    def process(self, frames_rgb: list[np.ndarray]) -> np.ndarray:
        """Combine foreground masks across baseline_frames + 1 input images."""
        if len(frames_rgb) != self.config.baseline_frames + 1:
            raise ValueError("BGS requires exactly baseline_frames + 1 images")
        baseline = frames_rgb[0]
        output = np.zeros((*baseline.shape[:2], 3), dtype=np.uint8)
        offsets = self.config.comparison_offsets()
        for i, offset in enumerate(offsets):
            foreground = self.mask(baseline, frames_rgb[offset])
            intensity = int(np.floor((i + 1) * 255 / len(offsets)))
            output[foreground > 0] = np.maximum(output[foreground > 0], intensity)
        return output
