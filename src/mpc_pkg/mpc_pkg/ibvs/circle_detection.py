"""Bright circular ball detection strictly inside a saved camera search ROI.

HoughCircles proposes circles. Brightness, bounding dimensions and contour
circularity validate them; no BGS refinement or template files are required.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class CircleDetection:
    found: bool = False
    x: float = 0.0
    y: float = 0.0
    width: int = 0
    height: int = 0
    score: float = 0.0
    template: str = ''
    circularity: float = 0.0


class CircleDetector:
    def __init__(self, brightness_circle=100, minimum_size_circle=10,
                 circularity_circle=0.25, search_roi=None):
        self.brightness = int(brightness_circle)
        self.min_size = int(minimum_size_circle)
        self.min_circularity = float(circularity_circle)
        if not 0 <= self.brightness <= 255:
            raise ValueError('brightness_circle must be in [0, 255]')
        if self.min_size < 1:
            raise ValueError('minimum_size_circle must be positive')
        if not math.isfinite(self.min_circularity) or not 0 <= self.min_circularity <= 1:
            raise ValueError('circularity_circle must be in [0, 1]')
        self.search_roi = search_roi

    def reset(self):
        """Stateless detector; retained for the CameraTracker ROI interface."""

    def detect(self, image, object_id='ball'):
        if object_id != 'ball':
            raise ValueError('CircleDetector only detects ball')
        if self.search_roi is None:
            raise ValueError('Circle detection requires a selected search ROI')
        if image is None or image.ndim not in (2, 3):
            raise ValueError('Expected grayscale or BGR image')
        h, w = image.shape[:2]
        top, left, rw, rh = map(int, self.search_roi)
        if top < 0 or left < 0 or rw <= 0 or rh <= 0 or top >= h or left >= w:
            raise ValueError('Invalid circle search ROI')
        right, bottom = min(w, left + rw), min(h, top + rh)
        if right - left <= self.min_size or bottom - top <= self.min_size:
            return CircleDetection()
        crop = image[top:bottom, left:right]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = np.ascontiguousarray(gray.astype(np.uint8, copy=False))
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        # Require both a bright interior and a circular bright component.
        _, binary = cv2.threshold(gray, self.brightness, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        components = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area <= 0 or perimeter <= 0:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            circularity = 4 * math.pi * area / (perimeter * perimeter)
            if (bw > self.min_size and bh > self.min_size and
                    circularity >= self.min_circularity):
                components.append((x, y, bw, bh, circularity, contour))
        if not components:
            return CircleDetection()
        min_radius = max(1, self.min_size // 2)
        max_radius = max(min_radius + 1, min(right-left, bottom-top) // 2)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.0,
            minDist=max(self.min_size, 12), param1=100, param2=12,
            minRadius=min_radius, maxRadius=max_radius)
        if circles is None:
            return CircleDetection()
        candidates = []
        for cx, cy, radius in circles[0]:
            if not np.isfinite([cx, cy, radius]).all():
                continue
            for x, y, bw, bh, circularity, contour in components:
                if not (x <= cx < x+bw and y <= cy < y+bh):
                    continue
                # Hough center must lie within the actual bright component.
                if cv2.pointPolygonTest(contour, (float(cx), float(cy)), False) < 0:
                    continue
                diameter = 2 * float(radius)
                if diameter <= self.min_size:
                    continue
                if not (0.5 <= bw / diameter <= 1.5 and 0.5 <= bh / diameter <= 1.5):
                    continue
                # Prefer well-formed bright circles; no temporal stale fallback.
                score = float(circularity)
                candidates.append((score, x, y, bw, bh, circularity))
        if not candidates:
            return CircleDetection()
        score, x, y, bw, bh, circularity = max(candidates, key=lambda item: item[0])
        return CircleDetection(True, float(left+x), float(top+y), int(bw), int(bh),
                               score, '', float(circularity))
