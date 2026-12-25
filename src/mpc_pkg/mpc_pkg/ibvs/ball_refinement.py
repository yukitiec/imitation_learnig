"""Refine ZNCC ball detections using background subtraction within the search ROI.

Optional template replacement is bounded relative to the ORIGINAL cropped
PNG template, not the most recently updated template. No robot commands.
"""
import cv2
import numpy as np

from .template_matching import Detection, Template


class BallRefiner:
    def __init__(self, scale_refine_bgs=3, iou_regine_bgs=0.25,
                 replace_refine_bgs=False, scale_refine_template_min=0.5,
                 scale_refine_template_max=2.0):
        self.scale_refine_bgs = float(scale_refine_bgs)
        self.iou_regine_bgs = float(iou_regine_bgs)
        self.replace_refine_bgs = bool(replace_refine_bgs)
        self.scale_refine_template_min = float(scale_refine_template_min)
        self.scale_refine_template_max = float(scale_refine_template_max)
        if not np.isfinite([self.scale_refine_bgs, self.iou_regine_bgs,
                            self.scale_refine_template_min,
                            self.scale_refine_template_max]).all():
            raise ValueError('BGS refinement parameters must be finite')
        if self.scale_refine_bgs < 1 or not 0 <= self.iou_regine_bgs <= 1:
            raise ValueError('Invalid BGS scale or IoU threshold')
        if not 0 < self.scale_refine_template_min <= self.scale_refine_template_max:
            raise ValueError('Require 0 < scale_refine_template_min <= scale_refine_template_max')
        self.baseline = None

    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        overlap = max(0, min(ax+aw, bx+bw)-max(ax, bx))*max(0, min(ay+ah, by+bh)-max(ay, by))
        union = aw*ah+bw*bh-overlap
        return overlap/union if union > 0 else 0.0

    def _original(self, matcher, detection):
        # The original bank is populated from cropped/ PNGs by TemplateMatcher.
        bank = getattr(matcher, 'original_templates', {}).get(detection.object_id)
        if bank is None:
            raise RuntimeError('TemplateMatcher must preserve original_templates for bounded updates')
        return next((t for t in bank if t.name == detection.template), None)

    def refine(self, image, detection, roi, matcher):
        if not detection.found:
            return detection, False
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        height, width = gray.shape
        top, left, rw, rh = map(int, roi)
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left+rw), min(height, top+rh)
        if x1 <= x0 or y1 <= y0:
            return detection, False
        crop = gray[y0:y1, x0:x1]
        if self.baseline is None or self.baseline.shape != crop.shape:
            self.baseline = crop.copy()
            return detection, False

        # Restrict the foreground analysis to a neighborhood of the ZNCC match.
        cx, cy = detection.center
        radius_x = self.scale_refine_bgs*detection.width/2
        radius_y = self.scale_refine_bgs*detection.height/2
        sx0, sy0 = max(x0, int(cx-radius_x)), max(y0, int(cy-radius_y))
        sx1, sy1 = min(x1, int(cx+radius_x)), min(y1, int(cy+radius_y))
        if sx1 <= sx0 or sy1 <= sy0:
            return detection, False
        current = gray[sy0:sy1, sx0:sx1]
        background = self.baseline[sy0-y0:sy1-y0, sx0-x0:sx1-x0]
        difference = cv2.absdiff(current, background)
        _, mask = cv2.threshold(difference, 20, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return detection, False
        candidates = []
        previous_box = (detection.x, detection.y, detection.width, detection.height)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 3 or h < 3:
                continue
            box = (sx0+x, sy0+y, w, h)
            overlap = self._iou(previous_box, box)
            if overlap >= self.iou_regine_bgs:
                candidates.append((overlap, box))
        if not candidates:
            return detection, False
        _, (x, y, w, h) = max(candidates, key=lambda item: item[0])
        refined = Detection(detection.object_id, True, detection.score,
                            float(x), float(y), int(w), int(h),
                            detection.template, detection.search_mode)

        if self.replace_refine_bgs:
            original = self._original(matcher, detection)
            if original is None:
                return refined, True
            # Compare BOTH dimensions against the original cropped PNG.
            scale_w = w/original.width
            scale_h = h/original.height
            if (self.scale_refine_template_min <= scale_w <= self.scale_refine_template_max
                    and self.scale_refine_template_min <= scale_h <= self.scale_refine_template_max):
                patch = gray[y:y+h, x:x+w].copy()
                if patch.shape == (h, w) and patch.std() > 1e-6:
                    updated = Template(original.name, patch, w, h)
                    bank = matcher.templates[detection.object_id]
                    matcher.templates[detection.object_id] = [
                        updated if item.name == original.name else item for item in bank
                    ]
                    matcher.last_template[detection.object_id] = updated
        return refined, True
