"""Measure raw Klein drift in unchanged context outside replacement rectangles."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class KleinRetryPolicy:
    enabled: bool = True
    max_retries: int = 2
    brightness_limit: float = 20.0
    color_limit: float = 2.0
    strip_width: int = 4
    gap: int = 2
    selection: str = "balanced"

    def __post_init__(self):
        if self.selection not in ("balanced", "color_first"):
            raise ValueError("selection must be balanced or color_first")
        for name, minimum, maximum in (("max_retries", 0, 10), ("strip_width", 1, 64), ("gap", 0, 64)):
            value = getattr(self, name)
            if int(value) != value or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
        for name in ("brightness_limit", "color_limit"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a finite positive number")


def candidate_rank(metrics, policy):
    """Stable lexicographic ranking; equality keeps the earlier candidate."""
    if policy.selection == "color_first":
        return (max((s["color"] for s in metrics["sides"]), default=0.),
                max((s["brightness"] for s in metrics["sides"]), default=0.))
    return (metrics["score"],)


def score_klein_context(original, raw, replacement_mask, policy):
    """Compare same-position pixels in Lab (L 0–100); lower score is better."""
    original = original.convert("RGB")
    raw = raw.convert("RGB")
    if raw.size != original.size:
        raw = raw.resize(original.size, Image.Resampling.LANCZOS)
    mask = np.asarray(replacement_mask, dtype=bool)
    if mask.shape != (original.height, original.width):
        raise ValueError("Quality mask must match the original crop")
    lab = []
    for image in (original, raw):
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        lab.append(cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 1), cv2.COLOR_RGB2LAB))
    difference = lab[1] - lab[0]
    brightness = np.abs(difference[:, :, 0])
    color = np.linalg.norm(difference[:, :, 1:3], axis=2)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sides = []
    width, gap = int(policy.strip_width), int(policy.gap)
    h, w = mask.shape
    for region, (x, y, rw, rh, _) in enumerate(stats[1:count], 1):
        boxes = {
            "top": (x, y-gap-width, x+rw, y-gap),
            "bottom": (x, y+rh+gap, x+rw, y+rh+gap+width),
            "left": (x-gap-width, y, x-gap, y+rh),
            "right": (x+rw+gap, y, x+rw+gap+width, y+rh),
        }
        for name, (x0, y0, x1, y1) in boxes.items():
            x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
            y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
            valid = ~mask[y0:y1, x0:x1]
            samples = int(valid.sum())
            if not samples:
                continue
            l_mean = float(brightness[y0:y1, x0:x1][valid].mean())
            ab_mean = float(color[y0:y1, x0:x1][valid].mean())
            sides.append(dict(region=region, side=name, samples=samples,
                brightness=l_mean, color=ab_mean,
                failed=l_mean > policy.brightness_limit or ab_mean > policy.color_limit))
    score = max((max(s["brightness"] / policy.brightness_limit,
                     s["color"] / policy.color_limit) for s in sides), default=0.0)
    return dict(available=bool(sides), passed=not any(s["failed"] for s in sides),
                score=score, sides=sides)
