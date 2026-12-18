# Modified from meangrinch/MangaTranslator v1.20.2 (Apache-2.0).
from contextlib import nullcontext
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from core.caching import get_cache
from core.inspection import emit_inspection
from core.device import get_best_device
from core.ml.model_manager import ModelType, get_model_manager
from utils.exceptions import ImageProcessingError
from utils.logging import log_message

# OSB Detection Parameters
OSB_BUBBLE_MATCH_IOA_THRESHOLD = (
    0.2  # Minimum text-box overlap ratio for OSB assignment
)
OSB_TEXT_FREE_BYPASS_MAX_BUBBLE_IOA = 0.60
OSB_MASK_OUTSIDE_RESCUE_MAX_COVERAGE = 0.12
OSB_MASK_OUTSIDE_RESCUE_MIN_BBOX_IOA = 0.10
OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_BBOX_IOA = 0.32
OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_COVERAGE = 0.26
OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_COVERAGE_RATIO = 1.02
OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MIN_OUTSIDE_SPAN_RATIO = 0.50
OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_AREA_RATIO = 1.25
OSB_PARTIAL_SFX_RESCUE_MAX_MASK_COVERAGE = 0.45
OSB_PARTIAL_SFX_RESCUE_MIN_BUBBLE_IOA = 0.10
OSB_PARTIAL_SFX_RESCUE_MAX_BUBBLE_IOA = 0.55
OSB_PARTIAL_SFX_RESCUE_MIN_ASPECT = 1.65
OSB_PARTIAL_SFX_RESCUE_MAX_HEIGHT_RATIO = 0.12
OSB_EDGE_SFX_RESCUE_MIN_BUBBLE_IOA = 0.35
OSB_EDGE_SFX_RESCUE_MAX_AREA_RATIO = 0.16
OSB_EDGE_SFX_RESCUE_MAX_WIDTH_RATIO = 0.48
OSB_EDGE_SFX_RESCUE_MAX_HEIGHT_RATIO = 0.50
OSB_EDGE_SFX_RESCUE_EDGE_BAND_RATIO = 0.24
OSB_EDGE_SFX_RESCUE_MAX_EDGE_GAP_RATIO = 0.12
OSB_EDGE_SFX_RESCUE_MAX_EDGE_GAP_PX = 14.0
OSB_EDGE_SFX_RESCUE_MAX_MASK_COVERAGE = 0.45
OSB_NESTED_PARENT_REPLACE_MIN_PARENT_AREA = 40000
OSB_NESTED_PARENT_REPLACE_MIN_PARENT_SHORT_SIDE = 140
OSB_NESTED_PARENT_REPLACE_MIN_PARENT_LONG_SIDE = 240
OSB_NESTED_PARENT_REPLACE_MIN_CHILD_CONF = 0.70
OSB_NESTED_PARENT_REPLACE_CONF_MARGIN = 0.04
OSB_NESTED_PARENT_REPLACE_MIN_CHILD_AREA_RATIO = 0.18
OSB_NESTED_PARENT_REPLACE_MAX_CHILD_AREA_RATIO = 0.78
OSB_NESTED_PARENT_REPLACE_SINGLE_CONF_ADVANTAGE = 0.14
OSB_NESTED_PARENT_REPLACE_MAX_SINGLE_CHILD_AREA_RATIO = 0.55


class OutsideTextDetector:
    """Detects text outside speech bubbles to isolate SFX/captions from dialogue."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        hf_token: Optional[str] = None,
    ):
        """Initialize the outside text detector.

        Args:
            device: PyTorch device to use. Auto-detects if None.
            hf_token: Hugging Face token for gated repo access.
        """
        self.device = device if device is not None else get_best_device()
        self.hf_token = hf_token
        self.manager = get_model_manager()
        self.cache = get_cache()

    def boxes_overlap(self, box1, box2):
        """Check if two bounding boxes overlap (have non-zero intersection).

        Args:
            box1: Bounding box in [x_min, y_min, x_max, y_max] format.
            box2: Bounding box in YOLO format [x_min, y_min, x_max, y_max].

        Returns:
            bool: True if boxes overlap, False otherwise.
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        return not (
            x1_max <= x2_min or x2_max <= x1_min or y1_max <= y2_min or y2_max <= y1_min
        )

    def box_intersection_area(self, box1, box2) -> float:
        """Return the intersection area between two xyxy boxes."""
        x_min = max(box1[0], box2[0])
        y_min = max(box1[1], box2[1])
        x_max = min(box1[2], box2[2])
        y_max = min(box1[3], box2[3])
        return max(0.0, x_max - x_min) * max(0.0, y_max - y_min)

    def box_area(self, box) -> float:
        """Return the area of an xyxy box."""
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    def box_ioa(self, inner_box, outer_box) -> float:
        """Return intersection over the first box area."""
        inner_area = self.box_area(inner_box)
        if inner_area <= 0.0:
            return 0.0
        return self.box_intersection_area(inner_box, outer_box) / inner_area

    def point_in_box(self, point_x: float, point_y: float, box) -> bool:
        """Return True if a point lies inside an xyxy box."""
        return box[0] <= point_x <= box[2] and box[1] <= point_y <= box[3]

    def normalize_box(self, box):
        if box is None:
            return None
        if hasattr(box, "detach"):
            box = box.detach().cpu().numpy()
        if hasattr(box, "tolist"):
            box = box.tolist()
        if len(box) != 4:
            return None
        try:
            return [float(v) for v in box]
        except (TypeError, ValueError):
            return None

    def text_box_meaningfully_matches_bubble(self, text_box, bubble_box) -> bool:
        """Return True when a text box meaningfully belongs to a bubble box."""
        intersection = self.box_intersection_area(text_box, bubble_box)
        if intersection <= 0.0:
            return False

        text_area = self.box_area(text_box)
        if text_area <= 0.0:
            return False

        center_x = (text_box[0] + text_box[2]) / 2.0
        center_y = (text_box[1] + text_box[3]) / 2.0
        return (
            intersection / text_area >= OSB_BUBBLE_MATCH_IOA_THRESHOLD
            or self.point_in_box(center_x, center_y, bubble_box)
        )

    def text_box_matches_any_text_free(self, text_box, text_free_boxes) -> bool:
        """Return True when the OSB candidate clearly belongs to a text_free box."""
        if not text_free_boxes:
            return False
        for tf_box in text_free_boxes:
            normalized = self.normalize_box(tf_box)
            if normalized is None:
                continue
            if self.text_box_meaningfully_matches_bubble(text_box, normalized):
                return True
        return False

    def _clip_box_to_image(self, box, img_w: int, img_h: int):
        normalized = self.normalize_box(box)
        if normalized is None:
            return None
        x1, y1, x2, y2 = normalized
        x1 = max(0, min(img_w, int(round(x1))))
        y1 = max(0, min(img_h, int(round(y1))))
        x2 = max(0, min(img_w, int(round(x2))))
        y2 = max(0, min(img_h, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    def _dedupe_osb_results(self, results):
        deduped = []
        for bbox, conf in results:
            normalized = self.normalize_box(bbox)
            if normalized is None:
                continue
            duplicate = False
            for kept_bbox, _ in deduped:
                if (
                    self.box_ioa(normalized, kept_bbox) >= 0.92
                    and self.box_ioa(kept_bbox, normalized) >= 0.92
                ):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append((normalized, conf))
        return deduped

    def _find_non_text_free_ink_bbox(
        self,
        image_cv: np.ndarray,
        host_box,
        contained_text_free_boxes,
    ):
        """Find leftover glyph ink in an oversized OSB box after excluding text_free."""
        img_h, img_w = image_cv.shape[:2]
        host = self._clip_box_to_image(host_box, img_w, img_h)
        if host is None:
            return None

        x1, y1, x2, y2 = host
        crop = image_cv[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        local_mean = float(np.mean(gray))
        if local_mean >= 150.0:
            ink_mask = gray <= 175
        else:
            ink_mask = gray >= 205

        # Keep the split anchored to glyphs/borders, not halftone noise.
        ink_mask &= (gray <= 235) if local_mean >= 150.0 else (gray >= 180)

        exclude = np.zeros_like(ink_mask, dtype=bool)
        for tf_box in contained_text_free_boxes:
            tf = self._clip_box_to_image(tf_box, img_w, img_h)
            if tf is None:
                continue
            tx1, ty1, tx2, ty2 = tf
            margin = 8
            lx1 = max(0, tx1 - x1 - margin)
            ly1 = max(0, ty1 - y1 - margin)
            lx2 = min(x2 - x1, tx2 - x1 + margin)
            ly2 = min(y2 - y1, ty2 - y1 + margin)
            if lx2 > lx1 and ly2 > ly1:
                exclude[ly1:ly2, lx1:lx2] = True

        ink_mask &= ~exclude
        if int(np.count_nonzero(ink_mask)) < 35:
            return None

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 13))
        connected = cv2.dilate(ink_mask.astype(np.uint8), kernel, iterations=1)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            connected, connectivity=8
        )

        candidate_pixels = np.zeros_like(ink_mask, dtype=bool)
        crop_area = max(1, (x2 - x1) * (y2 - y1))
        crop_h, crop_w = ink_mask.shape[:2]
        for label in range(1, num_labels):
            cx, cy, cw, ch, area = stats[label]
            if area < 40 or cw < 6 or ch < 18:
                continue
            if area > crop_area * 0.70:
                continue
            component = labels == label
            original_ink = ink_mask & component
            if int(np.count_nonzero(original_ink)) < 20:
                continue
            touches_crop_edge = (
                cx <= 1
                or cy <= 1
                or cx + cw >= crop_w - 1
                or cy + ch >= crop_h - 1
            )
            tall_text_like = ch >= 40 and cw <= max(45, int(ch * 0.45))
            compact_text_like = ch >= 28 and cw >= 10 and area <= crop_area * 0.20
            if not tall_text_like and not compact_text_like:
                continue
            if touches_crop_edge and not tall_text_like:
                continue
            candidate_pixels |= component

        if not np.any(candidate_pixels):
            return None

        ys, xs = np.where(candidate_pixels)
        lx1 = int(xs.min())
        ly1 = int(ys.min())
        lx2 = int(xs.max()) + 1
        ly2 = int(ys.max()) + 1

        margin = 6
        out = [
            max(0, x1 + lx1 - margin),
            max(0, y1 + ly1 - margin),
            min(img_w, x1 + lx2 + margin),
            min(img_h, y1 + ly2 + margin),
        ]
        if out[2] - out[0] < 12 or out[3] - out[1] < 24:
            return None

        for tf_box in contained_text_free_boxes:
            tf = self._clip_box_to_image(tf_box, img_w, img_h)
            if tf is None:
                continue
            if self.box_ioa(out, tf) >= 0.45 or self.box_ioa(tf, out) >= 0.45:
                return None

        return out

    def split_mixed_text_free_osb_results(
        self,
        results,
        text_free_boxes,
        image_cv: np.ndarray,
        verbose: bool = False,
    ):
        """Split oversized OSB detections that mix text_free captions with other text."""
        if not results or not text_free_boxes:
            return results

        img_h, img_w = image_cv.shape[:2]
        normalized_text_free = []
        for tf_box in text_free_boxes:
            clipped = self._clip_box_to_image(tf_box, img_w, img_h)
            if clipped is not None:
                normalized_text_free.append(clipped)

        if not normalized_text_free:
            return results

        split_results = []
        split_count = 0
        text_free_used = set()

        for bbox, conf in results:
            clipped_bbox = self._clip_box_to_image(bbox, img_w, img_h)
            if clipped_bbox is None:
                continue

            contained_tfs = []
            contained_tf_indices = []
            for tf_idx, tf_box in enumerate(normalized_text_free):
                tf_center_x = (tf_box[0] + tf_box[2]) / 2.0
                tf_center_y = (tf_box[1] + tf_box[3]) / 2.0
                if (
                    self.box_ioa(tf_box, clipped_bbox) >= 0.75
                    or self.point_in_box(tf_center_x, tf_center_y, clipped_bbox)
                ):
                    contained_tfs.append(tf_box)
                    contained_tf_indices.append(tf_idx)

            if not contained_tfs:
                split_results.append((clipped_bbox, conf))
                continue

            tf_area = sum(max(1.0, self.box_area(tf_box)) for tf_box in contained_tfs)
            host_area = max(1.0, self.box_area(clipped_bbox))
            oversized = host_area / tf_area >= 1.45
            leftover_bbox = (
                self._find_non_text_free_ink_bbox(
                    image_cv,
                    clipped_bbox,
                    contained_tfs,
                )
                if oversized
                else None
            )

            if leftover_bbox is None:
                split_results.append((clipped_bbox, conf))
                continue

            for tf_idx, tf_box in zip(contained_tf_indices, contained_tfs):
                split_results.append((tf_box, max(float(conf), 0.50)))
                text_free_used.add(tf_idx)
            split_results.append((leftover_bbox, float(conf)))
            split_count += 1
            log_message(
                "Split oversized text_free OSB candidate: "
                f"{tuple(clipped_bbox)} -> "
                f"{[tuple(tf) for tf in contained_tfs]} + {tuple(leftover_bbox)}",
                verbose=verbose,
                always_print=True,
            )

        for tf_idx, tf_box in enumerate(normalized_text_free):
            if tf_idx in text_free_used:
                continue
            if any(
                self.text_box_meaningfully_matches_bubble(tf_box, result[0])
                for result in split_results
            ):
                continue
            split_results.append((tf_box, 0.50))
            log_message(
                f"Added missing text_free OSB fallback: {tuple(tf_box)}",
                verbose=verbose,
                always_print=True,
            )

        if split_count:
            before = len(results)
            split_results = self._dedupe_osb_results(split_results)
            log_message(
                f"Split {split_count} mixed text_free OSB region(s): "
                f"{before} -> {len(split_results)}",
                verbose=verbose,
                always_print=True,
            )

        return split_results

    def mask_coverage(self, mask, box) -> float:
        """Return how much of an xyxy box is covered by a bool/uint8 mask."""
        if mask is None:
            return 1.0
        normalized = self.normalize_box(box)
        if normalized is None:
            return 1.0
        try:
            mask_np = np.asarray(mask)
            if mask_np.ndim == 3:
                mask_np = mask_np[..., 0]
            h, w = mask_np.shape[:2]
            x0 = max(0, min(w, int(round(normalized[0]))))
            y0 = max(0, min(h, int(round(normalized[1]))))
            x1 = max(0, min(w, int(round(normalized[2]))))
            y1 = max(0, min(h, int(round(normalized[3]))))
            if x1 <= x0 or y1 <= y0:
                return 1.0
            region = mask_np[y0:y1, x0:x1]
            if region.size == 0:
                return 1.0
            return float(np.count_nonzero(region)) / float(region.size)
        except Exception:
            return 1.0

    def point_in_mask(self, mask, point_x: float, point_y: float) -> bool:
        """Return True if a point lies inside a bool/uint8 mask."""
        if mask is None:
            return False
        try:
            mask_np = np.asarray(mask)
            if mask_np.ndim == 3:
                mask_np = mask_np[..., 0]
            h, w = mask_np.shape[:2]
            x = int(round(point_x))
            y = int(round(point_y))
            return 0 <= x < w and 0 <= y < h and bool(mask_np[y, x])
        except Exception:
            return False

    def should_rescue_mask_outside_osb(self, text_box, bubble_box, bubble_mask) -> bool:
        """Keep YOLO_2-adjacent OSB when it overlaps only the bubble bbox, not the mask."""
        if bubble_mask is None:
            return False
        if not self.boxes_overlap(text_box, bubble_box):
            return False

        center_x = (text_box[0] + text_box[2]) / 2.0
        center_y = (text_box[1] + text_box[3]) / 2.0
        bbox_ioa = self.box_ioa(text_box, bubble_box)
        center_inside_bbox = self.point_in_box(center_x, center_y, bubble_box)
        if (
            bbox_ioa < OSB_MASK_OUTSIDE_RESCUE_MIN_BBOX_IOA
            and not center_inside_bbox
        ):
            return False

        coverage = self.mask_coverage(bubble_mask, text_box)
        center_inside_mask = self.point_in_mask(bubble_mask, center_x, center_y)
        return (
            not center_inside_mask
            and coverage <= OSB_MASK_OUTSIDE_RESCUE_MAX_COVERAGE
        )

    def should_rescue_ambiguous_mask_outside_osb(
        self, text_box, bubble_box, bubble_mask
    ) -> bool:
        """Rescue OSB barely filtered by a bubble bbox when the mask says it is outside.

        This keeps the global bubble-overlap threshold strict for dialogue, but saves
        side text/SFX whose detector rectangle clips a speech-bubble bbox while the
        actual segmentation mask barely covers the candidate.
        """
        if bubble_mask is None:
            return False

        text_box = self.normalize_box(text_box)
        bubble_box = self.normalize_box(bubble_box)
        if text_box is None or bubble_box is None:
            return False
        if not self.boxes_overlap(text_box, bubble_box):
            return False

        bbox_ioa = self.box_ioa(text_box, bubble_box)
        if not (
            OSB_BUBBLE_MATCH_IOA_THRESHOLD
            <= bbox_ioa
            <= OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_BBOX_IOA
        ):
            return False

        text_w = max(0.0, text_box[2] - text_box[0])
        text_h = max(0.0, text_box[3] - text_box[1])
        bubble_w = max(0.0, bubble_box[2] - bubble_box[0])
        bubble_h = max(0.0, bubble_box[3] - bubble_box[1])
        if min(text_w, text_h, bubble_w, bubble_h) <= 0.0:
            return False

        text_area = text_w * text_h
        bubble_area = bubble_w * bubble_h
        if (
            text_area / max(1.0, bubble_area)
            > OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_AREA_RATIO
        ):
            return False

        center_x = (text_box[0] + text_box[2]) / 2.0
        center_y = (text_box[1] + text_box[3]) / 2.0
        if self.point_in_box(center_x, center_y, bubble_box):
            return False
        if self.point_in_mask(bubble_mask, center_x, center_y):
            return False

        left_out = max(0.0, bubble_box[0] - text_box[0])
        right_out = max(0.0, text_box[2] - bubble_box[2])
        top_out = max(0.0, bubble_box[1] - text_box[1])
        bottom_out = max(0.0, text_box[3] - bubble_box[3])
        outside_span_ratio = max(
            left_out / text_w,
            right_out / text_w,
            top_out / text_h,
            bottom_out / text_h,
        )
        if (
            outside_span_ratio
            < OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MIN_OUTSIDE_SPAN_RATIO
        ):
            return False

        coverage = self.mask_coverage(bubble_mask, text_box)
        max_coverage = min(
            OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_COVERAGE,
            bbox_ioa * OSB_AMBIGUOUS_MASK_OUTSIDE_RESCUE_MAX_COVERAGE_RATIO,
        )
        return coverage <= max_coverage

    def should_rescue_partial_sfx_outside_bubble(
        self, text_box, bubble_box, bubble_mask
    ) -> bool:
        """Keep wide SFX that crosses a speech-bubble bbox edge.

        Some slanted SFX sit on top of a speech-bubble tail.  Their detector box can
        have its center inside the bubble bbox/mask even though most glyph ink is
        outside the actual bubble.  Dialogue text remains fully covered by the mask,
        so keep this rescue narrow: wide/short boxes only, partial bbox overlap only,
        and less than half of the candidate covered by the bubble mask.
        """
        if bubble_mask is None:
            return False
        text_box = self.normalize_box(text_box)
        bubble_box = self.normalize_box(bubble_box)
        if text_box is None or bubble_box is None:
            return False
        if not self.boxes_overlap(text_box, bubble_box):
            return False

        width = max(0.0, text_box[2] - text_box[0])
        height = max(0.0, text_box[3] - text_box[1])
        if width <= 0.0 or height <= 0.0:
            return False
        if width / height < OSB_PARTIAL_SFX_RESCUE_MIN_ASPECT:
            return False

        try:
            mask_h = int(np.asarray(bubble_mask).shape[0])
        except Exception:
            mask_h = 0
        if mask_h > 0 and height > mask_h * OSB_PARTIAL_SFX_RESCUE_MAX_HEIGHT_RATIO:
            return False

        bbox_ioa = self.box_ioa(text_box, bubble_box)
        if not (
            OSB_PARTIAL_SFX_RESCUE_MIN_BUBBLE_IOA
            <= bbox_ioa
            <= OSB_PARTIAL_SFX_RESCUE_MAX_BUBBLE_IOA
        ):
            return False

        coverage = self.mask_coverage(bubble_mask, text_box)
        return coverage <= OSB_PARTIAL_SFX_RESCUE_MAX_MASK_COVERAGE

    def should_rescue_edge_sfx_inside_bubble(
        self, text_box, bubble_box, bubble_mask=None
    ) -> bool:
        """Keep only small effect marks hugging a speech-bubble edge.

        This is intentionally narrow.  Dialogue text boxes can sit fully inside a
        speech bubble, so this rescues only compact candidates whose box is small
        relative to the bubble and visibly anchored to one bubble edge.
        """
        text_box = self.normalize_box(text_box)
        bubble_box = self.normalize_box(bubble_box)
        if text_box is None or bubble_box is None:
            return False
        if not self.boxes_overlap(text_box, bubble_box):
            return False

        text_w = max(0.0, text_box[2] - text_box[0])
        text_h = max(0.0, text_box[3] - text_box[1])
        bubble_w = max(0.0, bubble_box[2] - bubble_box[0])
        bubble_h = max(0.0, bubble_box[3] - bubble_box[1])
        if min(text_w, text_h, bubble_w, bubble_h) <= 0.0:
            return False

        if self.box_ioa(text_box, bubble_box) < OSB_EDGE_SFX_RESCUE_MIN_BUBBLE_IOA:
            return False

        text_area = text_w * text_h
        bubble_area = bubble_w * bubble_h
        if text_area / max(1.0, bubble_area) > OSB_EDGE_SFX_RESCUE_MAX_AREA_RATIO:
            return False
        if text_w / bubble_w > OSB_EDGE_SFX_RESCUE_MAX_WIDTH_RATIO:
            return False
        if text_h / bubble_h > OSB_EDGE_SFX_RESCUE_MAX_HEIGHT_RATIO:
            return False

        center_x = (text_box[0] + text_box[2]) / 2.0
        center_y = (text_box[1] + text_box[3]) / 2.0
        if bubble_mask is not None:
            if self.point_in_mask(bubble_mask, center_x, center_y):
                return False
            if (
                self.mask_coverage(bubble_mask, text_box)
                > OSB_EDGE_SFX_RESCUE_MAX_MASK_COVERAGE
            ):
                return False

        rel_x = (center_x - bubble_box[0]) / bubble_w
        rel_y = (center_y - bubble_box[1]) / bubble_h
        edge_band = OSB_EDGE_SFX_RESCUE_EDGE_BAND_RATIO
        center_near_edge = (
            rel_x <= edge_band
            or rel_x >= 1.0 - edge_band
            or rel_y <= edge_band
            or rel_y >= 1.0 - edge_band
        )
        if not center_near_edge:
            return False

        max_edge_gap = min(
            OSB_EDGE_SFX_RESCUE_MAX_EDGE_GAP_PX,
            max(6.0, min(bubble_w, bubble_h) * OSB_EDGE_SFX_RESCUE_MAX_EDGE_GAP_RATIO),
        )
        edge_gap = min(
            abs(text_box[0] - bubble_box[0]),
            abs(text_box[2] - bubble_box[2]),
            abs(text_box[1] - bubble_box[1]),
            abs(text_box[3] - bubble_box[3]),
        )
        return edge_gap <= max_edge_gap

    def box_is_inside(self, box1, box2, threshold=0.9):
        """Check if box1 is significantly contained inside box2 (IoA > threshold).

        Args:
            box1: Inner bounding box [x1, y1, x2, y2].
            box2: Outer bounding box [x1, y1, x2, y2].
            threshold: Intersection over Area threshold (default 0.9).

        Returns:
            bool: True if box1 is contained in box2, False otherwise.
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_w = max(0, inter_x_max - inter_x_min)
        inter_h = max(0, inter_y_max - inter_y_min)
        intersection = inter_w * inter_h

        area1 = (x1_max - x1_min) * (y1_max - y1_min)

        if area1 <= 0:
            return False

        ioa = intersection / area1
        return ioa > threshold

    def _nested_children_should_replace_parent(self, parent_result, all_results) -> bool:
        """Prefer confident inner OSB text boxes over a large frame-like parent box."""
        parent_box = self.normalize_box(parent_result[0])
        if parent_box is None:
            return False

        parent_area = self.box_area(parent_box)
        if parent_area < OSB_NESTED_PARENT_REPLACE_MIN_PARENT_AREA:
            return False
        parent_w = max(0.0, parent_box[2] - parent_box[0])
        parent_h = max(0.0, parent_box[3] - parent_box[1])
        if (
            min(parent_w, parent_h)
            < OSB_NESTED_PARENT_REPLACE_MIN_PARENT_SHORT_SIDE
            or max(parent_w, parent_h)
            < OSB_NESTED_PARENT_REPLACE_MIN_PARENT_LONG_SIDE
        ):
            return False

        try:
            parent_conf = float(parent_result[1])
        except (TypeError, ValueError, IndexError):
            parent_conf = 0.0

        eligible_children = []
        for child_result in all_results:
            if child_result is parent_result:
                continue
            child_box = self.normalize_box(child_result[0])
            if child_box is None:
                continue
            child_area = self.box_area(child_box)
            if child_area <= 0.0:
                continue

            child_area_ratio = child_area / parent_area
            if (
                child_area_ratio >= OSB_NESTED_PARENT_REPLACE_MAX_CHILD_AREA_RATIO
                or not self.box_is_inside(child_box, parent_box, threshold=0.88)
            ):
                continue

            try:
                child_conf = float(child_result[1])
            except (TypeError, ValueError, IndexError):
                child_conf = 0.0
            if child_conf < OSB_NESTED_PARENT_REPLACE_MIN_CHILD_CONF:
                continue
            if child_conf + OSB_NESTED_PARENT_REPLACE_CONF_MARGIN < parent_conf:
                continue

            eligible_children.append((child_area, child_conf))

        if len(eligible_children) >= 2:
            child_area_ratio = sum(area for area, _ in eligible_children) / parent_area
            return (
                OSB_NESTED_PARENT_REPLACE_MIN_CHILD_AREA_RATIO
                <= child_area_ratio
                <= OSB_NESTED_PARENT_REPLACE_MAX_CHILD_AREA_RATIO
            )

        if len(eligible_children) == 1:
            child_area, child_conf = eligible_children[0]
            child_area_ratio = child_area / parent_area
            return (
                child_conf
                >= parent_conf + OSB_NESTED_PARENT_REPLACE_SINGLE_CONF_ADVANTAGE
                and child_area_ratio
                <= OSB_NESTED_PARENT_REPLACE_MAX_SINGLE_CHILD_AREA_RATIO
                and child_area_ratio
                >= OSB_NESTED_PARENT_REPLACE_MIN_CHILD_AREA_RATIO
            )

        return False

    def filter_nested_detections(self, results):
        """Remove detections fully contained in larger ones to avoid duplicates.

        Args:
            results: List of detection results (bbox, text, confidence).

        Returns:
            list: Filtered results with nested detections removed.
        """
        if len(results) <= 1:
            return results

        # Prioritize larger detections to avoid removing important text
        def get_area(result):
            bbox = result[0]
            x_min, y_min, x_max, y_max = bbox
            return (x_max - x_min) * (y_max - y_min)

        sorted_results = sorted(results, key=get_area, reverse=True)
        filtered_results = []

        for i, current_result in enumerate(sorted_results):
            is_nested = False
            current_bbox = current_result[0]

            if self._nested_children_should_replace_parent(current_result, results):
                continue

            for kept_result in filtered_results:
                kept_bbox = kept_result[0]
                if self.box_is_inside(current_bbox, kept_bbox):
                    is_nested = True
                    break

            if not is_nested:
                filtered_results.append(current_result)

        return filtered_results

    def unload_models(self):
        """Unload OCR models via model manager to free GPU/CPU memory."""
        self.manager.unload_ocr_models()

    def detect_outside_text(
        self,
        image_path: str,
        yolo_model_path: Optional[str] = None,
        confidence: float = 0.6,
        conjoined_confidence: float = 0.35,
        verbose: bool = False,
        image_override: Optional[Image.Image] = None,
        existing_bubbles: Optional[List] = None,
        text_free_boxes: Optional[List] = None,
        bubble_detector_model: str = "yolo_1",
        strict: bool = False,
    ):
        """Detect non-dialogue text by subtracting YOLO speech bubbles from OCR results.

        Args:
            image_path: Path to the input image.
            yolo_model_path: Optional custom YOLO model path.
            confidence: Confidence threshold for primary YOLO model detections.
            conjoined_confidence: Confidence threshold for secondary YOLO model (conjoined bubble detection).
            verbose: If True, logs intermediate steps.
            text_free_boxes: Optional list of text_free regions to use as fallback OSB detections.

        Returns:
            list: Detected regions outside bubbles as (bbox, confidence).
        """
        if image_override is None and not os.path.exists(image_path):
            raise FileNotFoundError(f"Error: The file '{image_path}' was not found.")

        try:
            if image_override is not None:
                image_pil = (
                    image_override
                    if image_override.mode == "RGB"
                    else image_override.convert("RGB")
                )
                image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
            else:
                image_cv = cv2.imread(str(image_path))
                if image_cv is None:
                    raise ImageProcessingError(f"Could not read image at {image_path}")
                image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
            image_name = image_path if image_override is None else "override"
            log_message(
                f"Processing image: {image_name} "
                f"({image_cv.shape[1]}x{image_cv.shape[0]})",
                verbose=verbose,
            )
        except Exception as e:
            raise ImageProcessingError(f"Error loading image: {e}")

        provided_bubble_boxes = None
        provided_bubble_mask = None
        using_provided_bubbles = False
        if existing_bubbles is not None:
            try:
                img_h, img_w = image_cv.shape[:2]
                provided_bubble_boxes = []
                provided_mask = np.zeros((img_h, img_w), dtype=bool)
                for b in existing_bubbles:
                    bbox = b.get("bbox") if isinstance(b, dict) else b
                    if bbox is None or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = bbox
                    provided_bubble_boxes.append(
                        [float(x0), float(y0), float(x1), float(y1)]
                    )
                    mask_added = False
                    mask = b.get("sam_mask") if isinstance(b, dict) else None
                    if mask is not None:
                        mask_np = np.asarray(mask)
                        if mask_np.ndim == 3:
                            mask_np = mask_np[..., 0]
                        if mask_np.shape[:2] == (img_h, img_w):
                            provided_mask |= mask_np > 0
                            mask_added = True
                    if not mask_added:
                        bx0 = max(0, min(img_w, int(round(float(x0)))))
                        by0 = max(0, min(img_h, int(round(float(y0)))))
                        bx1 = max(0, min(img_w, int(round(float(x1)))))
                        by1 = max(0, min(img_h, int(round(float(y1)))))
                        if bx1 > bx0 and by1 > by0:
                            provided_mask[by0:by1, bx0:bx1] = True
                if provided_bubble_boxes:
                    log_message(
                        f"Using {len(provided_bubble_boxes)} provided bubble boxes for OSB filtering",
                        verbose=verbose,
                    )
                if provided_bubble_boxes:
                    provided_bubble_mask = provided_mask
            except Exception as e:
                log_message(
                    f"Warning: Failed to parse provided bubbles: {e}. Falling back to YOLO.",
                    always_print=True,
                )
                provided_bubble_boxes = None
                provided_bubble_mask = None

        text_free_boxes = list(text_free_boxes) if text_free_boxes else []

        if provided_bubble_boxes:
            using_provided_bubbles = True
            yolo_boxes = torch.tensor(
                provided_bubble_boxes, device=self.device, dtype=torch.float32
            )
            num_yolo_boxes = len(yolo_boxes)
            log_message(
                f"Skipping YOLO; using provided bubbles ({num_yolo_boxes})",
                verbose=verbose,
            )
        else:
            log_message("Running YOLO detection for speech bubbles...", verbose=verbose)

            sb_model_path = (
                str(self.manager.model_paths[ModelType.YOLO_SPEECH_BUBBLE])
                if yolo_model_path is None
                else yolo_model_path
            )
            sb_cache_key = self.cache.get_yolo_cache_key(
                image_pil, sb_model_path, confidence
            )
            cached_sb = self.cache.get_yolo_detection(sb_cache_key)

            if cached_sb is not None:
                log_message("Using cached Speech Bubble detections", verbose=verbose)
                yolo_results, yolo_boxes = cached_sb
            else:
                yolo_model = self.manager.load_yolo_speech_bubble(yolo_model_path)
                inference_lock = getattr(
                    self.manager,
                    "yolo_speech_bubble_inference_lock",
                    nullcontext(),
                )
                with inference_lock:
                    yolo_results = yolo_model(
                        image_cv,
                        conf=confidence,
                        device=self.device,
                        verbose=False,
                        imgsz=1600 if bubble_detector_model == "yolo_2" else 640,
                        retina_masks=True,
                    )[0]
                yolo_boxes = (
                    yolo_results.boxes.xyxy
                    if yolo_results.boxes is not None
                    else torch.tensor([])
                )
                self.cache.set_yolo_detection(sb_cache_key, (yolo_results, yolo_boxes))

            num_yolo_boxes = len(yolo_boxes) if yolo_boxes.nelement() > 0 else 0
            log_message(
                f"YOLO detected {num_yolo_boxes} speech bubbles", verbose=verbose
            )

            log_message(
                "Running Secondary YOLO to catch missed bubbles...", verbose=verbose
            )
            try:
                sec_model = self.manager.load_yolo_conjoined_bubble()
                inference_lock = getattr(
                    self.manager, "yolo_conjoined_inference_lock", nullcontext()
                )
                with inference_lock:
                    sec_results = sec_model(
                        image_cv,
                        conf=conjoined_confidence,
                        device=self.device,
                        verbose=False,
                        imgsz=1024,
                    )[0]

                sec_boxes = (
                    sec_results.boxes.xyxy
                    if sec_results.boxes is not None
                    else torch.tensor([])
                )
                sec_cls = (
                    sec_results.boxes.cls
                    if sec_results.boxes is not None
                    else torch.tensor([])
                )

                # Find text_bubble and text_free classes
                tb_id = None
                tf_id = None
                if hasattr(sec_model, "names"):
                    for cid, cname in sec_model.names.items():
                        if cname == "text_bubble":
                            tb_id = cid
                        elif cname == "text_free":
                            tf_id = cid

                if tf_id is not None and len(sec_boxes) > 0:
                    for i, cls_id in enumerate(sec_cls):
                        if int(cls_id) == tf_id:
                            text_free_boxes.append(sec_boxes[i].detach().cpu().numpy())

                if tb_id is not None and len(sec_boxes) > 0:
                    boxes_to_add = []
                    for i, cls_id in enumerate(sec_cls):
                        if int(cls_id) == tb_id:
                            boxes_to_add.append(sec_boxes[i])

                    if boxes_to_add:
                        log_message(
                            f"Secondary YOLO found {len(boxes_to_add)} potential bubbles",
                            verbose=verbose,
                        )
                        boxes_to_add_tensor = torch.stack(boxes_to_add)
                        if yolo_boxes.nelement() > 0:
                            yolo_boxes = torch.cat(
                                (yolo_boxes, boxes_to_add_tensor), dim=0
                            )
                        else:
                            yolo_boxes = boxes_to_add_tensor
            except Exception as e:
                log_message(f"Secondary YOLO failed: {e}", verbose=verbose)

        log_message("Running YOLO OSB Text...", always_print=True)

        osbtext_boxes = None
        osbtext_confs = None
        try:
            osbtext_model_path = str(self.manager.model_paths[ModelType.YOLO_OSBTEXT])
            osbtext_cache_key = self.cache.get_yolo_cache_key(
                image_pil, osbtext_model_path, confidence
            )

            cached_osbtext = self.cache.get_yolo_detection(osbtext_cache_key)

            if cached_osbtext is not None:
                log_message("Using cached OSBText detections", verbose=verbose)
                osbtext_results, osbtext_boxes, osbtext_confs = cached_osbtext
            else:
                osbtext_model = self.manager.load_yolo_osbtext(token=self.hf_token)
                inference_lock = getattr(
                    self.manager, "yolo_osbtext_inference_lock", nullcontext()
                )
                with inference_lock:
                    osbtext_results = osbtext_model(
                        image_cv,
                        conf=confidence,
                        device=self.device,
                        verbose=False,
                        imgsz=768,
                    )[0]
                osbtext_boxes = (
                    osbtext_results.boxes.xyxy
                    if osbtext_results.boxes is not None
                    else None
                )
                osbtext_confs = (
                    osbtext_results.boxes.conf
                    if osbtext_results.boxes is not None
                    else None
                )
                self.cache.set_yolo_detection(
                    osbtext_cache_key, (osbtext_results, osbtext_boxes, osbtext_confs)
                )
        except Exception as e:
            log_message(
                f"OSB text model unavailable: {e}. Using text_free fallback if available.",
                always_print=True,
            )
            if strict:
                raise RuntimeError("OSB detector failed") from e
            if text_free_boxes:
                log_message(
                    f"Using {len(text_free_boxes)} text_free boxes as OSB fallback",
                    always_print=True,
                )
                osbtext_boxes = torch.tensor(
                    text_free_boxes, device=self.device, dtype=torch.float32
                )
                osbtext_confs = torch.ones(
                    len(text_free_boxes), device=self.device, dtype=torch.float32
                )
            else:
                log_message(
                    "No text_free fallback available; skipping OSB text detections",
                    always_print=True,
                )

        base_results = []
        if osbtext_boxes is not None:
            boxes_np = osbtext_boxes.detach().cpu().numpy()
            confs_np = osbtext_confs.detach().cpu().numpy()

            for i, box in enumerate(boxes_np):
                conf = confs_np[i]
                base_results.append((box, float(conf)))

        emit_inspection("outside_candidates", results=base_results)
        final_results = list(base_results)

        log_message("Filtering out nested detections...", verbose=verbose)
        before_nested_filter = len(final_results)
        final_results = self.filter_nested_detections(final_results)
        emit_inspection("outside_nested", results=final_results)
        after_nested_filter = len(final_results)
        nested_removed = before_nested_filter - after_nested_filter
        log_message(
            f"Nested detections removed: {nested_removed}. Remaining detections: {after_nested_filter}.",
            verbose=verbose,
        )

        if yolo_boxes is not None and yolo_boxes.nelement() > 0:
            log_message(
                "Filtering OCR results to keep text outside speech bubbles...",
                verbose=verbose,
            )
            filtered_results = []
            yolo_boxes_np = yolo_boxes.detach().cpu().numpy()
            if (
                bubble_detector_model == "yolo_2"
                and not using_provided_bubbles
                and text_free_boxes
                and len(yolo_boxes_np) > 0
            ):
                text_free_norm_boxes = [
                    normalized
                    for normalized in (
                        self.normalize_box(tf_box) for tf_box in text_free_boxes
                    )
                    if normalized is not None
                ]
                if text_free_norm_boxes:
                    filtered_yolo_boxes = []
                    removed_text_free_yolo_count = 0
                    for yolo_box in yolo_boxes_np:
                        yolo_norm = self.normalize_box(yolo_box)
                        if yolo_norm is None:
                            filtered_yolo_boxes.append(yolo_box)
                            continue
                        overlaps_text_free = any(
                            self.text_box_meaningfully_matches_bubble(
                                yolo_norm, text_free_box
                            )
                            or self.text_box_meaningfully_matches_bubble(
                                text_free_box, yolo_norm
                            )
                            for text_free_box in text_free_norm_boxes
                        )
                        if overlaps_text_free:
                            removed_text_free_yolo_count += 1
                            continue
                        filtered_yolo_boxes.append(yolo_box)
                    if removed_text_free_yolo_count:
                        log_message(
                            "Ignoring "
                            f"{removed_text_free_yolo_count} speech bubble box(es) "
                            "routed to OSB as text_free",
                            verbose=verbose,
                        )
                    yolo_boxes_np = np.asarray(
                        filtered_yolo_boxes, dtype=yolo_boxes_np.dtype
                    )

            for ocr_result in final_results:
                bbox, _ = ocr_result
                bbox = self.normalize_box(bbox)
                if bbox is None:
                    continue

                best_bubble = None
                best_intersection = 0.0
                candidate_is_text_free = self.text_box_matches_any_text_free(
                    bbox, text_free_boxes
                )
                center_x = (bbox[0] + bbox[2]) / 2.0
                center_y = (bbox[1] + bbox[3]) / 2.0

                for yolo_box in yolo_boxes_np:
                    if self.boxes_overlap(bbox, yolo_box):
                        bubble_ioa = self.box_ioa(bbox, yolo_box)
                        center_inside_bubble = self.point_in_box(
                            center_x, center_y, yolo_box
                        )
                        can_bypass_as_text_free = (
                            not using_provided_bubbles
                            and candidate_is_text_free
                            and (
                                bubble_detector_model == "yolo_2"
                                or (
                                    not center_inside_bubble
                                    and bubble_ioa < OSB_TEXT_FREE_BYPASS_MAX_BUBBLE_IOA
                                )
                            )
                        )
                        if can_bypass_as_text_free:
                            continue

                        if (
                            using_provided_bubbles
                            and self.should_rescue_ambiguous_mask_outside_osb(
                                bbox, yolo_box, provided_bubble_mask
                            )
                        ):
                            log_message(
                                "Rescuing ambiguous OSB candidate outside "
                                "speech-bubble mask: "
                                f"{tuple(int(round(v)) for v in bbox)}",
                                verbose=verbose,
                            )
                            continue

                        if (
                            using_provided_bubbles
                            and bubble_detector_model == "yolo_2"
                            and self.should_rescue_mask_outside_osb(
                                bbox, yolo_box, provided_bubble_mask
                            )
                        ):
                            log_message(
                                "Rescuing OSB candidate outside YOLO_2 bubble mask: "
                                f"{tuple(int(round(v)) for v in bbox)}",
                                verbose=verbose,
                            )
                            continue

                        if (
                            using_provided_bubbles
                            and self.should_rescue_partial_sfx_outside_bubble(
                                bbox, yolo_box, provided_bubble_mask
                            )
                        ):
                            log_message(
                                "Rescuing partial SFX OSB candidate crossing "
                                "speech-bubble edge: "
                                f"{tuple(int(round(v)) for v in bbox)}",
                                verbose=verbose,
                            )
                            continue

                        if (
                            using_provided_bubbles
                            and self.should_rescue_edge_sfx_inside_bubble(
                                bbox, yolo_box, provided_bubble_mask
                            )
                        ):
                            log_message(
                                "Rescuing edge SFX OSB candidate inside "
                                "speech-bubble bbox: "
                                f"{tuple(int(round(v)) for v in bbox)}",
                                verbose=verbose,
                            )
                            continue

                        intersection = self.box_intersection_area(bbox, yolo_box)
                        if intersection > best_intersection:
                            best_intersection = intersection
                            best_bubble = yolo_box

                if (
                    best_bubble is None
                    or not self.text_box_meaningfully_matches_bubble(bbox, best_bubble)
                ):
                    filtered_results.append(ocr_result)

            filtered_out = len(final_results) - len(filtered_results)
            log_message(
                f"Filtered out {filtered_out} OCR results that meaningfully overlapped speech bubbles",
                verbose=verbose,
            )
            final_results = filtered_results

        emit_inspection("outside_filtered", results=final_results)
        final_results = self.split_mixed_text_free_osb_results(
            final_results,
            text_free_boxes,
            image_cv,
            verbose=verbose,
        )

        emit_inspection("outside_split", results=final_results)
        log_message(
            f"Found {len(final_results)} outside text regions", always_print=True
        )

        return final_results

    def get_text_masks(
        self,
        image_path: str,
        bbox_expansion_percent: float = 0.0,
        text_box_proximity_ratio: float = 0.02,
        verbose: bool = False,
        image_override: Optional[Image.Image] = None,
        existing_results: Optional[List] = None,
    ) -> Tuple[Optional[List], Optional[Image.Image]]:
        """Create rectangular masks from OCR bounding boxes for inpainting.

        Args:
            image_path: Path to the input image.
            bbox_expansion_percent: Percentage to expand bounding boxes.
            text_box_proximity_ratio: Ratio for grouping nearby text boxes (as fraction of image dimension).
            verbose: Whether to print verbose output.

        Returns:
            tuple: (groups, image_pil) where groups is a list of dicts with:
                {
                    'combined_mask': np.array[H,W,bool],
                    'bbox': dict,
                    'individual_masks': [np.array],
                    'mask_indices': [int],
                    'confidence': float,
                }.
        """
        results = (
            existing_results
            if existing_results is not None
            else self.detect_outside_text(
                image_path,
                verbose=verbose,
                image_override=image_override,
            )
        )

        if not results:
            return None, None

        if image_override is not None:
            image_pil = (
                image_override.convert("RGB")
                if image_override.mode != "RGB"
                else image_override
            )
        else:
            image_pil = Image.open(image_path).convert("RGB")
        img_w, img_h = image_pil.size

        log_message("Converting OCR results to axis-aligned boxes...", verbose=verbose)
        boxes = [[int(c) for c in result[0]] for result in results]

        expanded_boxes = []
        for box in boxes:
            x0, y0, x1, y1 = box
            width = x1 - x0
            height = y1 - y0
            expand_x = width * bbox_expansion_percent
            expand_y = height * bbox_expansion_percent
            x0e = int(np.floor(max(0, x0 - expand_x)))
            y0e = int(np.floor(max(0, y0 - expand_y)))
            x1e = int(np.ceil(min(img_w, x1 + expand_x)))
            y1e = int(np.ceil(min(img_h, y1 + expand_y)))
            if x1e > x0e and y1e > y0e:
                expanded_boxes.append([x0e, y0e, x1e, y1e])

        log_message(
            f"Grouping {len(expanded_boxes)} text boxes spatially...",
            verbose=verbose,
        )

        grouped_boxes = self._group_text_boxes_spatially(
            expanded_boxes, results, img_w, img_h, text_box_proximity_ratio, verbose
        )

        groups = []
        for group_boxes, group_results, global_indices in grouped_boxes:
            combined_mask = np.zeros((img_h, img_w), dtype=bool)
            individual_masks = []
            mask_indices = []
            avg_confidence = 0.0

            min_x = min(box[0] for box in group_boxes)
            min_y = min(box[1] for box in group_boxes)
            max_x = max(box[2] for box in group_boxes)
            max_y = max(box[3] for box in group_boxes)

            # Ensure combined region doesn't exceed Flux Kontext preferred resolutions
            max_dimension = 1568
            if max_x - min_x > max_dimension or max_y - min_y > max_dimension:
                log_message(
                    f"  - Group too large ({max_x - min_x}x{max_y - min_y}), splitting...",
                    verbose=verbose,
                )
                for i, (box, result, g_idx) in enumerate(
                    zip(group_boxes, group_results, global_indices)
                ):
                    x0, y0, x1, y1 = box
                    mask = np.zeros((img_h, img_w), dtype=bool)
                    mask[y0:y1, x0:x1] = True

                    bbox = {
                        "x": int(x0),
                        "y": int(y0),
                        "width": int(x1 - x0),
                        "height": int(y1 - y0),
                    }

                    raw_box = [int(c) for c in result[0]]
                    raw_x0, raw_y0, raw_x1, raw_y1 = raw_box
                    original_bbox = {
                        "x": raw_x0,
                        "y": raw_y0,
                        "width": raw_x1 - raw_x0,
                        "height": raw_y1 - raw_y0,
                    }

                    _, conf = result

                    groups.append(
                        {
                            "combined_mask": mask,
                            "bbox": bbox,
                            "original_bbox": original_bbox,
                            "individual_masks": [mask],
                            "mask_indices": [g_idx],
                            "confidence": conf,
                        }
                    )
                continue

            raw_boxes = [[int(c) for c in res[0]] for res in group_results]

            for i, (box, result, raw_box, g_idx) in enumerate(
                zip(group_boxes, group_results, raw_boxes, global_indices)
            ):
                x0, y0, x1, y1 = box
                mask = np.zeros((img_h, img_w), dtype=bool)
                mask[y0:y1, x0:x1] = True

                combined_mask |= mask
                individual_masks.append(mask)
                mask_indices.append(g_idx)

                _, conf = result
                avg_confidence += conf

            raw_min_x = min(box[0] for box in raw_boxes)
            raw_min_y = min(box[1] for box in raw_boxes)
            raw_max_x = max(box[2] for box in raw_boxes)
            raw_max_y = max(box[3] for box in raw_boxes)

            bbox = {
                "x": int(min_x),
                "y": int(min_y),
                "width": int(max_x - min_x),
                "height": int(max_y - min_y),
            }

            original_bbox = {
                "x": int(raw_min_x),
                "y": int(raw_min_y),
                "width": int(raw_max_x - raw_min_x),
                "height": int(raw_max_y - raw_min_y),
            }

            groups.append(
                {
                    "combined_mask": combined_mask,
                    "bbox": bbox,
                    "original_bbox": original_bbox,
                    "individual_masks": individual_masks,
                    "mask_indices": mask_indices,
                    "confidence": avg_confidence / len(group_results),
                }
            )

        log_message(
            f"Created {len(groups)} grouped text regions for inpainting",
            verbose=verbose,
        )

        return groups, image_pil

    def _group_text_boxes_spatially(
        self, boxes, results, img_w, img_h, text_box_proximity_ratio=0.02, verbose=False
    ):
        """
        Group nearby text boxes based on spatial proximity.

        Args:
            boxes: List of bounding boxes [x0, y0, x1, y1]
            results: List of OCR results corresponding to boxes
            img_w: Image width
            img_h: Image height
            text_box_proximity_ratio: Ratio for grouping nearby text boxes (as fraction of image dimension).
            verbose: Whether to print detailed logs

        Returns:
            List of tuples (group_boxes, group_results) where each group contains
            spatially related text boxes
        """
        if not boxes:
            return []

        proximity_threshold = min(img_w, img_h) * text_box_proximity_ratio

        parent = list(range(len(boxes)))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if self._boxes_are_nearby(boxes[i], boxes[j], proximity_threshold):
                    union(i, j)

        groups = {}
        for i in range(len(boxes)):
            root = find(i)
            if root not in groups:
                groups[root] = ([], [], [])
            groups[root][0].append(boxes[i])
            groups[root][1].append(results[i])
            groups[root][2].append(i)

        grouped_boxes = list(groups.values())

        log_message(
            f"  - Grouped {len(boxes)} boxes into {len(grouped_boxes)} spatial groups",
            verbose=verbose,
        )

        return grouped_boxes

    def _boxes_are_nearby(self, box1, box2, threshold):
        """
        Check if two bounding boxes are spatially close enough to be grouped.

        Args:
            box1: First bounding box [x0, y0, x1, y1]
            box2: Second bounding box [x0, y0, x1, y1]
            threshold: Maximum distance for boxes to be considered nearby

        Returns:
            True if boxes are nearby, False otherwise
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        cx1 = (x1_min + x1_max) / 2
        cy1 = (y1_min + y1_max) / 2
        cx2 = (x2_min + x2_max) / 2
        cy2 = (y2_min + y2_max) / 2

        distance = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

        return distance <= threshold


def extract_text_with_manga_ocr(
    images: List[Image.Image], verbose: bool = False
) -> List[str]:
    """Extract text from images using manga-ocr library.

    Args:
        images: List of PIL Images to process
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    try:
        model_manager = get_model_manager()
        manga_ocr_instance = model_manager.get_manga_ocr(verbose=verbose)

        extracted_texts = []
        for i, img in enumerate(images):
            try:
                if img is None:
                    log_message(
                        f"Image {i + 1} is None (decode failure), skipping",
                        always_print=True,
                    )
                    extracted_texts.append("[OCR FAILED]")
                    continue

                log_message(
                    f"Processing image {i + 1}/{len(images)} with manga-ocr",
                    verbose=verbose,
                )
                text = manga_ocr_instance(img)

                extracted_texts.append(text.strip() if text else "")

            except Exception as e:
                log_message(
                    f"manga-ocr failed for image {i + 1}: {e}", always_print=True
                )
                extracted_texts.append("[OCR FAILED]")

        return extracted_texts

    except Exception as e:
        log_message(f"Error with manga-ocr: {e}", always_print=True)
        return ["[OCR FAILED]"] * len(images)


def _get_image_size_value(size_config, key: str):
    if isinstance(size_config, dict):
        return size_config.get(key)
    return getattr(size_config, key, None)


def _get_paddle_ocr_vl_size(processor, max_pixels: int) -> dict:
    image_processor = processor.image_processor
    size_config = getattr(image_processor, "size", {}) or {}

    shortest_edge = getattr(image_processor, "min_pixels", None)
    if shortest_edge is None:
        shortest_edge = _get_image_size_value(size_config, "shortest_edge")
    if shortest_edge is None:
        shortest_edge = _get_image_size_value(size_config, "min_pixels")
    if shortest_edge is None:
        shortest_edge = 28 * 28 * 130

    return {
        "shortest_edge": shortest_edge,
        "longest_edge": max_pixels,
    }


def extract_text_with_paddle_ocr_vl(
    images: List[Image.Image], verbose: bool = False
) -> List[str]:
    """Extract text from images using PaddleOCR-VL-1.5.

    Args:
        images: List of PIL Images to process (RGB)
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    try:
        model_manager = get_model_manager()
        processor, model = model_manager.get_paddle_ocr_vl(verbose=verbose)

        max_pixels = 1280 * 28 * 28
        image_size = _get_paddle_ocr_vl_size(processor, max_pixels)

        extracted_texts = []
        for i, img in enumerate(images):
            try:
                if img is None:
                    log_message(
                        f"Image {i + 1} is None (decode failure), skipping",
                        always_print=True,
                    )
                    extracted_texts.append("[OCR FAILED]")
                    continue

                log_message(
                    f"Processing image {i + 1}/{len(images)} with PaddleOCR-VL-1.5",
                    verbose=verbose,
                )

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": "OCR:"},
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    images_kwargs={
                        "size": image_size,
                    },
                ).to(model.device)

                outputs = model.generate(**inputs, max_new_tokens=1024)

                text = processor.decode(outputs[0][inputs["input_ids"].shape[-1] : -1])
                extracted_texts.append(text.strip() if text else "")

            except Exception as e:
                log_message(
                    f"PaddleOCR-VL-1.5 failed for image {i + 1}: {e}",
                    always_print=True,
                )
                extracted_texts.append("[OCR FAILED]")

        return extracted_texts

    except Exception as e:
        log_message(f"Error with PaddleOCR-VL-1.5: {e}", always_print=True)
        return ["[OCR FAILED]"] * len(images)
