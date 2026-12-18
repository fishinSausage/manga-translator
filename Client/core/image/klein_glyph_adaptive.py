"""Adaptive glyph cleanup with legacy or panel-aware context planning."""
import math
import time

import cv2
import numpy as np
from PIL import Image
import torch

from core.image.inpainting import CONTEXT_PADDING_RATIO, MAX_CONTEXT_PADDING
from core.image.klein_glyph import GlyphKleinInpainter, dilate_glyph_strokes
from core.image.luminance import local_boundary_color_field
from core.inspection import emit_inspection


POLICY = "adaptive_background_v1"
COLOR_PROMPT = ("Remove all text and reconstruct the background beneath it. Preserve the original colors, "
                "saturation, contrast, shading, character line art, screentones, panel borders, and background "
                "textures. Keep non-text areas unchanged. Do not convert colored artwork to grayscale.")


def crop_protection_mask(protected_mask, bbox, shape):
    """Map hard page-space exclusions to native crop coordinates."""
    if protected_mask is None:
        return np.zeros(shape[:2], bool)
    protected = np.asarray(protected_mask, bool)
    x0, y0, x1, y1 = bbox
    if protected.ndim != 2 or protected[y0:y1, x0:x1].shape != tuple(shape[:2]):
        raise ValueError("Protected mask must match native page coordinates")
    return protected[y0:y1, x0:x1]


def detection_mask(shape, crop_bbox, original_bbox):
    """Map the unexpanded page-space OSB rectangle into the context crop."""
    if not original_bbox:
        return None
    x = math.floor(original_bbox["x"] - crop_bbox[0])
    y = math.floor(original_bbox["y"] - crop_bbox[1])
    right = math.ceil(original_bbox["x"] + original_bbox["width"] - crop_bbox[0])
    bottom = math.ceil(original_bbox["y"] + original_bbox["height"] - crop_bbox[1])
    result = np.zeros(shape[:2], bool)
    result[max(0, y):max(0, min(shape[0], bottom)), max(0, x):max(0, min(shape[1], right))] = True
    return result


def background_class(reference, seed, plan, detection=None):
    """Classify sampled pixels with the batch experiment's fixed thresholds."""
    support, _ = dilate_glyph_strokes(seed, 5.)
    sample = plan & ~support
    if detection is not None:
        tight_sample = detection & ~support
        if tight_sample.sum() >= 24:
            sample = tight_sample
    if sample.sum() < 24:
        return "artwork", None, sample, {}
    colors = reference[sample]
    values, counts = np.unique(colors, axis=0, return_counts=True)
    dominant = values[np.argmax(counts)]
    near = np.max(np.abs(colors.astype(int) - dominant.astype(int)), axis=1) <= 2
    fraction = float(near.mean())
    detail = dict(dominant_rgb=dominant.tolist(), near_fraction=fraction)
    category = ("white" if dominant.min() >= 250 and fraction >= .85 else
                "dark" if dominant.max() <= 40 and fraction >= .25 else "artwork")
    if category == "artwork" and detection is not None:
        narrow_support, _ = dilate_glyph_strokes(seed, .7)
        tight = detection & ~narrow_support
        if tight.sum() >= 24:
            tight_colors = reference[tight]
            tight_values, tight_counts = np.unique(tight_colors, axis=0, return_counts=True)
            tight_dominant = tight_values[np.argmax(tight_counts)]
            tight_near = np.max(np.abs(tight_colors.astype(int)-tight_dominant.astype(int)), axis=1) <= 2
            if tight_dominant.max() <= 40 and tight_near.mean() >= .60:
                category, dominant, sample, near = "dark", tight_dominant, tight, tight_near
                detail.update(dominant_rgb=dominant.tolist(), near_fraction=float(near.mean()),
                              sampling="tight dark fallback")
    clean = np.zeros_like(sample)
    sy, sx = np.where(sample)
    clean[sy[near], sx[near]] = True
    return category, dominant if category != "artwork" else None, clean, detail


def adaptive_glyph_mask(reference, seed, plan, detection=None, white_ratio=4., artwork_ratio=.7, dark_radius=4):
    category, dominant, clean, detail = background_class(reference, seed, plan, detection)
    ratio = white_ratio if category == "white" else artwork_ratio
    glyph, strokes = dilate_glyph_strokes(seed, ratio)
    if category == "dark" and dark_radius:
        size = 2*dark_radius + 1
        glyph |= cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    glyph &= plan
    detail.update(category=category, ratio=ratio, dark_minimum_radius_px=dark_radius if category == "dark" else 0,
                  mask_pixels=int(glyph.sum()), dilation_radii=[s["dilation_radius"] for s in strokes])
    return glyph, strokes, dominant, clean, detail


def match_background(reference, generated, glyph, dominant, clean):
    if dominant is None:
        return local_boundary_color_field(generated, reference, glyph), None
    baseline = np.median(generated[clean], axis=0).round().astype(int)
    corrected = generated.copy()
    corrected[glyph] = np.clip(generated[glyph].astype(int) + dominant.astype(int) - baseline, 0, 255)
    return corrected, baseline.tolist()


class AdaptiveGlyphKleinInpainter(GlyphKleinInpainter):
    uses_adaptive_glyph_mask = True
    uses_panel_context = True
    mask_event = "klein_glyph"

    def _postprocess_crop(self, result, glyph, bbox, inference_size, context, verbose=False):
        return result, glyph

    def _refine_glyph_mask(self, reference, generated, glyph, replacement, protection,
                           bbox, context, images, report):
        return glyph

    def __init__(self, *args, glyph_threshold=.1, glyph_dilation_ratio=.7,
                 white_dilation_ratio=4., dark_minimum_radius=4, **kwargs):
        if not math.isfinite(white_dilation_ratio) or white_dilation_ratio < 0:
            raise ValueError("White-background dilation must be finite and non-negative")
        if not math.isfinite(glyph_dilation_ratio) or glyph_dilation_ratio < 0:
            raise ValueError("Artwork dilation must be finite and non-negative")
        if dark_minimum_radius < 0 or int(dark_minimum_radius) != dark_minimum_radius:
            raise ValueError("Dark-background minimum radius must be a non-negative integer")
        super().__init__(*args, glyph_threshold=glyph_threshold,
                         glyph_dilation_ratio=glyph_dilation_ratio, **kwargs)
        self.white_dilation_ratio = white_dilation_ratio
        self.dark_minimum_radius = int(dark_minimum_radius)

    def _replacement_data(self, crop, inference, replacement, detection):
        from core.image.sam_inpaint_mask import segment_glyph_crop
        reference = np.asarray(crop)
        started = time.perf_counter()
        with self.manager.flux_inference_lock:
            logits = segment_glyph_crop(inference, str(self.DEVICE))
        logits = cv2.resize(logits, crop.size, interpolation=cv2.INTER_LINEAR)
        cut = math.log(self.glyph_threshold/(1-self.glyph_threshold))
        input_mask = (logits >= cut) & replacement
        retry = None
        retry_images = {}
        if not input_mask.any() and replacement.any():
            # A large panel can make stylized sound effects disappear from SAM.
            # Retry segmentation on the native text extent; keep the original
            # Klein context, probability threshold and replacement bounds.
            if self.retry_cancel_check:
                self.retry_cancel_check()
            support = replacement & detection if detection is not None else replacement
            if not support.any():
                support = replacement
            ys, xs = np.where(support)
            focus = (int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1)
            focused = crop.crop(focus)
            with self.manager.flux_inference_lock:
                focused_logits = segment_glyph_crop(focused, str(self.DEVICE))
            restored = np.full(replacement.shape, -80., np.float32)
            x0, y0, x1, y1 = focus
            restored[y0:y1, x0:x1] = cv2.resize(focused_logits, focused.size, interpolation=cv2.INTER_LINEAR)
            input_mask = (restored >= cut) & replacement
            retry = dict(policy="tight_text_region_v1", crop_bbox=list(focus),
                         context_mask_pixels=0, recovered_pixels=int(input_mask.sum()))
            retry_images = dict(sam_retry_input=focused,
                context_probability=Image.fromarray(np.rint(
                    255/(1+np.exp(-np.clip(logits, -80, 80)))).astype(np.uint8)))
            logits = restored
        sam_seconds = time.perf_counter()-started
        if self.retry_cancel_check:
            self.retry_cancel_check()
        started = time.perf_counter()
        glyph, strokes, dominant, clean, detail = adaptive_glyph_mask(reference, input_mask, replacement, detection,
            self.white_dilation_ratio, self.glyph_dilation_ratio, self.dark_minimum_radius)
        report = dict(status="applied", policy=POLICY, threshold=self.glyph_threshold,
            dilation_ratio=detail["ratio"], dilation_basis="median full stroke width", strokes=strokes,
            glyph_pixels=int(glyph.sum()), sam_seconds=sam_seconds, correction_seconds=time.perf_counter()-started,
            adaptive=detail, background_sampling_ratio=5., background_matching_enabled=self.luminance_correction)
        if retry is not None:
            report["sam_retry"] = retry
        probability = 1/(1+np.exp(-np.clip(logits, -80, 80)))
        probability[~replacement] = 0
        images = dict(reference=crop,
            input_probability=Image.fromarray(np.rint(probability*255).astype(np.uint8)),
            input_glyph=Image.fromarray(input_mask.astype(np.uint8)*255),
            glyph_mask=Image.fromarray(glyph.astype(np.uint8)*255))
        images.update(retry_images)
        return glyph, dominant, clean, detail, report, images

    def inpaint_mask(self, image_pil, mask_np, seed=1, verbose=False, **kwargs):
        self.last_mask_outcome = None
        planned = np.asarray(mask_np, bool)
        ys, xs = np.where(planned)
        if not len(xs):
            return image_pil
        cancel = self.retry_cancel_check
        if cancel:
            cancel()
        # Mode 9 uses panel context; mode 8 keeps legacy sizing.
        span = max(int(xs.max()-xs.min()), int(ys.max()-ys.min()))
        padding = int(min(int(span*CONTEXT_PADDING_RATIO), MAX_CONTEXT_PADDING)*self.KLEIN_PADDING_MULTIPLIER)
        context_panels = kwargs.get("context_panels")
        crop_metadata = {}
        if context_panels is not None:
            from core.osb_cleanup import SMALL_OVERRUN_PANEL_POLICY, panel_context_crop
            clip_small_overruns = kwargs.get("clip_small_panel_overruns", False)
            planning_bbox = (int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1)
            bbox = panel_context_crop(planning_bbox, image_pil.width, image_pil.height, padding,
                                      context_panels, kwargs.get("context_panel_bbox"),
                                      clip_small_overruns=clip_small_overruns,
                                      text_boxes=kwargs.get("context_text_boxes"))
            x0, y0, x1, y1 = bbox
            width, height = x1-x0, y1-y0
            crop_metadata = dict(context_policy=SMALL_OVERRUN_PANEL_POLICY if clip_small_overruns else "panel_batch_v3", planning_bbox=planning_bbox,
                                 panel_bbox=kwargs.get("context_panel_bbox"), requested_padding=padding,
                                 context_panels=context_panels, narrow_crop_upscale="aspect_fit_v1")
        else:
            x0, y0 = max(0, int(xs.min())-padding), max(0, int(ys.min())-padding)
            x1, y1 = min(image_pil.width, int(xs.max())+1+padding), min(image_pil.height, int(ys.max())+1+padding)
            x0, y0, x1, y1 = self._expand_bounds_to_min_size(x0, y0, x1, y1, image_pil.width, image_pil.height)
            width = min(self._quantize_dimension(x1-x0), image_pil.width)
            height = min(self._quantize_dimension(y1-y0), image_pil.height)
            x0, y0 = min(x0, image_pil.width-width), min(y0, image_pil.height-height)
            bbox = (x0, y0, x0+width, y0+height)
        crop = image_pil.crop(bbox).convert("RGB")
        reference = np.asarray(crop)
        replacement = planned[y0:y0+height, x0:x0+width].copy()
        protection = crop_protection_mask(kwargs.get("protected_mask"), bbox, reference.shape)
        blocked_plan_pixels = int((replacement & protection).sum())
        replacement &= ~protection
        detection = detection_mask(reference.shape, bbox, kwargs.get("osb_original_bbox"))
        if detection is not None:
            detection &= ~protection
        inference, _, _ = self._prepare_image_for_inference(crop, verbose=verbose,
                                                          fit_narrow_crops=context_panels is not None)
        glyph, dominant, clean, detail, report, images = self._replacement_data(crop, inference, replacement, detection)
        glyph &= ~protection
        if kwargs.get("protected_mask") is not None:
            report["balloon_protection"] = dict(policy="segmentation_guard_v1",
                protected_pixels=int(protection.sum()), blocked_plan_pixels=blocked_plan_pixels)
            images["protected_mask"] = Image.fromarray(protection.astype(np.uint8)*255)
        if not glyph.any():
            self.last_mask_outcome = "empty_glyph"
            emit_inspection(self.mask_event + "_skipped", bbox=bbox,
                report={**report, "status": "skipped", "reason": "Empty SAM glyph mask"}, images=images)
            return image_pil
        if cancel:
            cancel()
        patch, request_id, _ = self._generate_klein_patch(inference, torch.from_numpy(glyph.astype(np.float32)),
            bbox, seed, crop.size, verbose, source_crop=crop, crop_metadata=crop_metadata)
        generated = np.asarray(patch)
        glyph = self._refine_glyph_mask(reference, generated, glyph, replacement, protection,
                                        bbox, kwargs, images, report)
        masked = reference.copy()
        masked[glyph] = generated[glyph]
        images["masked_klein"] = Image.fromarray(masked)
        if cancel:
            cancel()
        corrected = generated
        if self.luminance_correction:
            started = time.perf_counter()
            corrected, baseline = match_background(reference, generated, glyph, dominant, clean)
            if baseline is not None:
                detail["generated_baseline_rgb"] = baseline
            report["correction_seconds"] += time.perf_counter()-started
            images["luminance_matched"] = Image.fromarray(corrected)
        if cancel:
            cancel()
        result = reference.copy()
        result[glyph] = corrected[glyph]
        images["reconstructed"] = Image.fromarray(result)
        emit_inspection(self.mask_event, request_id=request_id, bbox=bbox, report=report, images=images)
        emit_inspection("klein_corrected", request_id=request_id, image=Image.fromarray(result))
        result, paste_mask = self._postprocess_crop(result, glyph, bbox, inference.size, kwargs, verbose)
        paste_mask = np.asarray(paste_mask, bool) & ~protection
        page = np.asarray(image_pil.convert("RGB")).copy()
        page[y0:y0+height, x0:x0+width][paste_mask] = result[paste_mask]
        return Image.fromarray(page)
