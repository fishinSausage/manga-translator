"""Glyph-only merged Klein cleanup with aggressive background reconstruction."""
import math
import time

import cv2
import numpy as np
from PIL import Image
import torch

from core.inspection import emit_inspection
from core.image.inpainting import (FluxKleinInpainter, CONTEXT_PADDING_RATIO, MAX_CONTEXT_PADDING)
from core.image.klein_repair import harmonic_background, lab_pixels


def dilate_glyph_strokes(mask, ratio=.70):
    """Expand each glyph by ratio times its median estimated full stroke width."""
    from scipy.ndimage import distance_transform_edt, maximum_filter
    mask = np.asarray(mask, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    expanded = mask.copy()
    radii = []
    for component in range(1, count):
        x, y, w, h, _ = stats[component]
        local = labels[y:y+h, x:x+w] == component
        padded = np.pad(local, 1)
        distance = distance_transform_edt(padded)[1:-1,1:-1]
        ridges = local & (distance >= maximum_filter(distance, size=3))
        stroke_width = max(1., float(np.median(distance[ridges])*2-1))
        radius = max(1, math.ceil(ratio*stroke_width)) if ratio > 0 else 0
        radii.append(dict(stroke_width=stroke_width, dilation_radius=radius))
        if radius:
            left, top = max(0,x-radius), max(0,y-radius)
            right, bottom = min(mask.shape[1],x+w+radius), min(mask.shape[0],y+h+radius)
            region = (labels[top:bottom,left:right] == component).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
            expanded[top:bottom,left:right] |= cv2.dilate(region, kernel) > 0
    return expanded, radii


class GlyphKleinInpainter(FluxKleinInpainter):
    def __init__(self, *args, glyph_threshold=.20, glyph_dilation_ratio=.70, **kwargs):
        # Glyph cleanup generates once; output SAM is inspection, not a retry.
        kwargs["quality_retry"] = None
        kwargs["quality_repair"] = None
        super().__init__(*args, **kwargs)
        if not 0 < glyph_threshold < 1 or not glyph_dilation_ratio >= 0:
            raise ValueError("Invalid glyph probability threshold or stroke dilation ratio")
        self.glyph_threshold, self.glyph_dilation_ratio = glyph_threshold, glyph_dilation_ratio

    def inpaint_mask(self, image_pil, mask_np, seed=1, verbose=False, **kwargs):
        from core.image.sam_inpaint_mask import segment_glyph_crop
        planned = np.asarray(mask_np, bool)
        ys, xs = np.where(planned)
        if not len(xs):
            return image_pil
        cancel = self.retry_cancel_check
        if cancel: cancel()
        # Use mode 3's context crop, but restrict glyph replacement to its OSB plan.
        span = max(int(xs.max()-xs.min()), int(ys.max()-ys.min()))
        padding = int(min(int(span*CONTEXT_PADDING_RATIO), MAX_CONTEXT_PADDING)*self.KLEIN_PADDING_MULTIPLIER)
        x1, y1 = max(0,int(xs.min())-padding), max(0,int(ys.min())-padding)
        x2, y2 = min(image_pil.width,int(xs.max())+1+padding), min(image_pil.height,int(ys.max())+1+padding)
        x1,y1,x2,y2 = self._expand_bounds_to_min_size(x1,y1,x2,y2,image_pil.width,image_pil.height)
        width, height = min(self._quantize_dimension(x2-x1), image_pil.width), min(self._quantize_dimension(y2-y1), image_pil.height)
        x1, y1 = min(x1,image_pil.width-width), min(y1,image_pil.height-height)
        bbox = (x1,y1,x1+width,y1+height)
        crop = image_pil.crop(bbox).convert("RGB")
        replacement = planned[y1:y1+height, x1:x1+width]
        inference, _, _ = self._prepare_image_for_inference(crop, verbose=verbose)
        started = time.perf_counter()
        with self.manager.flux_inference_lock:
            logits = segment_glyph_crop(inference, str(self.DEVICE))
        logits = cv2.resize(logits, crop.size, interpolation=cv2.INTER_LINEAR)
        input_mask = (logits >= math.log(self.glyph_threshold/(1-self.glyph_threshold))) & replacement
        glyph, radii = dilate_glyph_strokes(input_mask, self.glyph_dilation_ratio)
        glyph &= replacement
        report = dict(status="applied", threshold=self.glyph_threshold, dilation_ratio=self.glyph_dilation_ratio,
                      dilation_basis="median full stroke width", strokes=radii, glyph_pixels=int(glyph.sum()),
                      sam_seconds=time.perf_counter()-started, correction_seconds=0.)
        probabilities = 1/(1+np.exp(-np.clip(logits,-80,80)))
        probabilities[~replacement] = 0
        images = dict(input_probability=Image.fromarray(np.rint(probabilities*255).astype(np.uint8)),
                      input_glyph=Image.fromarray(input_mask.astype(np.uint8)*255),
                      glyph_mask=Image.fromarray(glyph.astype(np.uint8)*255), reference=crop)
        if not glyph.any():
            emit_inspection("klein_glyph_skipped", bbox=bbox, report={**report,"status":"skipped","reason":"Empty SAM glyph mask"}, images=images)
            return image_pil
        if cancel: cancel()
        patch, request_id, _ = self._generate_klein_patch(inference, torch.from_numpy(glyph.astype(np.float32)),
                                                        bbox, seed, crop.size, verbose, source_crop=crop)
        result = np.asarray(crop).copy()
        result[glyph] = np.asarray(patch)[glyph]
        images["masked_klein"] = Image.fromarray(result)
        if self.luminance_correction:
            started = time.perf_counter()
            try:
                # Sample a full stroke farther from the replacement boundary:
                # faint letter shadows immediately outside SAM would otherwise
                # become fixed targets and recreate letter-shaped gradients.
                # The larger support field is used only to estimate background;
                # the actual replacement remains the configured glyph mask.
                sampling_ratio = self.glyph_dilation_ratio + 1.
                support, _ = dilate_glyph_strokes(input_mask, sampling_ratio)
                images["background_support"] = Image.fromarray(support.astype(np.uint8)*255)
                reference_field, iterations = harmonic_background(np.asarray(crop), support, ~support, cancel)
                generated_field, generated_iterations = harmonic_background(np.asarray(patch), support, ~support, cancel)
                # Match the smooth background bias, retaining generated detail
                # such as screentones and brick lines beneath the input letters.
                adjusted = lab_pixels(patch) + lab_pixels(reference_field) - lab_pixels(generated_field)
                adjusted_rgb = np.clip(np.rint(cv2.cvtColor(adjusted, cv2.COLOR_LAB2RGB)*255),0,255).astype(np.uint8)
                result[glyph] = adjusted_rgb[glyph]
                images["luminance_matched"] = Image.fromarray(result.copy())
                report["correction_seconds"] += time.perf_counter()-started
                started = None
                if cancel: cancel()
                sam_started = time.perf_counter()
                try:
                    with self.manager.flux_inference_lock:
                        output_logits = segment_glyph_crop(patch, str(self.DEVICE))
                    output_logits = cv2.resize(output_logits, crop.size, interpolation=cv2.INTER_LINEAR)
                finally:
                    output_sam_seconds = time.perf_counter()-sam_started
                    report["output_sam_seconds"] = output_sam_seconds
                    report["sam_seconds"] += output_sam_seconds
                started = time.perf_counter()
                output_mask = (output_logits >= math.log(self.glyph_threshold/(1-self.glyph_threshold))) & replacement
                leftover, _ = dilate_glyph_strokes(output_mask, self.glyph_dilation_ratio)
                leftover &= glyph
                # Only SAM-confirmed remnants lose their generated gradients;
                # clean generated background keeps its texture and structure.
                result[leftover] = reference_field[leftover]
                output_probability = 1/(1+np.exp(-np.clip(output_logits,-80,80)))
                output_probability[~replacement] = 0
                images["output_probability"] = Image.fromarray(np.rint(255*output_probability).astype(np.uint8))
                images["output_glyph"] = Image.fromarray(output_mask.astype(np.uint8)*255)
                images["leftover_reconstruction_mask"] = Image.fromarray(leftover.astype(np.uint8)*255)
                report.update(leftover_glyph_pixels=int(leftover.sum()), generated_harmonic_iterations=generated_iterations)
                report.update(background_sampling_ratio=sampling_ratio, background_support_pixels=int(support.sum()))
                report["harmonic_iterations"] = iterations
            except Exception as exc:
                report.update(status="smoothing incomplete", reason=f"{type(exc).__name__}: {exc}")
            finally:
                if started is not None:
                    report["correction_seconds"] += time.perf_counter()-started
        images["reconstructed"] = Image.fromarray(result)
        emit_inspection("klein_glyph", request_id=request_id, bbox=bbox, report=report, images=images)
        emit_inspection("klein_corrected", request_id=request_id, image=Image.fromarray(result))
        page = np.asarray(image_pil.convert("RGB")).copy()
        target = page[y1:y1+height,x1:x1+width]
        target[glyph] = result[glyph]
        return Image.fromarray(page)
