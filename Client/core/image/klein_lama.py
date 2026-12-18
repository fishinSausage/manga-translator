"""Benchmark-only LaMa Large repair after adaptive Klein compositing."""
import math
import time
import uuid

import cv2
import numpy as np
from PIL import Image

from core.image.klein_glyph_adaptive import AdaptiveGlyphKleinInpainter, crop_protection_mask
from core.image.klein_rectangle import RectangleKleinInpainter
from core.image.lama_inpainting import run_lama_large
from core.inspection import emit_inspection


POLICY = "klein_then_lama_large_v1"


def repair_mask(glyph, bbox, halo, panel_bbox=None, protected_mask=None):
    """Grow glyph shapes, allowing halos beyond text boxes but inside the panel."""
    glyph = np.asarray(glyph, bool)
    mask = glyph.copy()
    if halo:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo + 1,) * 2)
        mask = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    if panel_bbox is not None:
        # Panel detection bounds can include their ink border. Leave its edge intact.
        left, top, right, bottom = panel_bbox
        x0, y0, _, _ = bbox
        domain = np.zeros_like(mask)
        x1, y1 = max(0, math.ceil(left + 1 - x0)), max(0, math.ceil(top + 1 - y0))
        x2 = min(mask.shape[1], math.floor(right - 1 - x0))
        y2 = min(mask.shape[0], math.floor(bottom - 1 - y0))
        if x2 > x1 and y2 > y1:
            domain[y1:y2, x1:x2] = True
        mask &= domain
    if protected_mask is not None:
        mask &= ~np.asarray(protected_mask, bool)
    return mask


class KleinLamaInpainter(AdaptiveGlyphKleinInpainter):
    """Keep Klein's crop and masks, then repair its composited result with LaMa."""

    def __init__(self, *args, lama_repair_halo=3, lama_input_resolution="klein_input", **kwargs):
        if int(lama_repair_halo) != lama_repair_halo or not 0 <= lama_repair_halo <= 32:
            raise ValueError("LaMa repair margin must be an integer from 0 to 32")
        if lama_input_resolution not in ("klein_input", "native_crop"):
            raise ValueError("Unknown LaMa input resolution")
        super().__init__(*args, **kwargs)
        self.lama_repair_halo = int(lama_repair_halo)
        self.lama_input_resolution = lama_input_resolution

    def _postprocess_crop(self, result, glyph, bbox, inference_size, context, verbose=False):
        cancel = self.retry_cancel_check
        if cancel:
            cancel()
        protection = crop_protection_mask(context.get("protected_mask"), bbox, result.shape)
        native_mask = repair_mask(glyph, bbox, self.lama_repair_halo,
                                  context.get("context_panel_bbox"), protection)
        if not native_mask.any():
            return result, np.asarray(glyph, bool) & ~protection
        native_input = Image.fromarray(result)
        size = inference_size if self.lama_input_resolution == "klein_input" else native_input.size
        lama_input = native_input.resize(size, Image.Resampling.LANCZOS) if size != native_input.size else native_input
        # Area sampling keeps thin mask pixels when Klein's dimensions are smaller.
        input_mask = (cv2.resize(native_mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
                      if size != native_input.size else native_mask)
        input_protection = (cv2.resize(protection.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
                            if size != native_input.size else protection)
        input_mask &= ~input_protection
        request = uuid.uuid4().hex
        report = dict(policy=POLICY, status="running", halo_px=self.lama_repair_halo,
                      resolution=self.lama_input_resolution, native_size=list(native_input.size),
                      input_size=list(size), repair_pixels=int(native_mask.sum()),
                      lighting_correction=self.luminance_correction, precision="fp32",
                      panel_bbox=context.get("context_panel_bbox"))
        if isinstance(self, RectangleKleinInpainter):
            report["mask_basis"] = "text_regions"
        emit_inspection("lama_input", request_id=request, model="LaMa Large", image=lama_input,
                        mask=Image.fromarray(input_mask.astype(np.uint8) * 255), bbox=bbox,
                        seed=None, repair=report)
        started = time.perf_counter()
        with self.manager.flux_inference_lock:
            if cancel:
                cancel()
            returned = run_lama_large(lama_input, input_mask.astype(np.uint8) * 255,
                                     device=self.DEVICE, inpainting_size=max(256, *size),
                                     precision="fp32", verbose=verbose)
        report.update(status="applied", inference_seconds=time.perf_counter() - started)
        if returned.size != size:
            raise ValueError("LaMa Large returned an unexpected image size")
        emit_inspection("lama_output", request_id=request, image=returned)
        if cancel:
            cancel()
        patch = returned.resize(native_input.size, Image.Resampling.LANCZOS) if size != native_input.size else returned
        final = result.copy()
        final[native_mask] = np.asarray(patch.convert("RGB"))[native_mask]
        emit_inspection("lama_repair", request_id=request, report=report,
                        images=dict(before_lama=native_input,
                                    repair_mask=Image.fromarray(native_mask.astype(np.uint8) * 255),
                                    after_lama=Image.fromarray(final)))
        emit_inspection("lama_corrected", request_id=request, image=Image.fromarray(final))
        return final, (glyph | native_mask) & ~protection


class RectangleKleinLamaInpainter(KleinLamaInpainter, RectangleKleinInpainter):
    """Same LaMa variants as Mode 9, with text regions instead of glyph shapes."""
    uses_adaptive_glyph_mask = False
    mask_event = "klein_rectangle"
    _replacement_data = RectangleKleinInpainter._replacement_data
