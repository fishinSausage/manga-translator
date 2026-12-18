"""Mask generation and complex-bubble cleanup for the selected backend."""
import cv2
import numpy as np
from PIL import Image

from core.inspection import emit_inspection
from .inpainting import FluxKleinInpainter, LamaMangaInpainter
from .lama_inpainting import build_dbnet_lama_text_mask
from utils.logging import log_message


def dbnet_glyph_mask(image_bgr, domain, *, device=None, verbose=False):
    """Detect glyphs in a region, retaining a one-pixel edge inside its domain.

    No rectangle fallback: a missing DBNet mask is reported to the caller.
    """
    domain = np.asarray(domain) > 0
    mask, reason = build_dbnet_lama_text_mask(
        image_bgr, domain.astype(np.uint8) * 255,
        device=device, padding=32, verbose=verbose,
    )
    if mask is None:
        return None, reason
    mask = (np.asarray(mask) > 0) & domain
    if np.count_nonzero(mask) < max(16, int(np.count_nonzero(domain) * .005)):
        return None, "DBNet glyph coverage is insufficient; region left unchanged"
    mask = cv2.dilate(mask.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    return mask & domain, reason


def clean_complex_bubbles(image_bgr, source_bgr, bubbles, *, method, device,
                          huggingface_token="", steps=4, cpu_offload=True,
                          low_vram=False, luminance_correction=True,
                          upscale_small_crops=True, prompt="", seed=1, verbose=False):
    """Use the selected inpainter, preserving pixels outside each cleanup mask."""
    if method not in ("lama_manga", "flux_klein_4b", "flux_klein_9b"):
        raise ValueError(f"Unsupported complex-bubble backend: {method}")
    if method == "lama_manga":
        inpainter = LamaMangaInpainter(device=device, verbose=verbose)
    else:
        inpainter = FluxKleinInpainter(
            variant="9b" if method == "flux_klein_9b" else "4b", device=device,
            huggingface_token=huggingface_token, num_inference_steps=steps,
            cpu_offload=cpu_offload, low_vram=low_vram,
            luminance_correction=luminance_correction,
            upscale_small_crops=upscale_small_crops, prompt=prompt, verbose=verbose,
        )
    result = image_bgr.copy()
    protection = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    try:
        for bubble in bubbles:
            domain = np.asarray(bubble.get("base_mask", bubble["mask"])) > 0
            if domain.ndim == 3:
                domain = domain[..., 0]
            # Upstream cleaning.py passes process_single_bubble's final_mask
            # directly to the complex-bubble inpainter. That threshold/contour
            # path is still present locally as bubble["mask"]. Do not substitute
            # DBNet glyphs, the extended clean_mask, or a bounding rectangle.
            mask = np.asarray(bubble["mask"]) > 0
            reason = "Original threshold/contour bubble mask is empty"
            bubble["inpaint_mask_source"] = "original_threshold_contours"
            bubble["inpaint_backend"] = method
            # Even on failure, do not erase the complex background with a solid fill.
            bubble["inpainted"] = True
            if mask is None or not np.any(mask):
                bubble["inpaint_error"] = reason
                emit_inspection("stage_error", stage_key="bubble_clean", error_type="GlyphMaskMissing")
                log_message(f"{method} bubble {bubble.get('bbox')}: {reason}; left unchanged", always_print=True)
                continue
            input_bgr = result[..., :3].copy()
            input_bgr[domain] = source_bgr[..., :3][domain]
            input_pil = Image.fromarray(cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB))
            ys, xs = np.where(mask)
            clip = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            try:
                output = inpainter.inpaint_mask(
                    input_pil, mask, seed=seed,
                    verbose=verbose, strict_mask_clipping=True, composite_clip_bbox=clip,
                )
                output_bgr = cv2.cvtColor(np.asarray(output.convert("RGB")), cv2.COLOR_RGB2BGR)
                result[mask, :3] = output_bgr[mask]
                protection[mask] = 255
                bubble["selected_inpaint_mask"] = mask.astype(np.uint8) * 255
            except Exception as exc:
                bubble["inpaint_error"] = "Selected backend failed; see local process log"
                emit_inspection("stage_error", stage_key="bubble_clean", error_type="SelectedInpainterError")
                log_message(f"{method} complex-bubble inpainting failed: {exc}; left unchanged", always_print=True)
    finally:
        inpainter.unload_models()
    return result, protection
