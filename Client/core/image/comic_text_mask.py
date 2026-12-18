"""Comic-text-detector segmentation masks for LaMa outside-text cleanup.

Uses the dmMaze CTD implementation and checkpoint bundled with the editor.
The segmentation head is used directly: text-line detections are not required
and bounding boxes only restrict which pixels may be edited.
"""
import cv2
import numpy as np
import torch

from .lama_inpainting import (
    _DETECTOR_RUNTIME_LOCK, _HGMZHN_RUNTIME, _ensure_hgmzhn_runtime,
    _normalize_detector_device,
)

_MODEL = None


def _predict_ctd_mask(crop_bgr, device):
    global _MODEL
    _ensure_hgmzhn_runtime()
    from manga_translator.detection.ctd import preprocess_img, postprocess_mask
    from manga_translator.detection.ctd_utils.basemodel import TextDetBase

    checkpoint = _HGMZHN_RUNTIME / "models" / "detection" / "comictextdetector.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError("Bundled comictextdetector.pt checkpoint is missing")
    if _MODEL is None:
        _MODEL = TextDetBase(str(checkpoint), device=device, act="leaky").eval()
    _MODEL.to(device)
    # Match the bundled detector's RGB input convention and letterbox removal.
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor, _, dw, dh = preprocess_img(
        crop_rgb, input_size=(1024, 1024), device=device, to_tensor=True,
    )
    with torch.inference_mode():
        _, segmentation, _ = _MODEL(tensor)
        raw = postprocess_mask(segmentation)
    raw = raw[:raw.shape[0] - dh, :raw.shape[1] - dw]
    return cv2.resize(raw, (crop_bgr.shape[1], crop_bgr.shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def ctd_glyph_mask(image_bgr, domain, *, device=None, verbose=False):
    """Return CTD glyph pixels with a one-pixel edge, clipped to the OSB domain.

    Missing/insufficient segmentation leaves the region unchanged. No DBNet
    or rectangular mask fallback, and no Flux expansion or CTD 5x5 dilation.
    """
    image = np.asarray(image_bgr)
    domain = np.asarray(domain) > 0
    if domain.ndim == 3:
        domain = domain[..., 0]
    if image.ndim != 3 or domain.shape != image.shape[:2] or not domain.any():
        return None, "CTD skipped: invalid image or outside-text domain"
    x, y, width, height = cv2.boundingRect(domain.astype(np.uint8))
    x1, y1 = max(0, x - 32), max(0, y - 32)
    x2, y2 = min(image.shape[1], x + width + 32), min(image.shape[0], y + height + 32)
    run_device = _normalize_detector_device(device)
    try:
        with _DETECTOR_RUNTIME_LOCK:
            try:
                raw = _predict_ctd_mask(image[y1:y2, x1:x2, :3], run_device)
            except Exception:
                if run_device == "cpu":
                    raise
                raw = _predict_ctd_mask(image[y1:y2, x1:x2, :3], "cpu")
    except Exception as exc:
        return None, f"CTD segmentation failed: {exc}"
    mask = np.zeros(domain.shape, dtype=np.uint8)
    mask[y1:y2, x1:x2] = np.asarray(raw) >= 77  # probability >= 0.30
    mask &= domain.astype(np.uint8)
    pixels, region_pixels = int(mask.sum()), int(domain.sum())
    if pixels < max(16, int(region_pixels * .005)):
        return None, f"CTD glyph coverage is insufficient (px={pixels}); region left unchanged"
    if pixels > region_pixels * .45:
        return None, f"CTD mask too broad ({pixels / region_pixels:.2f}); region left unchanged"
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    return mask & domain, f"Comic Text Detector segmentation px={pixels}, threshold=0.30, edge=1px"
