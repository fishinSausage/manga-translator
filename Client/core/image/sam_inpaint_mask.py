"""One enclosing-crop Koharu SAM mask for exact inpaint-result compositing."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import math
import sys
import threading

import cv2
import numpy as np
from PIL import Image


APP = Path(__file__).resolve().parents[2]
BENCHMARK = (APP / "vendor/sam" if (APP / "portable-native.json").is_file()
             else APP / "segmentation_benchmark")
YOLO_WEIGHTS = APP / "models/yolo/animetext_yolov12x.pt"
SAM_WEIGHTS = BENCHMARK / "weights/koharu.safetensors"
DETECTOR_CONFIDENCE = 0.30
SAM_SCORE = 0.30
DILATION_RADIUS = 12
_SAM_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _detector():
    from ultralytics import YOLO

    if not YOLO_WEIGHTS.is_file():
        raise FileNotFoundError(f"AnimeText weights missing: {YOLO_WEIGHTS}")
    return YOLO(str(YOLO_WEIGHTS))


@lru_cache(maxsize=2)
def _sam_model(device: str):
    import torch
    from safetensors.torch import load_file

    if not SAM_WEIGHTS.is_file():
        raise FileNotFoundError(f"Koharu SAM weights missing: {SAM_WEIGHTS}")
    for directory in (BENCHMARK / "vendor", BENCHMARK / "vendor/Hi-SAM-main"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from koharu_inference import install_checkpoint_compatibility, prepare
    from hi_sam.modeling.build import model_registry

    install_checkpoint_compatibility()
    model = model_registry["vit_l"](
        args=SimpleNamespace(checkpoint=None, model_type="vit_l", attn_layers=1,
                             prompt_len=12, hier_det=False)
    )
    model.load_state_dict(load_file(str(SAM_WEIGHTS), device="cpu"), strict=True)
    # Keep the checkpoint cached on CPU between pages so Flux can use GPU memory.
    return model.eval(), prepare


def pixel_box(box: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Native pixels whose centers fall inside a float xyxy detector box."""
    w, h = size
    x0, y0, x1, y1 = box
    return (max(0, min(w, math.ceil(x0 - .5))),
            max(0, min(h, math.ceil(y0 - .5))),
            max(0, min(w, math.ceil(x1 - .5))),
            max(0, min(h, math.ceil(y1 - .5))))


def mask_from_scores(
    scores: np.ndarray, boxes: list[list[float]], extent: tuple[int, int, int, int],
    page_size: tuple[int, int],
) -> np.ndarray:
    """Threshold/dilate separately per original box; never seed outside it."""
    w, h = page_size
    left, top, _, _ = extent
    output = np.zeros((h, w), dtype=bool)
    cut = math.log(SAM_SCORE / (1 - SAM_SCORE))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATION_RADIUS + 1,) * 2)
    for box in boxes:
        x0, y0, x1, y1 = pixel_box(box, page_size)
        if x1 <= x0 or y1 <= y0:
            continue
        seed = scores[y0 - top:y1 - top, x0 - left:x1 - left] > cut
        if seed.shape != (y1 - y0, x1 - x0):
            raise ValueError("SAM crop does not contain the detector box")
        dilated = cv2.dilate(seed.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        output[y0:y1, x0:x1] |= dilated > 0
    return output


def segment_for_inpainting(image: Image.Image, device: str = "cuda") -> dict:
    """Detect at .30, run SAM once on the tight enclosing crop, skip empty pages."""
    import torch

    source = image.convert("RGB")
    w, h = source.size
    result = _detector().predict(
        cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR),
        conf=DETECTOR_CONFIDENCE, imgsz=768, device=device, verbose=False,
    )[0]
    boxes = result.boxes.xyxy.cpu().tolist()
    confidence = result.boxes.conf.cpu().tolist()
    if not boxes:
        return {"mask": np.zeros((h, w), dtype=bool), "boxes": [], "confidence": [],
                "extent": None, "skipped_empty": True}

    left = max(0, math.floor(min(box[0] for box in boxes)))
    top = max(0, math.floor(min(box[1] for box in boxes)))
    right = min(w, math.ceil(max(box[2] for box in boxes)))
    bottom = min(h, math.ceil(max(box[3] for box in boxes)))
    extent = (left, top, right, bottom)
    crop = source.crop(extent)
    with _SAM_LOCK:
        model, prepare = _sam_model(device)
        tensor, (rw, rh) = prepare(crop)
        try:
            model.to(device)
            with torch.inference_mode(), torch.autocast(
                device_type=torch.device(device).type, dtype=torch.bfloat16,
                enabled=torch.device(device).type == "cuda",
            ):
                logits = model([{"image": tensor.to(device).contiguous(),
                                 "original_size": (1024, 1024)}], multimask_output=False)[3]
            raw = logits[0, 0, :rh, :rw].float().cpu().numpy()
        finally:
            model.to("cpu")
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    scores = cv2.resize(raw, crop.size, interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(scores).all():
        raise ValueError("SAM produced nonfinite scores")
    # Match the float16 native-resolution score cache used in the benchmark.
    scores = scores.astype(np.float16).astype(np.float32)
    mask = mask_from_scores(scores, boxes, extent, (w, h))
    return {"mask": mask, "boxes": boxes, "confidence": confidence,
            "extent": extent, "skipped_empty": False}


def segment_glyph_crop(image: Image.Image, device: str = "cuda") -> np.ndarray:
    """Native crop HR logits, without an extra detector or mask dilation."""
    import torch

    source = image.convert("RGB")
    with _SAM_LOCK:
        model, prepare = _sam_model(device)
        tensor, (rw, rh) = prepare(source)
        try:
            model.to(device)
            with torch.inference_mode(), torch.autocast(
                device_type=torch.device(device).type, dtype=torch.bfloat16,
                enabled=torch.device(device).type == "cuda",
            ):
                logits = model([{"image": tensor.to(device).contiguous(),
                                 "original_size": (1024, 1024)}], multimask_output=False)[3]
            raw = logits[0, 0, :rh, :rw].float().cpu().numpy()
        finally:
            model.to("cpu")
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    restored = cv2.resize(raw, source.size, interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(restored).all():
        raise ValueError("SAM produced nonfinite crop logits")
    return restored


def composite_only_mask(original: Image.Image, inpainted: Image.Image, mask: np.ndarray) -> Image.Image:
    """Keep inpainter context/erase padding, but paste its result only at glyph pixels."""
    if original.size != inpainted.size or mask.shape != (original.height, original.width):
        raise ValueError("Inpaint result and SAM mask must match original page size")
    if not np.any(mask):
        return original.copy()
    if inpainted.mode != original.mode:
        inpainted = inpainted.convert(original.mode)
    return Image.composite(inpainted, original, Image.fromarray(mask.astype(np.uint8) * 255))
