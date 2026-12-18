from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from utils.logging import log_message

_APP = Path(__file__).resolve().parents[2]
_HGMZHN_RUNTIME = (_APP / "vendor/cleanup" if (_APP / "portable-native.json").is_file()
                   else _APP / "advanced_editor/hgmzhn_runtime")

DETECTOR_HOLE_SEED_MIN_ASPECT = 2.5
DETECTOR_HOLE_SEED_MIN_BASE_COVERAGE = 0.70
DETECTOR_HOLE_SEED_MIN_RATIO = 0.20
DETECTOR_HOLE_SEED_MAX_RATIO = 0.45
DETECTOR_HOLE_SEED_MIN_PIXELS = 256
DBNET_LAMA_TEXT_THRESHOLD = 0.30
DBNET_LAMA_BOX_THRESHOLD = 0.30
DBNET_LAMA_UNCLIP_RATIO = 1.5
DBNET_LAMA_FULL_DETECT_SIZE = 1280
DBNET_LAMA_FULL_TEXT_THRESHOLD = 0.30
DBNET_LAMA_FULL_BOX_THRESHOLD = 0.30
DBNET_LAMA_FULL_UNCLIP_RATIO = 2.50
DBNET_LAMA_MIN_TEXT_PIXELS = 16
DBNET_LAMA_MAX_MASK_RATIO = 0.45
DBNET_LAMA_CROP_PADDING = 8
CMANGA_COMPAT_TIMEOUT_SECONDS = 1800

# hgmzhn keeps one global inpainter instance per backend. Parallel batch
# workers must not unload that shared instance while another worker dispatches.
_LAMA_RUNTIME_LOCK = threading.RLock()
_DETECTOR_RUNTIME_LOCK = threading.RLock()


def build_detector_text_hole_seed_mask(
    bubble_mask: np.ndarray,
    processed_mask: np.ndarray,
    text_boxes: list | tuple | None,
    detection_bbox: tuple | list | None,
) -> np.ndarray:
    """Recover source glyph holes only for a strict tall-bubble failure case."""
    bubble = np.where(np.asarray(bubble_mask) > 0, 255, 0).astype(np.uint8)
    if bubble.ndim == 3:
        bubble = bubble[..., 0]
    processed = np.where(np.asarray(processed_mask) > 0, 255, 0).astype(np.uint8)
    if processed.ndim == 3:
        processed = processed[..., 0]
    empty = np.zeros_like(bubble)
    if (
        bubble.shape != processed.shape
        or len(text_boxes or []) != 1
        or not np.any(bubble)
    ):
        return empty

    x, y, width, height = cv2.boundingRect((bubble > 0).astype(np.uint8))
    if width <= 0 or height <= 0:
        return empty
    if detection_bbox and len(detection_bbox) >= 4:
        try:
            box_width = max(
                1.0,
                float(detection_bbox[2]) - float(detection_bbox[0]),
            )
            box_height = max(
                1.0,
                float(detection_bbox[3]) - float(detection_bbox[1]),
            )
        except (TypeError, ValueError):
            return empty
    else:
        box_width = float(width)
        box_height = float(height)
    if box_height / box_width < DETECTOR_HOLE_SEED_MIN_ASPECT:
        return empty

    bubble_area = int(np.count_nonzero(bubble))
    bounds_area = max(1, width * height)
    if (
        bubble_area / float(bounds_area)
        < DETECTOR_HOLE_SEED_MIN_BASE_COVERAGE
    ):
        return empty

    boxes_mask = np.zeros_like(bubble)
    image_height, image_width = bubble.shape[:2]
    for box in text_boxes:
        try:
            x0, y0, x1, y1 = [int(round(float(value))) for value in box[:4]]
        except (TypeError, ValueError):
            continue
        x0 = max(0, min(image_width, x0))
        y0 = max(0, min(image_height, y0))
        x1 = max(x0, min(image_width, x1))
        y1 = max(y0, min(image_height, y1))
        if x1 > x0 and y1 > y0:
            boxes_mask[y0:y1, x0:x1] = 255
    if not np.any(boxes_mask):
        return empty

    safe_bubble = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    if not np.any(safe_bubble):
        safe_bubble = bubble
    holes = np.where(
        (bubble > 0)
        & (processed == 0)
        & (boxes_mask > 0)
        & (safe_bubble > 0),
        255,
        0,
    ).astype(np.uint8)
    hole_count = int(np.count_nonzero(holes))
    hole_ratio = hole_count / float(max(1, bubble_area))
    if (
        hole_count < DETECTOR_HOLE_SEED_MIN_PIXELS
        or hole_ratio < DETECTOR_HOLE_SEED_MIN_RATIO
        or hole_ratio > DETECTOR_HOLE_SEED_MAX_RATIO
    ):
        return empty
    return holes


def build_lama_inpaint_mask(
    text_mask: np.ndarray,
    bubble_mask: np.ndarray,
    kernel_size: int,
    dilation_offset: int,
) -> np.ndarray:
    """Expand text strokes using hgmzhn's adaptive mask-refinement sizing."""
    text = np.where(np.asarray(text_mask) > 0, 255, 0).astype(np.uint8)
    bubble = np.where(np.asarray(bubble_mask) > 0, 255, 0).astype(np.uint8)
    if text.ndim == 3:
        text = text[..., 0]
    if bubble.ndim == 3:
        bubble = bubble[..., 0]
    if text.shape != bubble.shape:
        raise ValueError("Text and bubble masks must have the same dimensions.")

    safe_bubble = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    if not np.any(safe_bubble):
        safe_bubble = bubble

    size = max(1, min(31, int(kernel_size)))
    if size % 2 == 0:
        size += 1
    offset = max(0, min(256, int(dilation_offset)))

    expanded = np.zeros_like(text)
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        text,
        connectivity=8,
    )
    for label_id in range(1, label_count):
        width = int(stats[label_id, cv2.CC_STAT_WIDTH])
        height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if width <= 0 or height <= 0:
            continue

        minor_side = min(width, height)
        major_side = max(width, height)
        if major_side >= minor_side * 2.5:
            # Long, thin glyphs such as 一 need context based on their full
            # stroke length; using only thickness leaves source-shaped edges.
            text_size = max(3, min(major_side, 64))
        else:
            text_size = max(3, min(minor_side, 64))
        adaptive_size = max(
            (int((text_size + offset) * 0.3) // 2) * 2 + 1,
            3,
        )
        adaptive_size = min(adaptive_size, 127)
        component = np.where(labels == label_id, 255, 0).astype(np.uint8)
        component = cv2.dilate(
            component,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (adaptive_size, adaptive_size),
            ),
            iterations=1,
        )
        expanded = cv2.bitwise_or(expanded, component)

    if size > 1 and np.any(expanded):
        expanded = cv2.dilate(
            expanded,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
            iterations=1,
        )

    return cv2.bitwise_and(expanded, safe_bubble)


def _normalize_detector_device(device: Any) -> str:
    requested = str(device or "auto").lower()
    if requested.startswith("cuda"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested in {"mps", "cpu"}:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _env_flag_enabled(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _normalize_lama_device(device: Any) -> str:
    """Prefer GPU for LAMA unless explicitly disabled for deployment/debugging."""
    if _env_flag_enabled("MANGATRANSLATOR_LAMA_FORCE_CPU"):
        return "cpu"
    requested = str(device or "auto").lower()
    if requested.startswith("cuda"):
        return requested if torch.cuda.is_available() else "cpu"
    if requested == "mps":
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cpu":
        return "cpu"
    return "cpu"


def build_dbnet_lama_text_mask(
    image_bgr: np.ndarray,
    bubble_mask: np.ndarray,
    *,
    device: Any = None,
    threshold: float = DBNET_LAMA_TEXT_THRESHOLD,
    padding: int = DBNET_LAMA_CROP_PADDING,
    verbose: bool = False,
) -> tuple[np.ndarray | None, str]:
    """Use hgmzhn DBNet+ResNet34 to get a text-only mask for LAMA cleanup."""
    try:
        _ensure_hgmzhn_runtime()
        from manga_translator.config import Detector
        from manga_translator.detection import dispatch, prepare
    except Exception as exc:
        return None, f"DBNet unavailable: {exc}"

    image = np.asarray(image_bgr)
    if image.ndim != 3:
        return None, "DBNet skipped: source image is not BGR/RGB"
    source_bgr = image[..., :3]
    bubble = np.where(np.asarray(bubble_mask) > 0, 255, 0).astype(np.uint8)
    if bubble.ndim == 3:
        bubble = bubble[..., 0]
    if bubble.shape != source_bgr.shape[:2] or not np.any(bubble):
        return None, "DBNet skipped: invalid bubble mask"

    x, y, width, height = cv2.boundingRect((bubble > 0).astype(np.uint8))
    if width <= 0 or height <= 0:
        return None, "DBNet skipped: empty bubble bounds"
    image_height, image_width = bubble.shape[:2]
    pad = max(0, int(round(float(padding))))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image_width, x + width + pad)
    y2 = min(image_height, y + height + pad)
    if x2 <= x1 or y2 <= y1:
        return None, "DBNet skipped: empty crop"

    crop_bgr = source_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_width = x2 - x1
    crop_height = y2 - y1
    longest_side = max(crop_width, crop_height)
    detect_size = min(2048, max(1024, ((longest_side + 31) // 32) * 32))
    text_threshold = max(0.01, min(0.99, float(threshold)))
    box_threshold = text_threshold
    run_device = _normalize_detector_device(device)

    async def infer(run_device_name: str):
        await prepare(Detector.default)
        return await dispatch(
            Detector.default,
            crop_rgb,
            detect_size,
            text_threshold,
            box_threshold,
            DBNET_LAMA_UNCLIP_RATIO,
            device=run_device_name,
            verbose=False,
        )

    try:
        with _DETECTOR_RUNTIME_LOCK:
            try:
                textlines, raw_mask, _debug = _run_async(infer(run_device))
            except Exception:
                if run_device == "cpu":
                    raise
                textlines, raw_mask, _debug = _run_async(infer("cpu"))
    except Exception as exc:
        return None, f"DBNet failed: {exc}"

    if raw_mask is None:
        return None, "DBNet returned no mask"
    mask = np.asarray(raw_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.ndim != 2:
        return None, "DBNet returned invalid mask"
    if mask.shape != (crop_height, crop_width):
        mask = cv2.resize(
            mask.astype(np.float32),
            (crop_width, crop_height),
            interpolation=cv2.INTER_LINEAR,
        )
    if mask.dtype == np.uint8:
        local_text = np.where(mask >= int(round(text_threshold * 255.0)), 255, 0)
    else:
        local_text = np.where(mask >= text_threshold, 255, 0)
    local_text = local_text.astype(np.uint8)

    full_mask = np.zeros_like(bubble)
    full_mask[y1:y2, x1:x2] = local_text
    safe_bubble = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    if not np.any(safe_bubble):
        safe_bubble = bubble
    full_mask = cv2.bitwise_and(full_mask, safe_bubble)

    mask_pixels = int(np.count_nonzero(full_mask))
    bubble_pixels = int(np.count_nonzero(safe_bubble))
    if mask_pixels < DBNET_LAMA_MIN_TEXT_PIXELS:
        return None, f"DBNet found no text mask (px={mask_pixels})"
    mask_ratio = mask_pixels / float(max(1, bubble_pixels))
    if mask_ratio > DBNET_LAMA_MAX_MASK_RATIO:
        return None, f"DBNet mask too broad ({mask_ratio:.2f})"

    return (
        full_mask,
        f"DBNet+ResNet34 mask px={mask_pixels}, ratio={mask_ratio:.2f}, "
        f"textlines={len(textlines or [])}, threshold={text_threshold:.2f}",
    )


def build_dbnet_lama_full_raw_mask(
    image_bgr: np.ndarray,
    *,
    device: Any = None,
    detect_size: int = DBNET_LAMA_FULL_DETECT_SIZE,
    text_threshold: float = DBNET_LAMA_FULL_TEXT_THRESHOLD,
    box_threshold: float = DBNET_LAMA_FULL_BOX_THRESHOLD,
    unclip_ratio: float = DBNET_LAMA_FULL_UNCLIP_RATIO,
    verbose: bool = False,
) -> tuple[np.ndarray | None, str]:
    """Run hgmzhn DBNet+ResNet34 like C:\\manga and return its full-page raw mask."""
    try:
        _ensure_hgmzhn_runtime()
        from manga_translator.config import Detector
        from manga_translator.detection import dispatch, prepare
    except Exception as exc:
        return None, f"DBNet unavailable: {exc}"

    image = np.asarray(image_bgr)
    if image.ndim != 3:
        return None, "DBNet skipped: source image is not BGR/RGB"
    source_bgr = image[..., :3]
    if source_bgr.size == 0:
        return None, "DBNet skipped: empty source image"
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
    image_height, image_width = source_bgr.shape[:2]

    run_device = _normalize_detector_device(device)
    detect_size = max(256, int(detect_size))
    text_threshold = max(0.01, min(0.99, float(text_threshold)))
    box_threshold = max(0.01, min(0.99, float(box_threshold)))
    unclip_ratio = max(0.1, float(unclip_ratio))

    async def infer(run_device_name: str):
        await prepare(Detector.default)
        return await dispatch(
            Detector.default,
            source_rgb,
            detect_size,
            text_threshold,
            box_threshold,
            unclip_ratio,
            device=run_device_name,
            verbose=False,
        )

    try:
        with _DETECTOR_RUNTIME_LOCK:
            try:
                textlines, raw_mask, _debug = _run_async(infer(run_device))
            except Exception:
                if run_device == "cpu":
                    raise
                textlines, raw_mask, _debug = _run_async(infer("cpu"))
    except Exception as exc:
        return None, f"DBNet failed: {exc}"

    if raw_mask is None:
        return None, "DBNet returned no raw mask"
    mask = np.asarray(raw_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.ndim != 2:
        return None, "DBNet returned invalid raw mask"
    if mask.shape != (image_height, image_width):
        mask = cv2.resize(
            mask.astype(np.float32),
            (image_width, image_height),
            interpolation=cv2.INTER_LINEAR,
        )
    if mask.dtype != np.uint8:
        mask_float = mask.astype(np.float32)
        if mask_float.size and float(np.nanmax(mask_float)) <= 1.0:
            mask_float *= 255.0
        mask = np.clip(mask_float, 0, 255).astype(np.uint8)
    else:
        mask = mask.copy()

    mask_pixels = int(np.count_nonzero(mask))
    if mask_pixels <= 0:
        return None, "DBNet full-page raw mask is empty"
    return (
        mask,
        "DBNet+ResNet34 full-page raw mask "
        f"px={mask_pixels}, textlines={len(textlines or [])}, "
        f"detect_size={detect_size}, text_threshold={text_threshold:.2f}, "
        f"box_threshold={box_threshold:.2f}, unclip={unclip_ratio:.2f}",
    )


def _find_cmanga_compat_runtime() -> tuple[Path | None, Path | None, str]:
    """Find the user's C:\\manga runtime for byte-for-byte compatible LAMA tests."""
    env_python = os.environ.get("MANGATRANSLATOR_CMANGA_PYTHON")
    env_root = os.environ.get("MANGATRANSLATOR_CMANGA_ROOT")
    candidates: list[tuple[Path, Path]] = []
    if env_python:
        py = Path(env_python)
        root = Path(env_root) if env_root else Path(r"C:\manga")
        candidates.append((py, root))
    root = Path(env_root) if env_root else Path(r"C:\manga")
    candidates.extend(
        [
            (root / "Miniconda3" / "envs" / "manga-env" / "python.exe", root),
            (root / "venv" / "Scripts" / "python.exe", root),
            (root / ".venv" / "Scripts" / "python.exe", root),
        ]
    )
    for python_path, root_path in candidates:
        if (
            python_path.is_file()
            and (root_path / "manga_translator").is_dir()
        ):
            return python_path, root_path, "found"
    return None, None, "C:\\manga compatible Python was not found"


def _apply_cmanga_detection_nms(textlines: list[Any] | tuple[Any, ...] | None) -> list[Any]:
    """Mirror C:\\manga's post-DBNet duplicate-line suppression."""
    if not textlines:
        return []
    try:
        from shapely.geometry import Polygon

        def calculate_iou(box_1: Any, box_2: Any) -> float:
            poly_1 = Polygon(box_1.pts)
            poly_2 = Polygon(box_2.pts)
            if not poly_1.is_valid or not poly_2.is_valid:
                return 0.0
            union_area = poly_1.union(poly_2).area
            if union_area == 0:
                return 0.0
            return float(poly_1.intersection(poly_2).area / union_area)

        pending = list(textlines)
        pending.sort(key=lambda box: box.prob, reverse=True)
        kept: list[Any] = []
        while pending:
            current_box = pending.pop(0)
            kept.append(current_box)
            pending = [
                box
                for box in pending
                if calculate_iou(current_box, box) < 0.9
            ]
        return kept
    except Exception:
        return list(textlines)


def _run_bundled_cmanga_exact_lama(
    image_bgr: np.ndarray,
    *,
    device: Any,
    inpainting_size: int,
    precision: str,
    verbose: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
    """
    Run the same C:\\manga DBNet -> NMS -> mask_refinement -> LAMA flow in-process.

    This path is distribution-friendly, but it requires the bundled runtime to
    include pydensecrf. Without that native extension, importing C:\\manga's
    mask_refinement module fails and we must use another fallback.
    """
    try:
        _ensure_hgmzhn_runtime()
        from manga_translator.config import (
            Config,
            Detector,
            Inpainter,
            InpaintPrecision,
        )
        from manga_translator.detection import dispatch as dispatch_detection
        from manga_translator.inpainting import (
            dispatch as dispatch_inpainting,
            unload as unload_inpainting,
        )
        from manga_translator.mask_refinement import (
            dispatch as dispatch_mask_refinement,
        )
        from manga_translator.mask_refinement import (
            text_mask_utils as mask_refinement_utils,
        )
        from manga_translator.textline_merge import (
            dispatch as dispatch_textline_merge,
        )
    except Exception as exc:
        return None, None, None, f"bundled C:\\manga-code route unavailable: {exc}"

    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] < 3:
        return None, None, None, "bundled C:\\manga-code route skipped: invalid image"

    size = max(256, min(4096, int(inpainting_size)))
    precision_name = str(precision or "fp32").lower()
    if precision_name not in {"bf16", "fp16", "fp32"}:
        precision_name = "fp32"

    requested_device = _normalize_lama_device(device)

    image_rgb = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB)

    async def infer(run_device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        config = Config()
        config.detector.detector = Detector.default
        config.detector.use_yolo_obb = False
        config.inpainter.inpainter = Inpainter.lama_large
        config.inpainter.inpainting_size = size
        config.inpainter.inpainting_precision = InpaintPrecision(precision_name)
        config.inpainter.force_use_torch_inpainting = (
            run_device.startswith("cuda") or run_device == "mps"
        )

        textlines, raw_mask, _debug = await dispatch_detection(
            config.detector.detector,
            image_rgb,
            config.detector.detection_size,
            config.detector.text_threshold,
            config.detector.box_threshold,
            config.detector.unclip_ratio,
            run_device,
            verbose,
            False,
            config.detector.yolo_obb_conf,
            config.detector.yolo_obb_overlap_threshold,
            config.detector.min_box_area_ratio,
            None,
        )
        detected_count = len(textlines or [])
        textlines = _apply_cmanga_detection_nms(textlines or [])

        forward_textlines = []
        other_textlines = []
        for txtln in textlines:
            det_label = getattr(txtln, "det_label", None) or getattr(
                txtln, "yolo_label", None
            )
            if isinstance(det_label, str) and det_label.strip().lower() == "other":
                other_textlines.append(txtln)
            else:
                forward_textlines.append(txtln)

        text_regions = await dispatch_textline_merge(
            forward_textlines,
            image_rgb.shape[1],
            image_rgb.shape[0],
            config,
            verbose=verbose,
            model_assisted_other_textlines=(
                other_textlines
                if bool(getattr(config.ocr, "merge_special_require_full_wrap", True))
                else None
            ),
        )
        refined_mask = await dispatch_mask_refinement(
            text_regions,
            image_rgb,
            raw_mask,
            method="fit_text",
            dilation_offset=config.mask_dilation_offset,
            verbose=verbose,
            kernel_size=config.kernel_size,
            use_model_bubble_repair_intersection=False,
            limit_mask_dilation_to_bubble_mask=False,
            debug_path_fn=None,
        )
        inpainted_rgb = await dispatch_inpainting(
            Inpainter.lama_large,
            image_rgb,
            refined_mask,
            config.inpainter,
            config.inpainter.inpainting_size,
            run_device,
            verbose,
        )

        raw_mask_u8 = np.asarray(raw_mask)
        if raw_mask_u8.ndim == 3:
            raw_mask_u8 = raw_mask_u8[..., 0]
        if raw_mask_u8.dtype != np.uint8:
            raw_mask_float = raw_mask_u8.astype(np.float32)
            if raw_mask_float.size and float(np.nanmax(raw_mask_float)) <= 1.0:
                raw_mask_float *= 255.0
            raw_mask_u8 = np.clip(raw_mask_float, 0, 255).astype(np.uint8)
        refined_mask_u8 = np.where(
            np.asarray(refined_mask) > 0,
            255,
            0,
        ).astype(np.uint8)
        stats = {
            "device": run_device,
            "force_torch": bool(config.inpainter.force_use_torch_inpainting),
            "detected_textlines": detected_count,
            "nms_textlines": len(textlines),
            "text_regions": len(text_regions or []),
            "raw_mask_px": int(np.count_nonzero(raw_mask_u8)),
            "refined_mask_px": int(np.count_nonzero(refined_mask_u8)),
            "inpainting_size": int(config.inpainter.inpainting_size),
            "precision": precision_name,
            "pydensecrf": bool(
                getattr(mask_refinement_utils, "PYDENSECRF_AVAILABLE", True)
            ),
        }
        return (
            np.asarray(inpainted_rgb, dtype=np.uint8),
            refined_mask_u8,
            raw_mask_u8,
            stats,
        )

    try:
        with _DETECTOR_RUNTIME_LOCK, _LAMA_RUNTIME_LOCK:
            try:
                result_rgb, refined_mask, raw_mask, stats = _run_async(
                    infer(requested_device)
                )
            except Exception:
                if requested_device == "cpu":
                    raise
                result_rgb, refined_mask, raw_mask, stats = _run_async(infer("cpu"))
            try:
                _run_async(unload_inpainting(Inpainter.lama_large))
            except Exception:
                pass
    except Exception as exc:
        return None, None, None, f"bundled C:\\manga-code route failed: {exc}"

    reason = (
        "bundled C:\\manga-code DBNet->NMS->mask_refinement->LAMA Large "
        f"device={stats.get('device')}, force_torch={stats.get('force_torch')}, "
        f"textlines={stats.get('detected_textlines')}->{stats.get('nms_textlines')}, "
        f"regions={stats.get('text_regions')}, "
        f"raw_px={stats.get('raw_mask_px')}, refined_px={stats.get('refined_mask_px')}, "
        f"size={stats.get('inpainting_size')}, precision={stats.get('precision')}, "
        f"pydensecrf={stats.get('pydensecrf')}"
    )
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR), refined_mask, raw_mask, reason


def run_cmanga_dbnet_lama_large(
    image_bgr: np.ndarray,
    *,
    device: Any,
    inpainting_size: int,
    precision: str,
    verbose: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
    """
    Run the transplanted C:\\manga DBNet -> mask_refinement -> LAMA Large flow.

    The normal path is fully in-process and uses the bundled hgmzhn runtime.
    A real C:\\manga subprocess is only a developer fallback when explicitly
    enabled with MANGATRANSLATOR_ALLOW_CMANGA_FALLBACK=1.
    """
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] < 3:
        return None, None, None, "C:\\manga LAMA skipped: source image is not BGR/RGB"

    local_result_bgr, local_refined, local_raw, local_reason = (
        _run_bundled_cmanga_exact_lama(
            image,
            device=device,
            inpainting_size=inpainting_size,
            precision=precision,
            verbose=verbose,
        )
    )
    if local_result_bgr is not None and local_refined is not None:
        return local_result_bgr, local_refined, local_raw, local_reason

    allow_external_fallback = str(
        os.environ.get("MANGATRANSLATOR_ALLOW_CMANGA_FALLBACK", "")
    ).strip().lower() in {"1", "true", "yes", "on"}
    if not allow_external_fallback:
        return None, None, None, local_reason

    python_path, root_path, runtime_reason = _find_cmanga_compat_runtime()
    if python_path is None or root_path is None:
        return None, None, None, f"{local_reason}; {runtime_reason}"

    size = max(256, min(4096, int(inpainting_size)))
    precision_name = str(precision or "fp32").lower()
    if precision_name not in {"bf16", "fp16", "fp32"}:
        precision_name = "fp32"
    requested_device = _normalize_lama_device(device)

    timeout = int(
        os.environ.get(
            "MANGATRANSLATOR_CMANGA_TIMEOUT",
            str(CMANGA_COMPAT_TIMEOUT_SECONDS),
        )
        or CMANGA_COMPAT_TIMEOUT_SECONDS
    )
    timeout = max(60, timeout)

    script = r'''
import asyncio
import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
input_path = Path(sys.argv[2])
out_image_path = Path(sys.argv[3])
out_raw_mask_path = Path(sys.argv[4])
out_refined_mask_path = Path(sys.argv[5])
requested_device = sys.argv[6]
inpainting_size = int(sys.argv[7])
precision_name = sys.argv[8]
verbose = sys.argv[9] == "1"

sys.path.insert(0, str(root))

from manga_translator.config import Config, Detector, Inpainter, InpaintPrecision
from manga_translator.detection import dispatch as dispatch_detection
from manga_translator.inpainting import dispatch as dispatch_inpainting
from manga_translator.mask_refinement import dispatch as dispatch_mask_refinement
from manga_translator.textline_merge import dispatch as dispatch_textline_merge


def _normalize_device(device_name: str) -> str:
    requested = str(device_name or "cpu")
    if requested.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return requested
        except Exception:
            pass
        return "cpu"
    if requested == "mps":
        return "mps"
    return "cpu"


def _apply_cmanga_detection_nms(textlines):
    if not textlines:
        return []
    try:
        from shapely.geometry import Polygon

        def calculate_iou(box_1, box_2):
            poly_1 = Polygon(box_1.pts)
            poly_2 = Polygon(box_2.pts)
            if not poly_1.is_valid or not poly_2.is_valid:
                return 0.0
            intersection_area = poly_1.intersection(poly_2).area
            union_area = poly_1.union(poly_2).area
            if union_area == 0:
                return 0.0
            return intersection_area / union_area

        pending = list(textlines)
        pending.sort(key=lambda x: x.prob, reverse=True)
        kept = []
        while pending:
            current_box = pending.pop(0)
            kept.append(current_box)
            remaining = []
            for box in pending:
                if calculate_iou(current_box, box) < 0.9:
                    remaining.append(box)
            pending = remaining
        return kept
    except Exception:
        return list(textlines)


async def main():
    config = Config()
    config.detector.detector = Detector.default
    config.detector.use_yolo_obb = False
    config.inpainter.inpainter = Inpainter.lama_large
    config.inpainter.inpainting_size = inpainting_size
    config.inpainter.inpainting_precision = InpaintPrecision(precision_name)

    run_device = _normalize_device(requested_device)
    config.inpainter.force_use_torch_inpainting = (
        run_device.startswith("cuda") or run_device == "mps"
    )

    image_rgb = np.asarray(Image.open(input_path).convert("RGB"))
    textlines, raw_mask, _debug = await dispatch_detection(
        config.detector.detector,
        image_rgb,
        config.detector.detection_size,
        config.detector.text_threshold,
        config.detector.box_threshold,
        config.detector.unclip_ratio,
        run_device,
        verbose,
        False,
        config.detector.yolo_obb_conf,
        config.detector.yolo_obb_overlap_threshold,
        config.detector.min_box_area_ratio,
        None,
    )
    detected_count = len(textlines or [])
    textlines = _apply_cmanga_detection_nms(textlines or [])
    nms_count = len(textlines)

    forward_textlines = []
    other_textlines = []
    for txtln in textlines:
        det_label = getattr(txtln, "det_label", None) or getattr(txtln, "yolo_label", None)
        if isinstance(det_label, str) and det_label.strip().lower() == "other":
            other_textlines.append(txtln)
        else:
            forward_textlines.append(txtln)

    text_regions = await dispatch_textline_merge(
        forward_textlines,
        image_rgb.shape[1],
        image_rgb.shape[0],
        config,
        verbose=verbose,
        model_assisted_other_textlines=(
            other_textlines
            if bool(getattr(config.ocr, "merge_special_require_full_wrap", True))
            else None
        ),
    )

    refined_mask = await dispatch_mask_refinement(
        text_regions,
        image_rgb,
        raw_mask,
        method="fit_text",
        dilation_offset=config.mask_dilation_offset,
        verbose=verbose,
        kernel_size=config.kernel_size,
        use_model_bubble_repair_intersection=False,
        limit_mask_dilation_to_bubble_mask=False,
        debug_path_fn=None,
    )

    inpainted_rgb = await dispatch_inpainting(
        Inpainter.lama_large,
        image_rgb,
        refined_mask,
        config.inpainter,
        config.inpainter.inpainting_size,
        run_device,
        verbose,
    )

    raw_mask_u8 = np.asarray(raw_mask)
    if raw_mask_u8.ndim == 3:
        raw_mask_u8 = raw_mask_u8[..., 0]
    if raw_mask_u8.dtype != np.uint8:
        raw_mask_float = raw_mask_u8.astype(np.float32)
        if raw_mask_float.size and float(np.nanmax(raw_mask_float)) <= 1.0:
            raw_mask_float *= 255.0
        raw_mask_u8 = np.clip(raw_mask_float, 0, 255).astype(np.uint8)

    refined_mask_u8 = np.where(np.asarray(refined_mask) > 0, 255, 0).astype(np.uint8)
    Image.fromarray(np.asarray(inpainted_rgb, dtype=np.uint8)).save(out_image_path)
    Image.fromarray(raw_mask_u8).save(out_raw_mask_path)
    Image.fromarray(refined_mask_u8).save(out_refined_mask_path)
    return {
        "ok": True,
        "device": run_device,
        "force_torch": bool(config.inpainter.force_use_torch_inpainting),
        "detected_textlines": detected_count,
        "nms_textlines": nms_count,
        "text_regions": len(text_regions or []),
        "raw_mask_px": int(np.count_nonzero(raw_mask_u8)),
        "refined_mask_px": int(np.count_nonzero(refined_mask_u8)),
        "inpainting_size": int(config.inpainter.inpainting_size),
        "precision": precision_name,
    }


try:
    payload = asyncio.run(main())
    print("CMANGA_RESULT_JSON:" + json.dumps(payload, ensure_ascii=True))
except Exception as exc:
    payload = {
        "ok": False,
        "error": str(exc),
        "traceback": traceback.format_exc(limit=12),
    }
    print("CMANGA_RESULT_JSON:" + json.dumps(payload, ensure_ascii=True))
    sys.exit(2)
'''

    with tempfile.TemporaryDirectory(prefix="cmanga_lama_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "input.png"
        out_image_path = tmp_path / "inpainted.png"
        out_raw_mask_path = tmp_path / "raw_mask.png"
        out_refined_mask_path = tmp_path / "refined_mask.png"
        image_rgb = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB)
        Image.fromarray(image_rgb).save(input_path)

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = (
            str(root_path)
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )

        try:
            completed = subprocess.run(
                [
                    str(python_path),
                    "-c",
                    script,
                    str(root_path),
                    str(input_path),
                    str(out_image_path),
                    str(out_raw_mask_path),
                    str(out_refined_mask_path),
                    requested_device,
                    str(size),
                    precision_name,
                    "1" if verbose else "0",
                ],
                cwd=str(root_path),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return (
                None,
                None,
                None,
                f"C:\\manga compatible LAMA timed out after {timeout}s",
            )
        except Exception as exc:
            return None, None, None, f"C:\\manga compatible LAMA failed: {exc}"

        marker = "CMANGA_RESULT_JSON:"
        payload = None
        for line in reversed((completed.stdout or "").splitlines()):
            if line.startswith(marker):
                try:
                    payload = json.loads(line[len(marker) :])
                except json.JSONDecodeError:
                    payload = None
                break
        if completed.returncode != 0 or not payload or not payload.get("ok"):
            stdout_tail = (completed.stdout or "")[-1000:]
            stderr_tail = (completed.stderr or "")[-1000:]
            error = (payload or {}).get("error", "").strip()
            trace = (payload or {}).get("traceback", "").strip()
            detail = error or trace or stderr_tail or stdout_tail or "unknown error"
            return (
                None,
                None,
                None,
                "C:\\manga compatible LAMA subprocess failed: "
                f"{detail[:1200]}",
            )
        if (
            not out_image_path.is_file()
            or not out_refined_mask_path.is_file()
            or not out_raw_mask_path.is_file()
        ):
            return None, None, None, "C:\\manga compatible LAMA produced no output"

        inpainted_rgb = np.asarray(Image.open(out_image_path).convert("RGB"))
        raw_mask = np.asarray(Image.open(out_raw_mask_path).convert("L"))
        refined_mask = np.asarray(Image.open(out_refined_mask_path).convert("L"))
        if inpainted_rgb.shape[:2] != image.shape[:2]:
            return None, None, None, "C:\\manga compatible LAMA output shape mismatch"
        reason = (
            "C:\\manga DBNet->NMS->mask_refinement->LAMA Large "
            f"device={payload.get('device')}, force_torch={payload.get('force_torch')}, "
            f"textlines={payload.get('detected_textlines')}->{payload.get('nms_textlines')}, "
            f"regions={payload.get('text_regions')}, "
            f"raw_px={payload.get('raw_mask_px')}, refined_px={payload.get('refined_mask_px')}, "
            f"size={payload.get('inpainting_size')}, precision={payload.get('precision')}"
        )
        return (
            cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2BGR),
            refined_mask,
            raw_mask,
            reason,
        )


def build_lama_text_seed_mask(
    image_gray: np.ndarray,
    bubble_mask: np.ndarray,
    text_boxes: list | tuple | None,
    *,
    text_is_dark: bool,
    protect_background_artwork: bool = False,
) -> np.ndarray:
    """Extract text strokes while excluding bubble outlines and crossing artwork."""
    gray = np.asarray(image_gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = np.asarray(gray, dtype=np.uint8)

    bubble = np.where(np.asarray(bubble_mask) > 0, 255, 0).astype(np.uint8)
    if bubble.ndim == 3:
        bubble = bubble[..., 0]
    if gray.shape != bubble.shape:
        raise ValueError("Image and bubble mask must have the same dimensions.")

    safe_bubble = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    if not np.any(safe_bubble):
        safe_bubble = bubble

    bubble_area = max(1, int(np.count_nonzero(safe_bubble)))
    bubble_x, bubble_y, bubble_w, bubble_h = cv2.boundingRect(
        (safe_bubble > 0).astype(np.uint8)
    )
    normalized_boxes: list[tuple[int, int, int, int]] = []
    for box in text_boxes or []:
        try:
            x0, y0, x1, y1 = [int(round(float(value))) for value in box[:4]]
        except (TypeError, ValueError):
            continue
        x0 = max(0, min(gray.shape[1] - 1, x0))
        y0 = max(0, min(gray.shape[0] - 1, y0))
        x1 = max(x0 + 1, min(gray.shape[1], x1))
        y1 = max(y0 + 1, min(gray.shape[0], y1))
        box_area = max(1, (x1 - x0) * (y1 - y0))
        inside_area = int(np.count_nonzero(safe_bubble[y0:y1, x0:x1]))
        inside_ratio = inside_area / float(box_area)
        if inside_ratio < 0.25:
            continue
        if box_area > bubble_area * 2.0:
            continue
        if box_area > bubble_area * 1.25 and inside_ratio < 0.50:
            continue
        center_x = min(gray.shape[1] - 1, max(0, (x0 + x1) // 2))
        center_y = min(gray.shape[0] - 1, max(0, (y0 + y1) // 2))
        if (
            safe_bubble[center_y, center_x] == 0
            and inside_ratio < 0.65
        ):
            continue
        normalized_boxes.append((x0, y0, x1, y1))

    detector_guided = bool(normalized_boxes)
    if not normalized_boxes and bubble_w > 0 and bubble_h > 0:
        normalized_boxes.append(
            (bubble_x, bubble_y, bubble_x + bubble_w, bubble_y + bubble_h)
        )

    candidate = np.zeros_like(gray, dtype=np.uint8)
    for x0, y0, x1, y1 in normalized_boxes:
        roi_gray = gray[y0:y1, x0:x1]
        roi_safe = safe_bubble[y0:y1, x0:x1]
        sample_values = roi_gray[roi_safe > 0]
        if sample_values.size < 16:
            continue

        threshold, _ = cv2.threshold(
            sample_values,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        median = float(np.median(sample_values))
        if text_is_dark:
            ink_limit = min(float(threshold), median - 18.0, 210.0)
            roi_candidate = roi_gray <= max(8.0, ink_limit)
        else:
            ink_limit = max(float(threshold), median + 18.0, 200.0)
            roi_candidate = roi_gray >= min(247.0, ink_limit)

        roi_out = candidate[y0:y1, x0:x1]
        roi_out[(roi_candidate) & (roi_safe > 0)] = 255

    if not np.any(candidate):
        return candidate

    # A fixed short kernel mistakes wide Japanese/Korean glyph strokes for
    # crossing artwork on small bubbles. Only remove lines that span most of
    # the trusted detector box (or a substantial part of the bubble).
    widest_text_box = max(
        (x1 - x0 for x0, _y0, x1, _y1 in normalized_boxes),
        default=0,
    )
    horizontal_size = max(
        15,
        int(round(max(1, bubble_w) * 0.18)),
        int(round(max(1, widest_text_box) * 0.65)),
    )
    horizontal_lines = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        np.ones((1, horizontal_size), dtype=np.uint8),
    )
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(horizontal_lines))

    boundary_band = cv2.subtract(
        safe_bubble,
        cv2.erode(
            safe_bubble,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        ),
    )
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate,
        connectivity=8,
    )
    kept = np.zeros_like(candidate)
    max_component_area = max(96, int(bubble_area * 0.18))
    for label_id in range(1, label_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        width = int(stats[label_id, cv2.CC_STAT_WIDTH])
        height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > max_component_area:
            continue
        if max(width, height) / float(max(1, min(width, height))) > 12.0:
            continue
        component = labels == label_id
        if (
            not detector_guided
            and np.any(boundary_band[component] > 0)
            and max(width, height) > 8
        ):
            continue
        kept[component] = 255

    if protect_background_artwork and detector_guided and np.any(kept):
        kept_count, kept_labels, kept_stats, _ = cv2.connectedComponentsWithStats(
            kept,
            connectivity=8,
        )
        components = []
        for label_id in range(1, kept_count):
            area = int(kept_stats[label_id, cv2.CC_STAT_AREA])
            width = int(kept_stats[label_id, cv2.CC_STAT_WIDTH])
            height = int(kept_stats[label_id, cv2.CC_STAT_HEIGHT])
            components.append((area, width, height, label_id))

        components.sort(reverse=True)
        if len(components) >= 2:
            largest_area, largest_width, largest_height, largest_id = components[0]
            second_area = max(1, components[1][0])
            largest_bbox_area = largest_width * largest_height
            dominant_artwork = (
                largest_area >= max(512, int(bubble_area * 0.06))
                and largest_bbox_area >= int(bubble_area * 0.10)
                and largest_area >= second_area * 4
            )
            if dominant_artwork:
                kept[kept_labels == largest_id] = 0

    return cv2.bitwise_and(kept, safe_bubble)


def build_lama_contrast_outline_seed(
    image_gray: np.ndarray,
    bubble_mask: np.ndarray,
    text_seed: np.ndarray,
    *,
    text_is_dark: bool,
    padding: int = 4,
) -> np.ndarray:
    """Keep a contrasting text outline only next to trusted text strokes."""
    gray = np.asarray(image_gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = np.asarray(gray, dtype=np.uint8)
    bubble = np.where(np.asarray(bubble_mask) > 0, 255, 0).astype(np.uint8)
    seed = np.where(np.asarray(text_seed) > 0, 255, 0).astype(np.uint8)
    if bubble.ndim == 3:
        bubble = bubble[..., 0]
    if seed.ndim == 3:
        seed = seed[..., 0]
    if gray.shape != bubble.shape or gray.shape != seed.shape:
        raise ValueError("Image, bubble, and text seed masks must match.")
    if not np.any(seed):
        return np.zeros_like(gray)

    radius = max(1, min(12, int(padding)))
    nearby = cv2.dilate(
        seed,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (radius * 2 + 1, radius * 2 + 1),
        ),
        iterations=1,
    )
    safe_bubble = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    if not np.any(safe_bubble):
        safe_bubble = bubble

    if text_is_dark:
        contrast = np.where(gray >= 242, 255, 0).astype(np.uint8)
    else:
        contrast = np.where(gray <= 24, 255, 0).astype(np.uint8)
    return cv2.bitwise_and(contrast, cv2.bitwise_and(nearby, safe_bubble))


def _ensure_hgmzhn_runtime() -> None:
    if not _HGMZHN_RUNTIME.is_dir():
        raise RuntimeError(
            "LAMA Large runtime is missing. Reinstall the advanced editor files."
        )
    runtime = str(_HGMZHN_RUNTIME)
    if runtime not in sys.path:
        sys.path.insert(0, runtime)


def _run_async(coro: Any) -> Any:
    """Run an async hgmzhn inference call from a synchronous pipeline worker."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: list[Any] = []
    error: list[BaseException] = []

    def runner() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as exc:
            error.append(exc)

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]


def run_lama_large(
    image: Image.Image,
    mask: np.ndarray,
    *,
    device: Any,
    inpainting_size: int,
    precision: str,
    verbose: bool = False,
) -> Image.Image:
    """Run hgmzhn LAMA Large with a CUDA attempt and a CPU ONNX fallback."""
    _ensure_hgmzhn_runtime()
    from manga_translator.config import Inpainter, InpainterConfig, InpaintPrecision
    from manga_translator.inpainting import dispatch, prepare, unload

    image_rgb = image.convert("RGB")
    mask_u8 = np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8)
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]
    if not np.any(mask_u8):
        return image.copy()

    size = max(256, min(4096, int(inpainting_size)))
    precision_name = str(precision or "fp32").lower()
    if precision_name not in {"bf16", "fp16", "fp32"}:
        precision_name = "fp32"
    precision_value = InpaintPrecision(precision_name)

    requested_device = _normalize_lama_device(device)

    async def infer(run_device: str) -> np.ndarray:
        force_torch = run_device.startswith("cuda") or run_device == "mps"
        config = InpainterConfig(
            inpainter=Inpainter.lama_large,
            inpainting_size=size,
            inpainting_precision=precision_value,
            force_use_torch_inpainting=force_torch,
        )
        try:
            await prepare(
                Inpainter.lama_large,
                device=run_device,
                force_torch=force_torch,
            )
            return await dispatch(
                inpainter_key=Inpainter.lama_large,
                image=np.asarray(image_rgb),
                mask=mask_u8,
                config=config,
                inpainting_size=size,
                device=run_device,
                verbose=verbose,
            )
        finally:
            await unload(Inpainter.lama_large)

    with _LAMA_RUNTIME_LOCK:
        try:
            result = _run_async(infer(requested_device))
        except Exception as first_error:
            if requested_device == "cpu":
                raise RuntimeError(f"LAMA Large failed: {first_error}") from first_error
            log_message(
                "LAMA Large GPU processing failed; retrying with CPU ONNX: "
                f"{first_error}",
                always_print=True,
            )
            result = _run_async(infer("cpu"))

    return Image.fromarray(np.asarray(result, dtype=np.uint8), mode="RGB")
