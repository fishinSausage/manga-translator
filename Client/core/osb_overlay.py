"""Opt-in outside-bubble overlays that retain the original OSB pixels."""
import base64
import copy
from io import BytesIO
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from utils.exceptions import RenderingError

def clipped_box(values, size, *, normalized=False):
    try:
        if len(values) != 4:
            return None
        coords = [float(value) for value in values]
        if not all(math.isfinite(value) for value in coords):
            return None
        if normalized:
            coords = [value * size[index % 2] / 1000 for index, value in enumerate(coords)]
        x0, y0, x1, y1 = [round(value) for value in coords]
        x0, x1 = max(0, min(size[0], x0)), max(0, min(size[0], x1))
        y0, y1 = max(0, min(size[1], y0)), max(0, min(size[1], y1))
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def box_overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return intersection / area


def prepare_overlay_outside_text(image, config, image_path, bubbles, text_free_boxes, injected, options, verbose=False):
    from core.image.ocr_detection import OutsideTextDetector
    bubbles = bubbles if bubbles is not None else []
    options.check_cancel()
    if options.detections is not None:
        detections = list(options.detections)
    else:
        detector = OutsideTextDetector(device=config.device, hf_token=config.outside_text.huggingface_token)
        detections = detector.detect_outside_text(str(image_path), image_override=image,
            yolo_model_path=config.yolo_model_path, confidence=min(config.outside_text.osb_confidence, .25),
            conjoined_confidence=config.detection.conjoined_confidence, existing_bubbles=bubbles,
            text_free_boxes=text_free_boxes, bubble_detector_model=config.detection.bubble_detector_model,
            strict=options.strict, verbose=verbose)
    options.check_cancel()
    regions = []
    for box, confidence in detections:
        box = clipped_box(box, image.size)
        if box and not any(max(box_overlap(box, item["bbox"]), box_overlap(item["bbox"], box)) >= .7 for item in regions):
            regions.append(dict(bbox=box, confidence=float(confidence)))
    for item in injected or []:
        box = clipped_box(item.get("original_bbox") or item.get("bbox"), image.size)
        if box and not any(box_overlap(box, region["bbox"]) >= .7 for region in regions):
            regions.append(dict(bbox=box, confidence=float(item.get("confidence", .5))))
    return image, make_overlay_items(image, config.translation, regions)


def make_overlay_items(image, translation_config, regions):
    """Prepare local crops without making an LLM request."""
    data = []
    for region in regions:
        box = clipped_box(region.get("bbox"), image.size)
        if not box or any(box_overlap(box, existing["bbox"]) >= .85 for existing in data):
            continue
        crop = image.crop(box).convert("RGB")
        pixels = np.asarray(crop)
        dark_background = bool(np.median(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)) < 128)
        minimum = translation_config.osb_min_side_pixels
        if min(crop.size) < minimum:
            factor = min(4., minimum / max(1, min(crop.size)))
            crop = crop.resize((round(crop.width * factor), round(crop.height * factor)), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        crop.save(buffer, format="PNG")
        try:
            rotation = float(region.get("rotation_deg", 0))
        except (TypeError, ValueError):
            rotation = 0.
        rotation = max(-45., min(45., rotation)) if math.isfinite(rotation) else 0.
        data.append(dict(bbox=box, original_bbox=box, render_bbox=box, is_outside_text=True,
            confidence=region.get("confidence", 1.), image_b64=base64.b64encode(buffer.getvalue()).decode("ascii"),
            mime_type="image/png", is_dark_text=dark_background, rotation_deg=rotation,
            aspect_ratio=(box[2]-box[0]) / max(1, box[3]-box[1]),
            overlay_orientation=region.get("orientation"), overlay_original=True,
            overlay_recovered=bool(region.get("overlay_recovered")), original_crop_pil=image.crop(box)))
    return data


# Like OSB_TALL_COLUMN_ASPECT_RATIO in core/pipeline.py: columns at least this many
# times taller than wide stay vertical, whatever orientation the model reported,
# because horizontal lines a few characters wide shrink the text to unreadable sizes.
TALL_COLUMN_ASPECT_RATIO = 3.0


def overlay_is_vertical(orientation, box):
    width, height = box[2] - box[0], box[3] - box[1]
    if height >= width * TALL_COLUMN_ASPECT_RATIO:
        return True
    if orientation in {"horizontal", "vertical"}:
        return orientation == "vertical"
    return height >= width * 1.5


# A caption on a plain background gets a patch of that background under its
# translation, so the original lettering does not show through. Sound effects and
# text over artwork keep the original pixels: a patch there would hide the art.
SFX_TAGS = {"SFX", "SFXI", "SFXS"}
BACKING_PAD_PX = 2
BACKING_RING_PX = 4
BACKING_TOLERANCE = 40
BACKING_UNIFORM_SHARE = .8


def _ring_lines(region, inner):
    """Lines of pixels parallel to each side of the patch, in the ring around it."""
    x0, y0, x1, y1 = inner
    lines = [region[y0:y1, column] for column in range(x0)]
    lines += [region[y0:y1, column] for column in range(x1, region.shape[1])]
    lines += [region[row, :] for row in range(y0)]
    lines += [region[row, :] for row in range(y1, region.shape[0])]
    return [line for line in lines if len(line)]


def _uniform(luminance, value):
    return np.abs(luminance - value) <= BACKING_TOLERANCE


def overlay_backing(image, box):
    """(patch box, background colour) around a caption on a plain background, else None.

    The ring around the caption must be one colour. Straight lines of another
    colour along a side, such as panel borders and the rules beside a margin
    column, are not background and are left out.
    """
    width, height = image.size
    patch = (max(0, box[0] - BACKING_PAD_PX), max(0, box[1] - BACKING_PAD_PX),
             min(width, box[2] + BACKING_PAD_PX), min(height, box[3] + BACKING_PAD_PX))
    outer = (max(0, patch[0] - BACKING_RING_PX), max(0, patch[1] - BACKING_RING_PX),
             min(width, patch[2] + BACKING_RING_PX), min(height, patch[3] + BACKING_RING_PX))
    region = np.asarray(image.crop(outer).convert("RGB"), dtype=np.float32)
    inner = (patch[0] - outer[0], patch[1] - outer[1], patch[2] - outer[0], patch[3] - outer[1])
    weights = np.array([.299, .587, .114], dtype=np.float32)
    lines = _ring_lines(region, inner)
    if sum(len(line) for line in lines) < 8:
        return None
    # Lettering covers less of a caption box than its background does, so the
    # box's most common tone is the background the ring should match.
    tones = region[inner[1]:inner[3], inner[0]:inner[2]].reshape(-1, 3) @ weights
    counts = np.bincount(np.clip(tones // 32, 0, 7).astype(int), minlength=8)
    common = np.argmax(counts)
    background = np.median(tones[np.clip(tones // 32, 0, 7).astype(int) == common])
    kept = []
    for line in lines:
        luminance = line @ weights
        middle = np.median(luminance)
        if np.mean(_uniform(luminance, middle)) >= .8 and not _uniform(middle, background):
            continue  # A border or rule line, not the background.
        kept.append(line)
    pixels = np.concatenate(kept) if kept else np.empty((0, 3), dtype=np.float32)
    if len(pixels) < 8:
        return None
    plain = _uniform(pixels @ weights, background)
    if np.mean(plain) < BACKING_UNIFORM_SHARE:
        return None
    return patch, tuple(int(round(value)) for value in np.median(pixels[plain], axis=0))


def render_overlay_text(image, text, item, config, *, font_size_scale=1., verbose=False):
    from core.text.text_renderer import render_text_skia
    box = clipped_box(item.get("original_bbox") or item.get("bbox"), image.size)
    if not box:
        return image
    backing = (overlay_backing(image, box)
               if item.get("render_tag") not in SFX_TAGS and image.mode in {"RGB", "RGBA"} else None)
    if backing:
        patch, colour = backing
        image = image.copy()
        ImageDraw.Draw(image).rectangle((patch[0], patch[1], patch[2] - 1, patch[3] - 1), fill=colour)
        # Contrast with the painted background, not the original lettering.
        item["is_dark_text"] = .299 * colour[0] + .587 * colour[1] + .114 * colour[2] < 128
    render_config = copy.copy(config.rendering)
    render_config.min_font_size = max(4, round(config.outside_text.osb_min_font_size * font_size_scale))
    render_config.max_font_size = max(render_config.min_font_size, round(config.outside_text.osb_max_font_size * font_size_scale))
    render_config.padding_pixels = 1.
    render_config.padding_horizontal_pixels = 1.
    render_config.padding_vertical_pixels = 1.
    render_config.outline_width = max(3., min(8., min(box[2]-box[0], box[3]-box[1]) * .08))
    dark = item.get("is_dark_text", False)
    render_config.outline_color_rgb = (0, 0, 0) if dark else (255, 255, 255)
    text_color = (255, 255, 255) if dark else (0, 0, 0)
    vertical = overlay_is_vertical(item.get("overlay_orientation"), box)
    font_dir = config.outside_text.osb_font_dir or config.rendering.font_dir

    def render(target, bounds, settings):
        return render_text_skia(target, text, bounds, font_dir,
            config=settings, text_color_rgb=text_color, rotation_deg=item.get("rotation_deg", 0.),
            vertical_stack=vertical, raise_on_safe_error=True, verbose=verbose)

    fit_retry = False
    outline_width = render_config.outline_width
    try:
        rendered = render(image, box, render_config)
    except RenderingError as error:
        if not str(error).startswith("Layout optimization failed:"):
            raise
        # OSB overlays cannot expand onto surrounding artwork. Relax the font
        # floor locally, and let the existing renderer try the other orientation.
        fit_retry = True
        render_config.min_font_size = 1
        render_config.padding_pixels = 0.
        render_config.padding_horizontal_pixels = 0.
        render_config.padding_vertical_pixels = 0.
        render_config.compare_forced_vertical_layout = True
        render_config.force_compare_vertical_text = True
        try:
            rendered = render(image, box, render_config)
        except RenderingError as retry_error:
            if not str(retry_error).startswith("Layout optimization failed:"):
                raise
            # Very small boxes can be smaller than fixed punctuation metrics.
            # Fit just the outlined glyph layer, never resize the source pixels.
            width, height = box[2] - box[0], box[3] - box[1]
            layer = Image.new("RGBA", (max(64, width), max(64, height)))
            layer_config = copy.copy(render_config)
            layer_config.supersampling_factor = 1
            rendered_layer = render(layer, (0, 0, layer.width, layer.height), layer_config)
            ink_box = rendered_layer.getchannel("A").getbbox()
            if not ink_box:
                raise retry_error
            glyphs = rendered_layer.crop(ink_box)
            fitted = ImageOps.contain(glyphs, (width, height), Image.Resampling.LANCZOS)
            rendered = image.copy()
            rendered.paste(fitted,
                (box[0] + (width - fitted.width) // 2, box[1] + (height - fitted.height) // 2), fitted)
            rendered.info.update(rendered_layer.info)
            glyph_scale = min(fitted.width / glyphs.width, fitted.height / glyphs.height)
            rendered.info["font_size"] = rendered_layer.info["font_size"] * glyph_scale
            rendered.info["render_bbox"] = box
            outline_width *= glyph_scale
    # Bound even rotated glyphs and their outline to the original source location.
    result = image.copy()
    result.paste(rendered.crop(box), box[:2])
    result.info.update(rendered.info)
    item["_editor_render_meta"] = dict(bbox=box, font_size=rendered.info.get("font_size"),
        orientation=rendered.info.get("orientation", "vertical" if vertical else "horizontal"),
        rotation_deg=item.get("rotation_deg", 0.), font_dir=font_dir,
        outline_width=outline_width, overlay_original=True, overlay_fit_retry=fit_retry)
    return result
