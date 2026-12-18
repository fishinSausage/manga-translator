"""Runtime helpers extracted from pipeline_inspector.py; no web interface."""
from __future__ import annotations

import base64

import hashlib

import io

import json

import math

from pathlib import Path

import zipfile

import numpy as np

from PIL import Image, ImageDraw, ImageFont

APP = Path(__file__).resolve().parent

STAGES = [
    ("input", "01 Input", "Image conversion and optional initial upscaling."),
    ("bubble_candidates", "02 Bubble candidates", "Original primary YOLO output, after its confidence threshold and built-in NMS."),
    ("bubble_deduplicated", "03 Bubble duplicates", "Original duplicate and contained-box removal. Red boxes were removed."),
    ("bubble_routing", "04 Bubble routing", "Primary bubbles (blue), secondary bubble boxes (purple), text_free routed to outside text (orange)."),
    ("bubble_verified", "05 Text verification", "AnimeText support (pink) and the resulting bubble boxes (blue). This is detection, not OCR."),
    ("bubble_masks", "06 Bubble masks", "Original segmentation, conjoined splitting, and neighboring-mask clipping. Colored areas are actual masks."),
    ("panels", "07 Panels", "Original panel detector frame rectangles. These are boxes, not traced panel contours."),
    ("speech_edges", "08 Speech-edge text", "Original speech-edge handoff: separated edge text goes to the outside-text path."),
    ("outside_candidates", "09 Text candidates", "Original whole-page AnimeText candidates, including text inside bubbles."),
    ("outside_nested", "10 Nested text", "Original nested-text filtering. Red boxes were removed at this stage."),
    ("outside_filtered", "11 Bubble exclusion", "Original bubble-overlap exclusion and SFX rescue rules. Red boxes were removed."),
    ("outside_split", "12 Outside regions", "Original mixed text_free region splitting. Outside means outside speech bubbles, including page margins."),
    ("outside_bounds", "13 Outside crop bounds", "Original outside-text crop bounds (orange), detection bounds (pink), and render bounds (green), including cleanup refinements."),
    ("panel_order", "14 Panel order", "Original panel reading-order sorter. P numbers identify detector boxes; order numbers show their sequence."),
    ("assignment", "15 Panel assignment", "Original combined bubble/outside-text assignment. The original sorter may attach margin text to a nearby panel."),
    ("reading_order", "16 Reading order", "Original combined reading order. Arrows connect successive regions; U means unassigned."),
    ("crops", "17 OCR-ready crops", "Actual encoded crops passed to the original OCR/translation service, including cleanup-dependent refinements. Page boxes show crop extents."),
    ("inpaint_masks", "18 Inpaint masks", "Detector-defined rectangular replacement masks. SAM/CTD glyph masking is disabled."),
    ("inpaint_paddings", "19 Inpaint paddings", "Outside-text regions supplied to the inpainter. Klein crops include context padding; compositing stays within the replacement mask."),
    ("outside_clean", "20 Outside cleanup", "Actual page after outside-text cleanup and rectangle-mask compositing."),
    ("bubble_clean", "21 Bubble cleanup", "Actual page after original speech-bubble cleaning, colored-bubble inpainting and edge-text cleanup."),
    ("refined_masks", "22 Refined masks", "Original cleaned masks and cleanup-dependent dumbbell splits used to prepare translation crops."),
    ("ocr", "23 OCR", "Source text returned by the configured original OCR method. Boxes show the crops used for OCR, including custom outside-text padding from the last run. One-step mode returns OCR and translation together."),
    ("translation", "24 Translation", "Original translation service results in reading order, including style tags and per-region failures."),
    ("render_layout", "25 Render layout", "Actual final render boxes, font sizes, rotation and orientation recorded by the original renderer."),
    ("rendered", "26 Composited page", "Actual translated page after original layout, rendering retries, source restoration and compositing."),
    ("final_upscale", "27 Final upscale", "Original optional final-image upscaling. When disabled, the composited page passes through unchanged."),
    ("output", "28 Final output", "Final image saved by the original pipeline using its output format and compression settings."),
]

STAGE_MAP = {key: (title, desc) for key, title, desc in STAGES}

COLORS = {"bubble": "#1676d2", "outside": "#d96b00", "text": "#c62885",
          "panel": "#00876a", "secondary": "#7848b2", "removed": "#d5293e"}

PALETTE = ["#00876a", "#2464d2", "#ad4cbd", "#bf6917", "#007e9b", "#bc385a"]

STAGE_LEGENDS = {
    "inpaint_masks": [
        ("text", "Pink: detector-defined replacement pixels"),
        ("panel", "Green: tight crop enclosing all text boxes"),
        ("bubble", "Blue: original AnimeText boxes; mask cannot extend outside them"),
    ],
    "crops": [
        ("bubble", "Blue: speech-bubble crop sent for OCR / translation"),
        ("outside", "Orange: text outside bubbles cropped for OCR / translation"),
    ],
    "outside_bounds": [
        ("outside", "Orange: crop area around text outside bubbles"),
        ("text", "Pink: original detected text bounds"),
        ("panel", "Green: area used to place translated text"),
    ],
}

SAFE_KEYS = {
    "outside_text_flux_klein_prompt",
    "outside_text_flux_group_regions", "outside_text_flux_luminance_correction",
    "outside_text_flux_upscale_small_crops",
    "outside_text_flux_num_inference_steps", "outside_text_seed",
    "outside_text_flux_cpu_offload", "outside_text_flux_low_vram",
    "confidence", "conjoined_confidence", "panel_confidence", "seg_model",
    "bubble_detector_model", "conjoined_detection", "use_panel_sorting",
    "use_osb_text_verification", "inpaint_colored_bubbles", "outside_text_enabled",
    "outside_text_osb_confidence", "reading_direction", "upscale_method",
    "bubble_min_side_pixels", "osb_min_side_pixels", "whiteout_conjoined_bubbles",
    "image_upscale_mode", "image_upscale_factor", "image_upscale_model", "auto_scale",
    "outside_text_bbox_expansion_percent", "outside_text_text_box_proximity_ratio",
    "outside_text_osb_render_expansion_narrow_multiplier",
    "outside_text_osb_render_expansion_tiny_multiplier",
    "outside_text_osb_render_expansion_aspect_ratio_threshold",
    "outside_text_osb_render_expansion_area_ratio_threshold",
    "provider", "model_name", "translation_mode", "ocr_method", "input_language",
    "output_language", "font_pack", "outside_text_inpainting_method",
    "outside_text_enable_page_number_filtering", "use_otsu_threshold",
    "thresholding_value", "output_format", "jpeg_quality", "png_compression",
}

def coords(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return [int(round(float(v))) for v in value]

def box_rows(boxes, kind="bubble", prefix="B"):
    if boxes is None:
        return []
    return [{"bbox": coords(b), "kind": kind, "label": f"{prefix}{i + 1}"}
            for i, b in enumerate(boxes)]

def result_rows(results):
    return [dict(bbox=coords(b), kind="outside", label=f"T{i + 1}", confidence=float(c))
            for i, (b, c) in enumerate(results)]

def item_rows(items, masks=False):
    rows = []
    for i, item in enumerate(items):
        kind = "outside" if item.get("is_outside_text") else "bubble"
        row = {"bbox": coords(item["bbox"]), "kind": kind,
               "label": item.get("inspection_id", f"{'O' if kind == 'outside' else 'B'}{i + 1}")}
        for k in ("panel_id", "confidence", "is_conjoined", "original_bbox", "render_bbox",
                  "bubble_overlap_rescue", "mask_outside_bubble_overlap", "speech_edge_split"):
            if k in item:
                row[k] = item[k]
        if masks and item.get("sam_mask") is not None:
            row["mask"] = np.asarray(item["sam_mask"]).copy()
        rows.append(row)
    return rows

def serializable(value):
    if isinstance(value, np.ndarray):
        if value.size <= 16:
            return value.tolist()
        return {"shape": list(value.shape), "nonzero_pixels": int(np.count_nonzero(value))}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    return value

def font(size=20):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)

def overlay(source, stage, rows, note, arrows=False, include_header=True):
    """Overlay only; underlying pipeline coordinates remain unmodified."""
    page = source.convert("RGBA")
    for row in rows:
        mask = row.get("mask")
        if mask is not None:
            mask = np.asarray(mask).squeeze()
            if mask.shape == (page.height, page.width):
                tint = Image.new("RGBA", page.size, row.get("color", COLORS.get(row["kind"], "#1676d2")))
                tint.putalpha(Image.fromarray((mask > 0).astype(np.uint8) * 65))
                page = Image.alpha_composite(page, tint)
    draw = ImageDraw.Draw(page)
    fnt = font(max(14, round(page.width / 58)))
    width = max(2, round(page.width / 400))
    if arrows:
        centers = [((r["bbox"][0] + r["bbox"][2]) / 2, (r["bbox"][1] + r["bbox"][3]) / 2)
                   for r in rows if r["kind"] != "panel"]
        for a, b in zip(centers, centers[1:]):
            draw.line([a, b], fill="#ab124c", width=width)
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            draw.polygon([b, (b[0] - 15 * math.cos(angle - .5), b[1] - 15 * math.sin(angle - .5)),
                          (b[0] - 15 * math.cos(angle + .5), b[1] - 15 * math.sin(angle + .5))], fill="#ab124c")
    for row in rows:
        x1, y1, x2, y2 = row["bbox"]
        if x2 <= x1 or y2 <= y1:
            continue
        color = row.get("color", COLORS.get(row["kind"], "#1676d2"))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        if row["kind"] == "removed":
            draw.line((x1, y1, x2, y2), fill=color, width=width)
        label = str(row["label"])
        if "confidence" in row:
            label += f" {row['confidence']:.2f}"
        bb = draw.textbbox((0, 0), label, font=fnt)
        tw, th = bb[2] + 7, bb[3] - bb[1] + 7
        tx = max(0, min(x1, page.width - tw))
        ty = max(0, y1 - th)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=color)
        draw.text((tx + 3, ty + 2 - bb[1]), label, fill="white", font=fnt)
    if not include_header:
        return page.convert("RGB")
    legend = STAGE_LEGENDS.get(stage, [])
    header_height = 86 + 24 * len(legend)
    canvas = Image.new("RGB", (max(640, page.width), page.height + header_height), "#f2f5fa")
    canvas.paste(page.convert("RGB"), (0, header_height))
    header = ImageDraw.Draw(canvas)
    header.text((16, 10), STAGE_MAP[stage][0], fill="#162b45", font=font(25))
    # Short wrap keeps status visible even for a small uploaded image.
    text = f"{len([r for r in rows if r['kind'] != 'removed'])} regions | {note}"
    max_chars = max(50, canvas.width // 9)
    import textwrap
    header.text((16, 44), "\n".join(textwrap.wrap(text, max_chars)[:2]), fill="#304a62", font=font(15))
    for i, (kind, label) in enumerate(legend):
        y = 86 + 24 * i
        header.rectangle((16, y + 2, 28, y + 14), outline=COLORS[kind], width=2)
        header.text((36, y), label, fill="#304a62", font=font(15))
    return canvas

class Capture:
    def __init__(self, source, directory):
        self.source = source.copy()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stages = {}
        self.stage_revisions = {}
        self.previous_rows = {}
        self.bubble_crop_boxes = {}
        self.gallery = []
        self.text_tables = {"ocr": [], "translation": []}
        self.counts = (0, 0, 0)
        self.progress = lambda value, desc: None
        self.progress_value = 0
        self.final_path = None
        self.errors = {}
        self.flux_diagnostics = []
        self.flux_masks, self.flux_inputs, self.flux_outputs = [], [], []
        self.outside_without_luminance = None
        self.outside_last_actual = None
        self.outside_raw_patches = []
        self.outside_luminance_active = False

    def add(self, stage, rows=(), note="Complete", arrows=False, status="complete", image=None, plain=False):
        if stage in self.errors:
            status = "error"
            note = f"Original stage failed ({self.errors[stage]}); showing available fallback output"
        rows = list(rows)
        path = self.directory / f"{STAGE_MAP[stage][0][:2]}-{stage}.png"
        page = image if image is not None else self.source
        (page if plain else overlay(page, stage, rows, note, arrows)).save(path)
        metadata = {"stage": stage, "status": status, "note": note, "regions": serializable(rows)}
        self.stages[stage] = {"image": str(path), "data": metadata}
        self.stage_revisions[stage] = self.stage_revisions.get(stage, 0) + 1
        self.previous_rows[stage] = rows

    def capture_crops(self, items, panels, reading_direction):
        from core.image.sorting import sort_panels_by_reading_order
        panels = panels or []
        ordered_panels = sort_panels_by_reading_order(panels, reading_direction) if panels else []
        prows = [dict(bbox=coords(panels[pid]), kind="panel", label=f"{n+1}: P{pid+1}",
                      color=PALETTE[pid % len(PALETTE)]) for n, pid in enumerate(ordered_panels)]
        self.add("panel_order", prows, note=f"{reading_direction.upper()} panel order" if panels else "Global sorting: no panels")
        rows = item_rows(items)
        arows, crop_rows = [], []
        crop_dir = self.directory / "crops"
        crop_dir.mkdir(exist_ok=True)
        self.gallery = []
        for i, (row, item) in enumerate(zip(rows, items)):
            row["label"] = f"{i+1}: {row['label']}"
            pid = item.get("panel_id")
            arows.append(dict(row, label=row["label"] + (f" -> P{pid+1}" if pid is not None else " -> U")))
            if not item.get("image_b64"):
                continue
            with Image.open(io.BytesIO(base64.b64decode(item["image_b64"]))) as crop:
                crop_path = crop_dir / f"{i+1:03d}.png"
                crop.save(crop_path)
                crop_size = list(crop.size)
            self.gallery.append((str(crop_path), f"{row['label']} | {crop_size[0]} x {crop_size[1]}"))
            cb = coords(item.get("crop_bbox") or item["bbox"])
            if not item.get("is_outside_text"):
                cb = self.bubble_crop_boxes.get(tuple(cb), cb)
            crop_rows.append(dict(row, bbox=cb, base_bbox=coords(item["bbox"]), crop_size=crop_size,
                                  crop_file=str(crop_path.relative_to(self.directory))))
        self.add("assignment", prows + arows, note="U = unassigned / global sorting")
        self.add("reading_order", rows, note=f"{len(items)} regions | {reading_direction.upper()}", arrows=True)
        self.add("crops", crop_rows, note="Actual original OCR/translation inputs; crop images below")
        outside = sum(bool(item.get("is_outside_text")) for item in items)
        self.counts = (len(items) - outside, outside, len(crop_rows))

    def capture_text(self, stage, payload):
        from core.pipeline import _is_invalid_translation_text
        items = payload.get("items", [])
        texts = payload.get("texts", [])
        sources = payload.get("source_texts", [])
        rows = item_rows(items)
        failures = 0
        table = []
        for i, row in enumerate(rows):
            if stage == "ocr":
                row["region_bbox"] = list(row["bbox"])
                crop_bbox = items[i].get("crop_bbox")
                if crop_bbox is None and row["kind"] == "bubble":
                    crop_bbox = self.bubble_crop_boxes.get(tuple(row["bbox"]))
                if crop_bbox is not None:
                    row["bbox"] = coords(crop_bbox)
            text = texts[i] if i < len(texts) else ""
            row.update(label=f"{i+1}: {row['label']}", text=text)
            failed = not str(text).strip() or _is_invalid_translation_text(text, payload.get("provider", ""))
            failures += int(failed)
            row["status"] = "error" if failed else "complete"
            if stage == "translation":
                row["source_text"] = sources[i] if i < len(sources) else ""
                table.append([i+1, row["kind"], row["source_text"], text, row["status"]])
            else:
                table.append([i+1, row["kind"], text, row["status"]])
        self.text_tables[stage] = table
        test_mode = payload.get("test_mode", False)
        note = "Original test-mode placeholders; no translation API call" if test_mode else f"{len(rows)} regions; {failures} missing/failed results"
        state = "skipped" if test_mode else "error" if rows and failures == len(rows) else "partial" if failures else "complete"
        self.add(stage, rows, note=note, status=state)

    def event(self, stage, payload):
        self._event(stage, payload)
        if getattr(self, "on_update", None) is not None:
            self.on_update()

    def _event(self, stage, payload):
        if stage == "outside_cleanup_start":
            self.outside_without_luminance = np.asarray(payload["image"].convert("RGB")).copy()
            self.outside_last_actual = self.outside_without_luminance.copy()
            self.outside_raw_patches = []
            self.outside_luminance_active = True
            return
        if stage == "klein_luminance_raw":
            if self.outside_luminance_active:
                self.outside_raw_patches.append((payload["image"].convert("RGB").copy(),
                                                 tuple(payload["bbox"]), np.asarray(payload["alpha"]).copy()))
            return
        if stage == "outside_cleanup_step":
            if self.outside_luminance_active:
                actual = np.asarray(payload["image"].convert("RGB"))
                changed = np.any(actual != self.outside_last_actual, axis=2)
                if payload.get("replacement_mask") is not None:
                    changed |= np.asarray(payload["replacement_mask"], dtype=bool) & payload["mask"]
                self.outside_without_luminance[changed] = actual[changed]
                for raw, (x1, y1, x2, y2), alpha in self.outside_raw_patches:
                    alpha = np.clip(alpha, 0, 1) * payload["mask"][y1:y2, x1:x2]
                    dest = self.outside_without_luminance[y1:y2, x1:x2]
                    # Match the inpainter's float32 -> uint8 blend, but use the
                    # accumulated OFF page and the actual replacement mask.
                    blend = (np.asarray(raw, dtype=np.float32)/255 * alpha[..., None] +
                             dest.astype(np.float32)/255 * (1-alpha[..., None]))
                    selected = alpha > 0
                    dest[selected] = (blend*255).astype(np.uint8)[selected]
                self.outside_raw_patches = []
                self.outside_last_actual = actual.copy()
            return
        if stage in ("flux_input", "flux_output"):
            self.capture_flux(stage, payload)
            return
        if stage == "stage_error":
            key = payload["stage_key"]
            self.errors[key] = payload["error_type"]
            self.add(key, status="error")
            return
        if stage == "bubble_crop":
            self.bubble_crop_boxes[tuple(coords(payload["item"]["bbox"]))] = coords(payload["bbox"])
            return
        if stage == "ordered_crops":
            self.capture_crops(payload["items"], payload["panels"], payload["reading_direction"])
            return
        if stage not in STAGE_MAP:
            return
        self.progress_value = max(self.progress_value, (list(STAGE_MAP).index(stage) + 1) / (len(STAGES) + 1))
        self.progress(self.progress_value, STAGE_MAP[stage][0])
        if stage == "input":
            self.source = payload["image"].copy()
            self.add(stage, note=f"{self.source.width} x {self.source.height} | {self.source.mode}")
            return
        if stage in ("ocr", "translation"):
            if stage == "translation" and "ocr" not in self.stages:
                if payload.get("test_mode"):
                    self.add("ocr", note="Skipped by original test mode", status="skipped")
                else:
                    self.capture_text("ocr", dict(payload, texts=payload.get("source_texts", [])))
            self.capture_text(stage, payload)
            return
        if stage == "inpaint_masks":
            page = payload.get("image", self.source)
            groups = payload.get("groups") or []
            mask = np.zeros((page.height, page.width), dtype=bool)
            rows = []
            for i, group in enumerate(groups):
                mask |= np.asarray(group["combined_mask"], dtype=bool)
                box = group["bbox"]
                rows.append(dict(bbox=coords([box["x"], box["y"], box["x"]+box["width"], box["y"]+box["height"]]),
                                 kind="text", label=f"M{i+1}", mask=group["combined_mask"]))
            mask_path = self.directory / "18-inpaint-mask.png"
            Image.fromarray(mask.astype(np.uint8)*255).save(mask_path)
            self.add(stage, rows, image=page, note=f"{int(mask.sum()):,} rectangle-mask pixels; saved {mask_path.name}")
            return
        if stage == "inpaint_paddings":
            rows = []
            for i, group in enumerate(payload.get("groups") or []):
                box = group.get("bbox") or {}
                x, y = box.get("x", 0), box.get("y", 0)
                rows.append(dict(bbox=coords([x, y, x+box.get("width", 0), y+box.get("height", 0)]),
                                 kind="outside", label=f"M{i+1}",
                                 mask=group.get("combined_mask"), mask_source=group.get("mask_source", "rectangle"),
                                 mask_note=group.get("mask_note", "")))
            self.add(stage, rows, note="Detector-defined replacement masks with inference context padding")
            return
        if stage == "outside_clean" and self.outside_luminance_active:
            self.outside_luminance_active = False
            if stage not in self.errors:
                corrected_path = self.directory / "20-outside_clean-luminance.png"
                payload["image"].save(corrected_path)
                self.add(stage, item_rows(payload.get("items", [])),
                         image=Image.fromarray(self.outside_without_luminance), plain=True,
                         note="Left: without luminance correction. Right: Local boundary color field. Same model outputs and rectangle masks.")
                self.stages[stage]["corrected_image"] = str(corrected_path)
                self.stages[stage]["data"].update(
                    luminance_method="local_boundary_color_field",
                    luminance_target="Detector-defined replacement mask before compositing",
                    without_luminance_file=Path(self.stages[stage]["image"]).name,
                    with_luminance_file=corrected_path.name,
                    comparison="Same raw Klein outputs replayed in order; no extra inference",
                )
                return
        if "image" in payload:
            enabled = payload.get("enabled", True)
            self.add(stage, item_rows(payload.get("items", [])), image=payload["image"], plain=True,
                     status="complete" if enabled else "skipped", note="Complete" if enabled else "Disabled; unchanged page")
            if stage == "output" and payload.get("output_path"):
                self.final_path = str(payload["output_path"])
                # Preview the saved/decoded file, including lossy compression.
                with Image.open(self.final_path) as final:
                    self.add(stage, image=final.copy(), plain=True, note="Saved by the original output writer")
            return
        if "items" in payload:
            rows = item_rows(payload["items"], masks=stage in ("bubble_masks", "refined_masks"))
            if stage == "outside_bounds":
                for i, item in enumerate(payload["items"]):
                    for field, kind in (("original_bbox", "text"), ("render_bbox", "panel")):
                        if item.get(field) is not None:
                            rows.append(dict(bbox=coords(item[field]), kind=kind, label=f"O{i+1} {field}"))
            if stage == "render_layout":
                for i, (row, item) in enumerate(zip(rows, payload["items"])):
                    meta = item.get("_editor_render_meta", {})
                    if meta.get("bbox") is not None:
                        row["bbox"] = coords(meta["bbox"])
                    row["render"] = meta
                    row["label"] = f"{i+1}: {meta.get('font_size', '?')}px"
                    row["status"] = "complete" if meta else "skipped"
            self.add(stage, rows, status="complete" if payload.get("enabled", True) else "skipped")
            return
        rows = result_rows(payload["results"]) if "results" in payload else box_rows(payload.get("boxes"))
        if stage == "panels":
            rows = box_rows(payload.get("boxes"), "panel", "P")
        previous = {"bubble_deduplicated": "bubble_candidates", "outside_nested": "outside_candidates",
                    "outside_filtered": "outside_nested"}.get(stage)
        if previous:
            kept = {tuple(r["bbox"]) for r in rows}
            rows += [dict(r, kind="removed", label="removed") for r in self.previous_rows.get(previous, [])
                     if r["kind"] != "removed" and tuple(r["bbox"]) not in kept]
        if stage == "bubble_routing":
            rows += box_rows(payload.get("secondary_boxes"), "secondary", "S")
            rows += box_rows(payload.get("text_free_boxes"), "outside", "F")
        if stage == "bubble_verified":
            rows += box_rows(payload.get("text_boxes"), "text", "T")
        self.add(stage, rows, status="complete" if payload.get("enabled", True) else "skipped")

    def fill_missing(self, note="Not reached: disabled option or no upstream detections", status="skipped"):
        for key, _, _ in STAGES:
            if key not in self.stages:
                self.add(key, note=note, status=status)

    def capture_flux(self, stage, payload):
        directory = self.directory / "flux"
        directory.mkdir(exist_ok=True)
        if stage == "flux_input":
            number = len(self.flux_diagnostics) + 1
            prefix = f"{number:03d}"
            image_path, mask_path = directory / f"{prefix}-input.png", directory / f"{prefix}-mask.png"
            payload["image"].save(image_path)
            payload["mask"].save(mask_path)
            cached = payload["cached"]
            caption = f"{number}: {payload['model']} | bbox {tuple(payload['bbox'])} | seed {payload['seed']}"
            self.flux_diagnostics.append(dict(
                request_id=payload["request_id"], number=number, model=payload["model"],
                bbox=list(payload["bbox"]), seed=payload["seed"], cache_hit=cached,
                input_size=list(payload["image"].size), mask_size=list(payload["mask"].size),
                input_file=str(image_path.relative_to(self.directory)),
                mask_file=str(mask_path.relative_to(self.directory)), raw_output_file=None,
            ))
            self.flux_masks.append((str(mask_path), caption + " | Final composite mask (white = replace)"))
            self.flux_inputs.append((str(image_path), caption + (" | Cache hit: source crop, no inference" if cached else " | Exact inference input")))
        else:
            record = next((r for r in self.flux_diagnostics if r["request_id"] == payload["request_id"]), None)
            if record is None:
                return
            cached = payload["cached"]
            suffix = "cached-patch" if cached else "raw-output"
            output_path = directory / f"{record['number']:03d}-{suffix}.png"
            payload["image"].save(output_path)
            record["cached_patch_file" if cached else "raw_output_file"] = str(output_path.relative_to(self.directory))
            if not cached:
                self.flux_outputs.append((str(output_path), f"{record['number']}: {record['model']} | Raw output before resize, correction or compositing"))

    def flux_notice(self):
        if not self.flux_diagnostics:
            return "No model inference captured in this run. Flux and LaMa Manga calls appear here; solid fills and OpenCV do not produce model outputs."
        cached = sum(r["cache_hit"] for r in self.flux_diagnostics)
        pending = sum(not r["cache_hit"] and not r["raw_output_file"] for r in self.flux_diagnostics)
        return f"Captured {len(self.flux_outputs)} raw model outputs. {cached} cache hits (no new raw output); {pending} calls without a returned image. Includes outside-text and complex-bubble cleanup; captions identify the selected model."

    def export(self, settings, elapsed, error=None):
        self.fill_missing("Not reached after error" if error else "Skipped: disabled option or no upstream detections",
                          "error" if error else "skipped")
        sources = ["core/image/detection.py", "core/image/ocr_detection.py", "core/pipeline.py",
                   "core/image/inpainting.py", "core/image/luminance.py",
                   "core/outside_text_processor.py", "core/services/translation.py", "core/image/sorting.py"]
        report = {"elapsed_seconds": round(elapsed, 2), "settings": {k: v for k, v in settings.items() if k in SAFE_KEYS},
                  "boundary": "Original translate_and_render pipeline through final saved output. Sequential inpainting/translation scheduling for observation.",
                  "source_sha256": {s: hashlib.sha256((APP / s).read_bytes()).hexdigest() for s in sources},
                  "error": error, "stages": [self.stages[s]["data"] for s, _, _ in STAGES],
                  "flux_diagnostics": self.flux_diagnostics}
        (self.directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = self.directory / "inspection.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for path in self.directory.rglob("*"):
                if path.is_file() and path != archive:
                    z.write(path, path.relative_to(self.directory))
        return str(archive)
