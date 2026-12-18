"""Page-local, thread-safe previews of actual pipeline values."""
import threading
import json

import numpy as np
from PIL import Image
from pipeline_inspector import Capture, STAGE_MAP, overlay, serializable

from .settings import redact


EARLY_STAGES = frozenset(list(STAGE_MAP)[:12])
HIDDEN_STAGES = frozenset(list(STAGE_MAP)[:17])
DETECTION_STAGES = frozenset(("bubble_masks", "panels", "outside_candidates"))
FILTER_STAGES = frozenset(("outside_nested", "outside_filtered"))


def planned_mask_rows(groups, size):
    """Keep each original mask separate, even when a call batches several."""
    rows = []
    width, height = size
    for group_index, group in enumerate(groups, start=1):
        masks = group.get("individual_masks")
        if not isinstance(masks, (list, tuple)) or not masks:
            masks = [group.get("combined_mask")]
        for member_index, mask in enumerate(masks):
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (height, width):
                continue
            ys, xs = np.nonzero(mask)
            if not len(xs):
                continue
            rows.append(dict(bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                kind="text", label=f"M{len(rows) + 1}", mask=mask.copy(),
                planned_group=group_index, member_index=member_index))
    return rows


class NativeCapture(Capture):
    def __init__(self, source, directory, publish, api_key=""):
        self.api_key = api_key
        with Image.open(source) as image:
            super().__init__(image.convert("RGB"), directory)
        self.publish = publish
        self.lock = threading.RLock()
        self.calls = {}
        self.preview_count = 0
        self.context_rows = {}
        self.paste_masks = {}
        self.bubble_repairs = {}
        self.native_entries = {}
        self.cleanup_finished = False

    def publish_stage(self, key, entry):
        self.native_entries[key] = entry
        temporary = self.directory / "native-previews.json.tmp"
        temporary.write_text(json.dumps(self.native_entries, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.directory / "native-previews.json")
        self.publish("stage", key=key, entry=entry)

    def add(self, stage, rows=(), note="Complete", arrows=False, status="complete", image=None, plain=False):
        rows = [{key: redact(value, self.api_key) if isinstance(value, str) else value
                 for key, value in row.items()} for row in rows]
        note = redact(note, self.api_key)
        if stage in HIDDEN_STAGES or stage in {"inpaint_masks", "inpaint_paddings"}:
            # Retain the original filter history without saving twelve separate
            # page previews. The native UI presents two combined overlays.
            status = "error" if stage in self.errors else status
            self.previous_rows[stage] = rows
            self.stages[stage] = dict(image=None, data=dict(stage=stage, status=status,
                                      note=note, regions=serializable(rows)))
            if stage in DETECTION_STAGES and DETECTION_STAGES.issubset(self.previous_rows):
                self.detection_overview()
            if stage in FILTER_STAGES and FILTER_STAGES.issubset(self.previous_rows):
                self.filter_overview()
            if stage == "inpaint_masks":
                self.inpainting_overview()
            return
        super().add(stage, rows, note, arrows, status, image, plain)
        entry = self.stages[stage]
        self.publish_stage(stage, dict(title=STAGE_MAP[stage][0], path=entry["image"],
                     note=entry["data"]["note"], status=entry["data"]["status"],
                     order=(list(STAGE_MAP).index(stage), 0, 0)))

    def overview(self, key, title, rows, note, order, stages):
        revision = self.stage_revisions.get(key, 0) + 1
        path = self.directory / f"{key}-{revision:04d}.png"
        overlay(self.source, key, rows, note, include_header=False).save(path)
        status = "error" if any(stage in self.errors for stage in stages) else "complete"
        if status == "error":
            note += " · Some detection stages failed; showing available results."
        self.stage_revisions[key] = revision
        self.stages[key] = dict(image=str(path), data=dict(stage=key, status=status,
                                note=note, regions=serializable(rows)))
        self.publish_stage(key, dict(title=title, path=str(path), note=note,
                     status=status, order=(order, 0, 0)))

    def detection_overview(self):
        rows = list(self.previous_rows["bubble_masks"])
        rows += list(self.previous_rows["panels"])
        rows += [dict(row, kind="text") for row in self.previous_rows["outside_candidates"]]
        self.overview("detection-overview", "Detection · OSB text boxes, bubble masks and panels",
                      rows, "Pink: OSB text boxes · Blue: bubble masks · Green: panel boxes",
                      1, DETECTION_STAGES)

    def filter_overview(self):
        nested = [dict(row, color="#7848b2", label=f"Nested {index + 1}")
                  for index, row in enumerate(self.previous_rows["outside_nested"])
                  if row["kind"] == "removed"]
        excluded = [dict(row, label=f"Bubble {index + 1}")
                    for index, row in enumerate(self.previous_rows["outside_filtered"])
                    if row["kind"] == "removed"]
        kept = [row for row in self.previous_rows["outside_filtered"] if row["kind"] != "removed"]
        self.overview("filter-overview", "Text filtering · nested text and bubble exclusion",
                      kept + nested + excluded,
                      "Orange: retained text · Purple: removed nested text · Red: bubble exclusion",
                      0, FILTER_STAGES)

    def inpainting_overview(self):
        rows = [dict(row, color="#c62885") for row in self.previous_rows.get("inpaint_masks", [])]
        for call, (bbox, mask) in self.paste_masks.items():
            page_mask = np.zeros((self.source.height, self.source.width), dtype=bool)
            x0, y0, x1, y1 = bbox
            if page_mask[y0:y1, x0:x1].shape == mask.shape:
                page_mask[y0:y1, x0:x1] = mask
                # Tint glyph pixels without adding another crop-sized box.
                rows.append(dict(bbox=(0, 0, 0, 0), kind="text", label=f"Glyph {call}",
                                 color="#ffb300", mask=page_mask))
        rows += list(self.context_rows.values())
        for bbox, mask in self.bubble_repairs.values():
            page_mask = np.zeros((self.source.height, self.source.width), bool)
            x0, y0, x1, y1 = bbox
            page_mask[y0:y1, x0:x1] = mask
            rows.append(dict(bbox=(0, 0, 0, 0), kind="text", label="Bubble repair",
                             color="#25d6d9", mask=page_mask))
        note = "Pink: planned masks · Gold: actual Mode 11 paste mask · Blue: actual model-crop bounds"
        if self.bubble_repairs:
            note += " · Cyan: speech-bubble repair mask"
        if not self.context_rows:
            note += (" · No model input captured" if self.cleanup_finished else
                     " · Waiting for model input" if self.previous_rows.get("inpaint_masks") else
                     " · No planned outside-text masks")
        self.overview("inpainting-overview", "Inpainting · masks and actual context bounds",
                      rows, note, 2, ("inpaint_masks", "inpaint_paddings"))

    def artifact(self, key, image, title, call, index, note=""):
        self.preview_count += 1
        path = self.directory / f"detail-{self.preview_count:04d}.png"
        image.copy().save(path)
        self.publish_stage(key, dict(title=title, path=str(path), note=note,
                     status="complete", order=(18, call, index), presentation="compact", group=f"call-{call}"))

    def event(self, stage, payload):
        with self.lock:
            if stage == "translation_warning":
                self.publish("warning", message=redact(payload.get("message", ""), self.api_key))
                return
            if stage == "api_usage":
                # Never forward request data, headers, or a credential to the UI.
                self.publish("usage", payload={key: payload.get(key) for key in ("response_id", "usage", "model", "service_tier")})
                return
            try:
                if stage == "outside_overlay":
                    rows = [dict(bbox=item["original_bbox"], kind="text",
                                 label=("Recovered " if item.get("overlay_recovered") else "Overlay ") + str(index + 1))
                            for index, item in enumerate(payload.get("items", []))]
                    self.overview("overlay-locations", "Overlay · original text locations", rows,
                                  "Translations overlay these source bounds; no outside text is erased.", 2, [])
                    return
                if stage == "bubble_text_repair":
                    call = len(self.calls) + 1
                    self.calls[f"bubble-repair-{call}"] = call
                    images = payload["images"]
                    self.bubble_repairs[call] = (tuple(payload["bbox"]), np.asarray(images["glyph_mask"]) > 0)
                    self.inpainting_overview()
                    for index, (key, title) in enumerate((("reference", "Source crop"),
                            ("glyph_mask", "Actual repair mask"), ("reconstructed", "Repaired bubble")), start=1):
                        self.artifact(f"call-{call}-bubble-{key}", images[key],
                            f"Speech-bubble repair {call} · {title}", call, index, payload["report"]["policy"])
                    return
                if stage == "inpaint_masks":
                    page = payload.get("image", self.source)
                    groups = payload.get("groups") or []
                    rows = planned_mask_rows(groups, page.size)
                    union = np.zeros((page.height, page.width), dtype=bool)
                    for row in rows:
                        union |= row["mask"]
                    Image.fromarray(union.astype(np.uint8) * 255).save(self.directory / "18-inpaint-mask.png")
                    plan = [{key: row[key] for key in ("bbox", "label", "planned_group", "member_index")} for row in rows]
                    (self.directory / "inpainting-plan.json").write_text(json.dumps(plan), encoding="utf-8")
                    self.add(stage, rows, note="Individual planned masks; shared model context does not merge their rectangles.")
                    return
                if stage in {"flux_input", "flux_output"}:
                    request = payload["request_id"]
                    call = self.calls.setdefault(request, len(self.calls) + 1)
                    if stage == "flux_input":
                        self.context_rows[request] = dict(bbox=list(payload["bbox"]), kind="outside",
                            color="#2c7bdb", label=f"Crop {call}",
                            context_policy=payload.get("context_policy"), panel_bbox=payload.get("panel_bbox"))
                        self.inpainting_overview()
                        self.artifact(f"call-{call}-input", payload["image"], f"Inpainting {call} · exact model input", call, 1)
                    else:
                        self.artifact(f"call-{call}-raw", payload["image"], f"Inpainting {call} · raw model output", call, 2)
                    return
                if stage in {"klein_glyph", "klein_glyph_skipped"}:
                    request = payload.get("request_id", f"skip-{self.preview_count}")
                    call = self.calls.setdefault(request, len(self.calls) + 1)
                    labels = {"reference": "Source crop", "input_glyph": "SAM glyphs", "baseline_mask": "Adaptive glyph mask",
                              "outline_added_mask": "Outline additions", "glyph_mask": "Actual paste mask",
                              "reconstructed": "Corrected inpainting result"}
                    images = payload.get("images", {})
                    for index, (key, label) in enumerate(labels.items(), start=3):
                        if key in images:
                            self.artifact(f"call-{call}-{key}", images[key], f"Mode 11 · {call} · {label}", call, index)
                    # Merge the final glyph/outline mask with actual context
                    # bounds instead of adding a full page for every call.
                    if "glyph_mask" in images:
                        x0, y0, x1, y1 = map(int, payload["bbox"])
                        mask = np.asarray(images["glyph_mask"].convert("L")) > 0
                        self.paste_masks[call] = ((x0, y0, x1, y1), mask.copy())
                        self.inpainting_overview()
                    return
                if stage == "outside_cleanup_step":
                    # Inspector's uncorrected reconstruction is not the native output.
                    return
                if stage == "outside_clean":
                    self.cleanup_finished = True
                    if "inpaint_masks" in self.previous_rows or self.paste_masks or self.context_rows:
                        self.inpainting_overview()
                    self.add(stage, image=payload["image"], plain=True,
                             note=("Overlay mode · original outside text retained; inpainting skipped."
                                   if payload.get("overlay_original") else
                                   "Actual Mode 11 output after outline refinement, background matching and compositing."))
                    return
                super().event(stage, payload)
            except Exception as exc:
                # A failed diagnostic must not turn a translated page into a failure.
                self.publish("preview_error", message=f"Preview unavailable ({type(exc).__name__})")
