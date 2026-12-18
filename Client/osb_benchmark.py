"""Runtime helpers extracted from osb_benchmark.py; no web interface."""
from __future__ import annotations

import json

import re

from pathlib import Path

import threading

APP = Path(__file__).resolve().parent

STORE = APP / "output/osb-benchmark"

MODES = [("current", "1 · Fullpage"), ("repeated", "2 · Repeated cleanup"),
         ("merged", "3 · Panel context"), ("merged_padded", "4 · Merged rectangles · 2× padding"),
         ("merged_retry", "5 · Merged rectangles · Klein retries"),
         ("merged_retry_sam", "6 · Merged rectangles · SAM repair"),
         ("merged_glyph", "7 · Merged rectangles · SAM glyph mask"),
         ("merged_glyph_adaptive", "8 · SAM glyph mask · adaptive background"),
         ("merged_glyph_adaptive_panel", "9 · Adaptive glyph mask · panel context")]

LAMA_VARIANTS = {
    "merged_glyph_adaptive_panel_lama": ("9-1 · Klein → LaMa · 3 px repair", dict(
        lama_repair_halo=3, lama_input_resolution="klein_input", outside_text_flux_luminance_correction=True)),
    "merged_glyph_adaptive_panel_lama_wide": ("9-2 · Klein → LaMa · 8 px repair", dict(
        lama_repair_halo=8, lama_input_resolution="klein_input", outside_text_flux_luminance_correction=True)),
    "merged_glyph_adaptive_panel_lama_native": ("9-3 · Klein → LaMa · native resolution", dict(
        lama_repair_halo=3, lama_input_resolution="native_crop", outside_text_flux_luminance_correction=True)),
    "merged_glyph_adaptive_panel_lama_uncorrected": ("9-4 · Klein → LaMa · lighting off", dict(
        lama_repair_halo=3, lama_input_resolution="klein_input", outside_text_flux_luminance_correction=False)),
}

MODES += [(mode, title) for mode, (title, _) in LAMA_VARIANTS.items()]

UPSCALED_BASE = "merged_rectangle_panel"

UPSCALED_LAMA_VARIANTS = {
    mode.replace("merged_glyph_adaptive_panel", UPSCALED_BASE):
        (title.replace("9-", "10-", 1) + " · upscaled", dict(options))
    for mode, (title, options) in LAMA_VARIANTS.items()
}

UPSCALED_SOURCES = {UPSCALED_BASE: "merged_glyph_adaptive_panel", **{
    mode.replace("merged_glyph_adaptive_panel", UPSCALED_BASE): mode for mode in LAMA_VARIANTS}}

UPSCALED_MODES = tuple(UPSCALED_SOURCES)

MODES += [(UPSCALED_BASE, "10 · Adaptive glyph mask · upscaled panel context")]

MODES += [(mode, title) for mode, (title, _) in UPSCALED_LAMA_VARIANTS.items()]

OUTLINE_MODE = "merged_rectangle_panel_outline"

MODES += [(OUTLINE_MODE, "11 · Adaptive glyph mask · outline heuristic · upscaled panel context")]

PANEL_ADAPTIVE_MODES = ("merged_glyph_adaptive_panel",) + tuple(LAMA_VARIANTS)

PANEL_CONTEXT_MODES = PANEL_ADAPTIVE_MODES + UPSCALED_MODES + (OUTLINE_MODE,)

ADAPTIVE_MODES = ("merged_glyph_adaptive",) + PANEL_CONTEXT_MODES

DONE = {"complete", "stalled"}

JSON_IO_LOCK = threading.RLock()

MODE_SETTING_KEYS = ("outside_text_flux_klein_prompt", "outside_text_flux_group_regions",
                     "outside_text_flux_luminance_correction", "outside_text_flux_upscale_small_crops",
                     "outside_text_seed")

RETRY_DEFAULTS = dict(klein_retry_enabled=True, klein_retry_max_retries=2,
                      klein_retry_brightness_limit=20., klein_retry_color_limit=2.,
                      klein_retry_strip_width=4, klein_retry_gap=2,
                      klein_retry_selection="color_first")

REPAIR_DEFAULTS = dict(klein_repair_enabled=True, klein_repair_sam_threshold=.20,
                       klein_repair_glyph_guard=2)

GLYPH_DEFAULTS = dict(klein_glyph_threshold=.20, klein_glyph_dilation_ratio=.70,
                      klein_glyph_smoothing="texture_preserving_luminance_v3")

ADAPTIVE_DEFAULTS = dict(klein_glyph_threshold=.10, klein_glyph_dilation_ratio=.70,
                        klein_glyph_white_dilation_ratio=4., klein_glyph_dark_min_radius=4,
                        klein_glyph_smoothing="adaptive_background_v1")

LAMA_DEFAULTS = dict(lama_repair_policy="klein_then_lama_large_v1",
                     lama_repair_halo=3, lama_input_resolution="klein_input")

UPSCALED_DEFAULTS = dict(klein_mask_policy="adaptive_glyph_upscaled_v1")

OUTLINE_DEFAULTS = dict(klein_mask_policy="adaptive_glyph_outline_upscaled_v1",
                        klein_outline_policy="confirmed_bands_v6")

def upscaled_settings(source):
    # Keep historical mode IDs so saved comparisons stay addressable. New 10
    # settings use exactly the matching 9 mask/correction/LaMa configuration.
    return {**source, **UPSCALED_DEFAULTS, "outside_text_flux_upscale_small_crops": True}

def default_mode_settings(settings):
    values = {mode: dict(zip(MODE_SETTING_KEYS, [settings.get(MODE_SETTING_KEYS[0], ""),
                    mode in ("current", "repeated"), True, False, 1])) for mode, _ in MODES}
    values["merged_retry"].update(RETRY_DEFAULTS)
    values["merged_retry_sam"].update(RETRY_DEFAULTS)
    values["merged_retry_sam"].update(REPAIR_DEFAULTS)
    values["merged_retry_sam"]["klein_repair_policy"] = "harmonic_background_v1"
    values["merged_glyph"].update(GLYPH_DEFAULTS)
    from core.image.klein_glyph_adaptive import COLOR_PROMPT
    for mode in ADAPTIVE_MODES:
        values[mode].update(ADAPTIVE_DEFAULTS)
        values[mode][MODE_SETTING_KEYS[0]] = COLOR_PROMPT
    for mode, (_, options) in LAMA_VARIANTS.items():
        values[mode].update(LAMA_DEFAULTS)
        values[mode].update(options)
    for mode, source in UPSCALED_SOURCES.items():
        values[mode] = upscaled_settings(values[source])
    values[OUTLINE_MODE] = {**values[UPSCALED_BASE], **OUTLINE_DEFAULTS}
    return values

def load_mode_settings(settings):
    """Remember edits separately from immutable benchmark run snapshots."""
    values = default_mode_settings(settings)
    file = STORE / "mode-settings.json"
    if file.is_file():
        try:
            saved = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
    else:
        choices = run_choices()
        saved = read_run(choices[0][1]).get("mode_settings", {}) if choices else {}
    if isinstance(saved, dict):
        for mode, defaults in values.items():
            overrides = saved.get(mode, {})
            if isinstance(overrides, dict):
                defaults.update({key:value for key,value in overrides.items() if key in defaults})
        if "merged_glyph_adaptive_panel" not in saved:
            values["merged_glyph_adaptive_panel"] = dict(values["merged_glyph_adaptive"])
        for mode, (_, options) in LAMA_VARIANTS.items():
            if mode not in saved:
                values[mode] = dict(values["merged_glyph_adaptive_panel"])
                values[mode].update(LAMA_DEFAULTS)
                values[mode].update(options)
        for mode, source in UPSCALED_SOURCES.items():
            if (not isinstance(saved.get(mode), dict) or saved[mode].get("klein_mask_policy") !=
                    UPSCALED_DEFAULTS["klein_mask_policy"]):
                values[mode] = upscaled_settings(values[source])
        if (not isinstance(saved.get(OUTLINE_MODE), dict) or
                saved[OUTLINE_MODE].get("klein_outline_policy") != OUTLINE_DEFAULTS["klein_outline_policy"]):
            values[OUTLINE_MODE] = {**values[UPSCALED_BASE], **OUTLINE_DEFAULTS}
    return values

def case_count(run):
    return sum(len(page["modes"]) for page in run["pages"])

def read_run(run_id):
    # Dropdown/API values may never escape the benchmark artifact directory.
    if not run_id or not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}", run_id):
        raise ValueError("Choose a saved benchmark run")
    with JSON_IO_LOCK:
        return json.loads((STORE / run_id / "manifest.json").read_text(encoding="utf-8"))

def run_choices():
    if not STORE.exists():
        return []
    choices = []
    for file in sorted(STORE.glob("*/manifest.json"), reverse=True):
        try:
            with JSON_IO_LOCK:
                run = json.loads(file.read_text(encoding="utf-8"))
            choices.append((f"{run['created_at']} · {run['status']} · {completed_count(run)}/{case_count(run)}", run["id"]))
        except (OSError, ValueError, KeyError):
            continue
    return choices

def completed_count(run):
    return sum(case.get("status") in DONE for page in run["pages"] for case in page["modes"].values())

def make_benchmark_inpainter(config, quality_retry=None, retry_cancel_check=None, quality_repair=None, glyph_settings=None):
    from core.image.inpainting import FluxKleinInpainter, FluxKontextInpainter, LamaMangaInpainter
    options = config.outside_text
    if glyph_settings and glyph_settings.get("lama_repair_policy") and (
            not options.enabled or options.inpainting_method not in ("flux_klein_4b", "flux_klein_9b")):
        raise ValueError("Klein → LaMa modes require enabled Flux Klein 4B or 9B cleanup")
    if not options.enabled or options.inpainting_method in ("none", "opencv"):
        return None
    common = dict(device=config.device, huggingface_token=options.huggingface_token,
                  num_inference_steps=options.flux_num_inference_steps,
                  cpu_offload=options.flux_cpu_offload, low_vram=options.flux_low_vram)
    if options.inpainting_method in ("flux_klein_4b", "flux_klein_9b"):
        if quality_retry is not None or quality_repair is not None:
            common.update(quality_retry=quality_retry, quality_repair=quality_repair,
                          retry_cancel_check=retry_cancel_check)
        constructor = FluxKleinInpainter
        if glyph_settings and glyph_settings.get("klein_mask_policy") == "text_regions_v1":
            from core.image.klein_rectangle import RectangleKleinInpainter
            constructor = RectangleKleinInpainter
            common["retry_cancel_check"] = retry_cancel_check
            if glyph_settings.get("lama_repair_policy") == "klein_then_lama_large_v1":
                from core.image.klein_lama import RectangleKleinLamaInpainter
                constructor = RectangleKleinLamaInpainter
                common.update(lama_repair_halo=glyph_settings.get("lama_repair_halo", 3),
                              lama_input_resolution=glyph_settings.get("lama_input_resolution", "klein_input"))
        elif glyph_settings is not None:
            from core.image.klein_glyph import GlyphKleinInpainter
            constructor = GlyphKleinInpainter
            common.update(glyph_threshold=glyph_settings.get("klein_glyph_threshold", .20),
                          glyph_dilation_ratio=glyph_settings.get("klein_glyph_dilation_ratio", .70),
                          retry_cancel_check=retry_cancel_check)
            if glyph_settings.get("klein_glyph_smoothing") == "adaptive_background_v1":
                from core.image.klein_glyph_adaptive import AdaptiveGlyphKleinInpainter
                constructor = AdaptiveGlyphKleinInpainter
                common.update(white_dilation_ratio=glyph_settings.get("klein_glyph_white_dilation_ratio", 4.),
                              dark_minimum_radius=glyph_settings.get("klein_glyph_dark_min_radius", 4))
                if glyph_settings.get("klein_outline_policy") == OUTLINE_DEFAULTS["klein_outline_policy"]:
                    from core.image.klein_outline import OutlineGlyphKleinInpainter
                    constructor = OutlineGlyphKleinInpainter
                if glyph_settings.get("lama_repair_policy") == "klein_then_lama_large_v1":
                    from core.image.klein_lama import KleinLamaInpainter
                    constructor = KleinLamaInpainter
                    common.update(lama_repair_halo=glyph_settings.get("lama_repair_halo", 3),
                                  lama_input_resolution=glyph_settings.get("lama_input_resolution", "klein_input"))
        return constructor(variant=options.inpainting_method.rsplit("_", 1)[1],
            luminance_correction=options.flux_luminance_correction,
            upscale_small_crops=options.flux_upscale_small_crops,
            prompt=options.flux_klein_prompt, **common)
    if options.inpainting_method == "lama_manga":
        return LamaMangaInpainter(device=config.device)
    if options.inpainting_method == "flux_kontext":
        return FluxKontextInpainter(backend=options.kontext_backend,
            residual_diff_threshold=options.flux_residual_diff_threshold,
            prompt=options.flux_kontext_prompt, **common)
    raise ValueError("Unsupported cleanup method: " + options.inpainting_method)
