"""Adapter to the original batch runner and benchmark Mode 11."""
import copy
import json
from pathlib import Path
import threading
import uuid
import time

from PyQt6.QtCore import QThread, pyqtSignal
from .settings import APP, redact


def build_config(preferences):
    from ui.settings_manager import CONFIG_FILE
    from ui.ui_models import UIConfigState, map_ui_to_backend_config
    from core.llm_defaults import get_provider_sampling_defaults
    from core.validation import autodetect_yolo_model_path
    from osb_benchmark import load_mode_settings, OUTLINE_MODE
    from pipeline_inspector import SAFE_KEYS
    from core.tag_styles import normalize_tag_style_table

    original = {}
    tag_styles = {}
    placeholder_styles = normalize_tag_style_table(None)
    configuration_paths = [APP / "config.public.json"]
    if not (APP / "portable-native.json").is_file():
        configuration_paths.append(CONFIG_FILE)
    for path in configuration_paths:
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            original.update(saved)
            # Untouched UI placeholder rows must not erase the portable preset.
            stored_styles = saved.get("tag_styles", saved.get("tag_style_table"))
            for tag, style in normalize_tag_style_table(stored_styles).items():
                if style != placeholder_styles[tag]:
                    tag_styles[tag] = style
    original["tag_styles"] = tag_styles
    # Benchmark detection settings are separate from translation/render settings.
    inspector = APP / "output/pipeline-inspector/preferences.json"
    if inspector.is_file():
        raw = json.loads(inspector.read_text(encoding="utf-8"))
        for key, value in raw.items():
            if key in SAFE_KEYS and key not in {"provider", "model_name", "font_pack", "input_language", "output_language", "translation_mode", "ocr_method"}:
                original[key] = value
    mode = copy.deepcopy(load_mode_settings(original)[OUTLINE_MODE])
    mode.update(klein_mask_policy="adaptive_glyph_outline_upscaled_v1",
                klein_outline_policy="confirmed_bands_v6", klein_glyph_smoothing="adaptive_background_v1",
                outside_text_seed=1, outside_text_flux_upscale_small_crops=True,
                outside_text_flux_luminance_correction=True, outside_text_flux_group_regions=False)
    original.update(mode)
    original.update(provider="OpenAI", model_name=preferences["model"],
                    reasoning_effort=preferences.get("reasoning_effort", "low"),
                    openai_api_key=preferences["api_key"],
                    input_language=preferences["source_language"], output_language=preferences["target_language"],
                    batch_input_language=preferences["source_language"], batch_output_language=preferences["target_language"],
                    translation_mode="one-step", ocr_method="LLM", parallel_inpaint_translation=True,
                    batch_parallel_requests=1, outside_text_enabled=True,
                    outside_text_inpainting_method="flux_klein_4b", outside_text_flux_num_inference_steps=4,
                    outside_text_flux_cpu_offload=True, outside_text_flux_offload_mode="model",
                    outside_text_flux_low_vram=False,
                    outside_text_osb_confidence=.4, outside_text_enable_page_number_filtering=False,
                    cleaning_only=False, upscaling_only=False, test_mode=False, retry_failed_once=False,
                    image_upscale_mode="off", output_format="png", embed_editor_package=False,
                    save_plain_image_copy=False, verbose=False, enable_web_search=False,
                    enable_code_execution=False)
    original.update(get_provider_sampling_defaults("OpenAI"))
    fonts = {"Korean": "나눔고딕", "Japanese": "Noto Sans JP", "Chinese (Simplified)": "Noto Sans SC",
             "Chinese (Traditional)": "Noto Sans SC", "English": "Komika Hand"}
    font = fonts.get(preferences["target_language"], "Roboto")
    if not (APP / "fonts" / font).is_dir():
        font = "Noto Sans KR" if (APP / "fonts/Noto Sans KR").is_dir() else "Roboto"
    original.update(font_pack=font, batch_font_pack=font, outside_text_osb_font_pack=font)
    state = UIConfigState.from_dict(original)
    config = map_ui_to_backend_config(state, APP / "fonts", None, is_batch=True)
    # UI normalization fills absent tags with 8–16 px / four-character defaults.
    # Only real overrides may replace the normal bubble/outside-text layout.
    config.rendering.tag_styles = {tag: style for tag, style in config.rendering.tag_styles.items()
                                   if tag in tag_styles}
    config.yolo_model_path = str(autodetect_yolo_model_path(APP / "models", config.detection.bubble_detector_model))
    # One page at a time. A batch takes longer than with two pages in flight, but each
    # page sees the finished translations and glossary updates of the pages before it.
    config.parallel_requests = 1
    config.retry_failed_once = False
    config.translation.parallel_inpaint_translation = True
    config.translation.validate_output_language = True
    config.cleaning.repair_remaining_bubble_text = True
    config.cleaning.reject_outlined_glyph_bubbles = True
    config.output.embed_editor_package = False
    config.output.save_plain_image_copy = False
    config.outside_text.overlay_original = preferences.get("overlay_without_inpainting") is True
    if config.outside_text.overlay_original:
        config.outside_text.inpainting_method = "none"
        config.cleaning.inpaint_colored_bubbles = False
        config.cleaning.repair_remaining_bubble_text = False
        config.translation.parallel_inpaint_translation = False
        config.translation.overlay_original = True
        config.translation.send_full_page_context = True
    return config, copy.deepcopy(mode)


class BatchWorker(QThread):
    """Qt bridge; the disposable process owns all models and active API calls."""
    event = pyqtSignal(object)
    completed = pyqtSignal(object)

    def __init__(self, jobs, preferences, parent=None, *, process_target=None, billing_client_factory=None):
        super().__init__(parent)
        from .processor import run_batch_process
        self.jobs = [(job.id, job.input_source) for job in jobs]
        self.workspace_jobs = jobs
        self.requested_at = time.perf_counter()
        self.elapsed_base = 0.
        self.elapsed_incomplete = False
        self.metrics = None
        self.preferences = {key: preferences[key] for key in (
            "api_key", "model", "reasoning_effort", "source_language", "target_language",
            "overlay_without_inpainting") if key in preferences}
        self.admin_key = preferences.get("admin_api_key", "")
        self.billing_client_factory = billing_client_factory
        self.billing = None
        self.stop_event = threading.Event()
        self.aborted_at = None
        self.process = None
        self.process_target = process_target or run_batch_process
        self.directory = APP / "output/native-app/runs" / uuid.uuid4().hex

    def is_cancelled(self):
        return self.stop_event.is_set()

    def cancel(self):
        if not self.stop_event.is_set():
            self.aborted_at = time.perf_counter()
            self.stop_event.set()
            self.stop_billing()
            process = self.process
            if process is not None:
                try:
                    process.terminate()
                except (OSError, ValueError):
                    # The bridge may already have reaped the completed process.
                    pass

    def stop_billing(self):
        if self.billing is not None:
            self.billing.close()

    def specification(self):
        return dict(jobs=self.jobs, preferences=self.preferences, directory=str(self.directory),
                    glossary=getattr(self, "glossary_path", None))

    def prepare_metrics(self):
        from .metrics import RunMetrics
        self.metrics = RunMetrics(self.directory, self.workspace_jobs,
            started=self.requested_at, elapsed_base=self.elapsed_base,
            elapsed_incomplete=self.elapsed_incomplete, api_key=(self.preferences["api_key"], self.admin_key),
            batch_id=getattr(self, "batch_id", None), manga=getattr(self, "manga", None))

    def publish(self, event):
        # Persist independently of the UI event queue, before emitting a Qt signal.
        if self.metrics is not None:
            self.metrics.event(event)
        self.event.emit(event)
        if self.billing is not None:
            self.billing.observe(event)

    def done(self, result):
        result = dict(result)
        result.setdefault("stopped", self.aborted_at if self.is_cancelled() else time.perf_counter())
        if self.metrics is not None:
            self.metrics.finish(result)
        if self.billing is not None:
            if result.get("cancelled"):
                self.billing.close()
            else:
                self.billing.finish()
        self.completed.emit(result)

    def run(self):
        import multiprocessing
        from .process_control import ProcessJob
        receiver = sender = process = process_job = None
        result = None
        try:
            self.prepare_metrics()
            if self.is_cancelled():
                self.done(dict(cancelled=True))
                return
            if self.admin_key:
                from .billing import BillingTracker, AdminCostsClient
                self.publish(dict(kind="billing", message="Reading billing baseline before translation…"))
                self.billing = BillingTracker(self.admin_key, self.preferences["api_key"],
                    self.metrics.billing_snapshot, self.publish,
                    client_factory=self.billing_client_factory or AdminCostsClient)
                self.billing.start()
                while not self.billing.ready.wait(.05):
                    if self.is_cancelled():
                        self.done(dict(cancelled=True))
                        return
                if self.is_cancelled():
                    self.done(dict(cancelled=True))
                    return
            context = multiprocessing.get_context("spawn")
            receiver, sender = context.Pipe(duplex=False)
            start_gate = context.Event()
            process = context.Process(target=self.process_target,
                args=(self.specification(), sender, start_gate), daemon=True)
            process.start()
            self.process = process
            sender.close()
            process_job = ProcessJob(process)
            start_gate.set()
            while result is None and not self.is_cancelled():
                try:
                    if receiver.poll(.05):
                        kind, payload = receiver.recv()
                        if kind == "event":
                            self.publish(payload)
                        elif kind == "completed":
                            result = payload
                    elif not process.is_alive():
                        break
                except (EOFError, OSError):
                    break
            if result is None and not self.is_cancelled():
                result = dict(cancelled=False,
                    error=f"Translation worker exited unexpectedly (code {process.exitcode}).")
        except BaseException as exc:
            result = dict(cancelled=self.is_cancelled(),
                          error=redact(exc, (self.preferences["api_key"], self.admin_key)))
        finally:
            # Never wait for an image, HTTP response, GPU inference, or nested
            # translation thread to finish. The Windows job also stops helpers.
            if process_job is not None:
                process_job.close()
            if process is not None and process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(2.)
                if process.is_alive():
                    process.kill()
                    process.join(1.)
                # Retain events already sent before the process was stopped.
                # A partially written frame raises EOF instead of blocking after exit.
                if self.is_cancelled() and receiver is not None:
                    while True:
                        try:
                            if not receiver.poll():
                                break
                            kind, payload = receiver.recv()
                        except (EOFError, OSError):
                            break
                        if kind == "event":
                            self.publish(payload)
                if not process.is_alive():
                    process.close()
                self.process = None
            if receiver is not None:
                receiver.close()
            if sender is not None:
                sender.close()
        if self.is_cancelled():
            result = dict(cancelled=True)
        self.done(result or dict(cancelled=False))
