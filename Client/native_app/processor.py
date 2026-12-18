"""Native pipeline adapter, executed only inside the disposable batch process."""
from pathlib import Path
import os
import shutil
import threading
import time

from .settings import redact


class BatchProcessor:
    def __init__(self, specification, publish, stop_event=None):
        self.jobs = specification["jobs"]
        self.preferences = specification["preferences"]
        self.directory = Path(specification["directory"])
        self.glossary = specification.get("glossary")
        self.publish = publish
        self.stop_event = stop_event or threading.Event()

    def is_cancelled(self):
        return self.stop_event.is_set()

    def send(self, page_id, kind, **data):
        self.publish(dict(page_id=page_id, kind=kind, **data))

    def run(self):
        try:
            overlay_mode = self.preferences.get("overlay_without_inpainting") is True
            self.publish(dict(kind="notice", message=("Loading overlay mode (no inpainting)…" if overlay_mode
                                                       else "Loading the original pipeline and Mode 11…")))
            from core.batch_hooks import PageHooks
            from core.osb_cleanup import CleanupOptions, CleanupCancelled
            from core.pipeline import batch_translate_images
            from osb_benchmark import make_benchmark_inpainter
            from .engine import build_config
            from .previews import NativeCapture
            config, mode = build_config(self.preferences)
            if self.glossary:
                from core.glossary import attach
                attach(config.translation, self.glossary)
            source_root = self.directory / "sources"
            lookup = {}
            for position, (page_id, source) in enumerate(self.jobs):
                if self.is_cancelled():
                    return dict(cancelled=True)
                source = Path(source)
                target = source_root / f"{position:06d}-{page_id}" / source.name
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                except OSError as exc:
                    self.send(page_id, "finished", status="failed", seconds=0., output=None,
                              error=redact(exc, self.preferences["api_key"]))
                    continue
                lookup[target] = page_id
                self.send(page_id, "staged", source_backup=str(target))

            if not lookup:
                return dict(cancelled=False)

            def check_cancel():
                if self.is_cancelled():
                    raise CleanupCancelled("Batch cancelled")

            def hooks_factory(path):
                page_id = lookup[path]
                recorder = NativeCapture(path, self.directory / "previews" / page_id,
                    lambda kind, **data: self.send(page_id, kind, **data),
                    api_key=self.preferences["api_key"])

                def cleanup():
                    check_cancel()
                    if config.outside_text.overlay_original:
                        return CleanupOptions(translation_data=True, strict=True, cancel_check=check_cancel)
                    inpainter = make_benchmark_inpainter(config, glyph_settings=mode,
                                                         retry_cancel_check=check_cancel)
                    return CleanupOptions(regions="merged_rectangle", translation_data=True,
                        strict=True, cancel_check=check_cancel, inpainter=inpainter,
                        rectangle_expansion=0., panel_aware_regions=True,
                        clip_small_panel_overruns=True)

                def finished(status, seconds, output, error):
                    if status == "complete" and not output.is_file():
                        status, error = "failed", "The pipeline did not save an output image."
                    self.send(page_id, "finished", status=status, seconds=seconds,
                        output=str(output) if status == "complete" else None,
                        error=redact(error, self.preferences["api_key"]) if error else None)

                return PageHooks(observer=recorder.event, cleanup_options_factory=cleanup,
                    on_started=lambda started: self.send(page_id, "started", started=started),
                    on_finished=finished)

            results = batch_translate_images(source_root, config, self.directory / "images",
                preserve_structure=True, cancellation_manager=self, page_hooks_factory=hooks_factory)
            for relative, error in results.get("errors", {}).items():
                page_id = lookup.get(source_root / relative)
                if page_id:
                    self.send(page_id, "batch_error", error=redact(error, self.preferences["api_key"]))
            return dict(cancelled=results.get("cancelled", False))
        except BaseException as exc:
            return dict(cancelled=self.is_cancelled(),
                        error=redact(exc, self.preferences["api_key"]))


def run_batch_process(specification, connection, start_gate):
    os.environ.pop("OPENAI_ADMIN_KEY", None)
    # No models or external helpers can start before the parent owns this process.
    start_gate.wait()
    lock = threading.Lock()

    def publish(event):
        # The two pages and nested translation threads share a framed pipe.
        with lock:
            connection.send(("event", event))

    try:
        result = BatchProcessor(specification, publish).run()
        result.setdefault("stopped", time.perf_counter())
        with lock:
            connection.send(("completed", result))
    finally:
        connection.close()
