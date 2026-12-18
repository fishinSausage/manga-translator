"""Retain single-page cleanup previews from the pipeline's inspection events."""
import tempfile
from pathlib import Path


class InpaintingDiagnostics:
    def __init__(self):
        self.directory = None
        self.bubble_clean = None
        self.inputs = []
        self.outputs = []
        self.masks = []
        self.cached_patches = []
        self.requests = {}
        self.errors = []

    def _save(self, image, name):
        if self.directory is None:
            self.directory = Path(tempfile.mkdtemp(prefix="mangatranslator-inpainting-"))
        path = self.directory / name
        image.save(path)
        return str(path)

    def capture(self, stage, payload):
        # Preview failures must never interrupt the translation itself.
        try:
            if stage == "bubble_clean":
                self.bubble_clean = self._save(payload["image"], "bubble-clean.png")
            elif stage == "flux_input":
                number = len(self.requests) + 1
                caption = (f"{number}: {payload['model']} | bbox {tuple(payload['bbox'])}"
                           f" | seed {payload['seed']}")
                cached = bool(payload.get("cached", False))
                self.requests[payload["request_id"]] = (number, caption, cached)
                path = self._save(payload["image"], f"{number:03d}-input.png")
                self.inputs.append((path, caption + (
                    " | Cache hit: source crop, no inference" if cached
                    else " | Exact inference input")))
                mask = self._save(payload["mask"], f"{number:03d}-mask.png")
                self.masks.append((mask, caption + " | White = replace, black = keep"))
            elif stage == "flux_output":
                record = self.requests.get(payload["request_id"])
                if record is None:
                    return
                number, caption, _ = record
                cached = bool(payload.get("cached", False))
                suffix = "cached-patch" if cached else "raw-output"
                path = self._save(payload["image"], f"{number:03d}-{suffix}.png")
                gallery = self.cached_patches if cached else self.outputs
                gallery.append((path, caption + (
                    " | Reused cached patch" if cached else
                    " | Raw output before resize, correction or compositing")))
        except Exception as exc:
            self.errors.append(type(exc).__name__)

    def values(self):
        cached = sum(record[2] for record in self.requests.values())
        pending = len(self.requests) - len(self.outputs) - len(self.cached_patches)
        if self.requests:
            notice = (f"Captured {len(self.outputs)} raw model outputs. {cached} cache hits "
                      f"(no new raw output); {pending} calls without a returned image. "
                      "Includes outside-text and complex-bubble cleanup.")
        else:
            notice = "No model inference captured. Solid fills and OpenCV do not produce model outputs."
        if self.bubble_clean is None:
            notice += " Bubble cleanup has not completed."
        if self.errors:
            notice += f" {len(self.errors)} preview images could not be saved."
        return (self.bubble_clean, notice, self.masks, self.inputs, self.outputs,
                self.cached_patches)
