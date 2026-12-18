"""Download the FLUX.2 Klein 4B inpainting model on request from Settings.

The app ships without it: the default overlay mode needs no inpainting model. The download
runs in its own process, so the app and its translation workers stay offline, and writes
Hugging Face's cache layout into models/flux, where the pipeline loads it from.

    python -m native_app.model_download   (run by FluxDownload; writes download-status.json)
"""
import json
import os
from pathlib import Path
import subprocess
import sys

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from .settings import APP

FLUX_REPO = "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic"
FLUX_DIRECTORY = APP / "models/flux"
FLUX_SIZE_TEXT = "about 5.2 GB"
STATUS_FILE = "download-status.json"
# The files the pipeline cannot load without; they appear only once fully downloaded.
REQUIRED = ("model_index.json", "transformer/diffusion_pytorch_model.safetensors",
            "text_encoder/model.safetensors", "vae/diffusion_pytorch_model.safetensors")


def flux_installed(directory=FLUX_DIRECTORY):
    repo = Path(directory) / ("models--" + FLUX_REPO.replace("/", "--"))
    try:
        revision = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return False
    snapshot = repo / "snapshots" / revision
    return bool(revision) and all((snapshot / name).is_file() for name in REQUIRED)


def folder_size(directory):
    total = 0
    for root, _folders, files in os.walk(directory):
        for name in files:
            if name != STATUS_FILE:
                try:
                    total += os.stat(os.path.join(root, name)).st_size
                except OSError:
                    pass
    return total


def write_status(directory, **status):
    path = Path(directory) / STATUS_FILE
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status), encoding="utf-8")
    os.replace(temporary, path)


def download(directory=FLUX_DIRECTORY):
    """The helper process: fetch the model's current revision with Hugging Face's own client."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(FLUX_REPO, files_metadata=True)
        write_status(directory, total=sum(file.size or 0 for file in info.siblings or ()))
        snapshot_download(FLUX_REPO, revision=info.sha, cache_dir=str(directory))
        if not flux_installed(directory):
            raise RuntimeError("The download finished without the model's weight files.")
        write_status(directory, done=True)
    except BaseException as exc:   # reported to the app, which shows it in Settings
        write_status(directory, error=f"{type(exc).__name__}: {exc}"[:500])
        return 1
    return 0


class FluxDownload(QObject):
    """Runs the helper process and reports its progress; one download at a time."""
    progress = pyqtSignal(int, int)   # bytes on disk, expected total (0 until known)
    finished = pyqtSignal(bool, str)  # installed, message

    def __init__(self, parent=None, directory=FLUX_DIRECTORY, command=None):
        super().__init__(parent)
        self.directory = Path(directory)
        self.command = command or [sys.executable, "-m", "native_app.model_download"]
        self.process = None
        self.total = 0
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.poll)

    @property
    def running(self):
        return self.process is not None

    def start(self):
        if self.running:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / STATUS_FILE).unlink(missing_ok=True)
        self.total = 0
        environment = dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0",
                           HF_HUB_DISABLE_PROGRESS_BARS="1")
        self.process = subprocess.Popen(
            self.command + [str(self.directory)], cwd=str(APP), env=environment,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.timer.start()
        self.progress.emit(folder_size(self.directory), 0)

    def status(self):
        try:
            return json.loads((self.directory / STATUS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def poll(self):
        if self.process is None:
            return
        status = self.status()
        self.total = int(status.get("total") or self.total)
        self.progress.emit(folder_size(self.directory), self.total)
        if self.process.poll() is None:
            return
        self.timer.stop()
        self.process = None
        if flux_installed(self.directory):
            self.finished.emit(True, "The FLUX inpainting model is downloaded.")
        else:
            self.finished.emit(False, status.get("error") or "The download stopped before it finished.")

    def cancel(self):
        """Stops the helper; what it already downloaded is resumed next time."""
        if self.process is not None:
            self.process.terminate()
            self.process = None
            self.timer.stop()
            self.finished.emit(False, "Download cancelled.")


if __name__ == "__main__":
    sys.exit(download(sys.argv[1] if len(sys.argv) > 1 else FLUX_DIRECTORY))
