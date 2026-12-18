import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication, QMessageBox

from native_app import model_download
from native_app.model_download import FLUX_REPO, REQUIRED, FluxDownload, flux_installed

APP = QApplication.instance() or QApplication([])


def fake_model(directory):
    repo = Path(directory) / ("models--" + FLUX_REPO.replace("/", "--"))
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("abc", encoding="utf-8")
    for name in REQUIRED:
        path = repo / "snapshots/abc" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


# Stands in for the download helper: writes the model in Hugging Face's layout.
HELPER = ("import sys; sys.path.insert(0, %r); from tests.test_model_download import fake_model; "
          "fake_model(sys.argv[1])" % str(Path(__file__).resolve().parents[1]))


class ModelDownloadTest(unittest.TestCase):
    def test_installed_needs_every_weight_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(flux_installed(folder))
            fake_model(folder)
            self.assertTrue(flux_installed(folder))
            next(Path(folder).rglob("model.safetensors")).unlink()
            self.assertFalse(flux_installed(folder))

    def test_download_runs_a_helper_process_and_reports_success(self):
        with tempfile.TemporaryDirectory() as folder:
            download = FluxDownload(directory=folder, command=[sys.executable, "-c", HELPER])
            results = []
            download.finished.connect(lambda ok, message: results.append(ok))
            download.start()
            deadline = time.time() + 30
            while not results and time.time() < deadline:
                APP.processEvents()
                time.sleep(0.05)
            self.assertEqual(results, [True])
            self.assertTrue(flux_installed(folder))

    def test_settings_refuse_turning_overlay_off_without_the_model(self):
        from native_app.window import SettingsDialog
        with patch("native_app.window.flux_installed", return_value=False), \
                patch("native_app.window.save_preferences") as save, \
                patch.object(QMessageBox, "information") as told:
            dialog = SettingsDialog(dict(api_key="k", model="m", source_language="Japanese",
                                         target_language="English", overlay_without_inpainting=False))
            dialog.save()
            save.assert_not_called()
            told.assert_called_once()
            self.assertTrue(dialog.flux_button.isVisible() or not dialog.isVisible())


if __name__ == "__main__":
    unittest.main()
