"""Demo workspaces, their sample history and user content stay separate from the normal library."""
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import uuid
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QColor, QImage
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QApplication

from native_app.catalog import DevelopmentCatalog
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.window import BACKGROUND_BUSY, MainWindow


class FixtureWorker(QThread):
    event = pyqtSignal(object)
    completed = pyqtSignal(object)

    def __init__(self, jobs, preferences, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.directory = parent.library_store.directory.parent / "fixture-runs" / uuid.uuid4().hex

    def run(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for job in self.jobs:
            output = self.directory / (job.id + ".png")
            shutil.copy2(job.source, output)
            self.event.emit(dict(kind="finished", page_id=job.id, status="complete",
                                 seconds=1., output=str(output), error=None))
        self.completed.emit(dict(cancelled=False, stopped=time.perf_counter()))


class GateWorker(QThread):
    """Runs until the test releases it; the test sends its page events from the UI thread."""
    event = pyqtSignal(object)
    completed = pyqtSignal(object)

    def __init__(self, jobs, preferences, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.gate = threading.Event()
        self.cancelled = False
        self.directory = parent.library_store.directory.parent / "gate-runs" / uuid.uuid4().hex

    def run(self):
        self.gate.wait(10)
        if self.cancelled:
            self.completed.emit(dict(cancelled=True, stopped=time.perf_counter()))

    def cancel(self):
        self.cancelled = True
        self.gate.set()

    def finish(self, output):
        for job in self.jobs:
            self.event.emit(dict(kind="finished", page_id=job.id, status="complete",
                                 seconds=1., output=str(output), error=None))
        self.completed.emit(dict(cancelled=False, stopped=time.perf_counter()))
        self.gate.set()
        assert self.wait(2000)


class DemoModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary_root = APP / "output/test-workspaces"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="demo-check-", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.catalog = DevelopmentCatalog()
        self.samples = self.root / "sample-assets"
        self.samples.mkdir()
        for index in range(2):
            source = self.samples / f"source-{index}.png"
            output = self.samples / f"translated-{index}.png"
            for path, color in ((source, "#dedede"), (output, "#eeeeee")):
                image = QImage(100, 150, QImage.Format.Format_RGB32)
                image.fill(QColor(color))
                self.assertTrue(image.save(str(path)))
        # Most checks start from an empty demo library; the sample history has its own check.
        seeding = patch("native_app.demo_mode.seed_demo_history")
        self.seed = seeding.start()
        self.addCleanup(seeding.stop)
        self.real_session = SessionStore(self.root / "real/session.json")
        self.windows = []
        self.window = self.make_window()
        self.real_title = self.catalog.search("rain")[0]
        self.window.start_manga_batch(self.real_title, [self.samples / "source-0.png"])
        self.window.library_store.set_rating(self.real_title.id, 8)
        self.window.show_page(1)
        self.window.save_session()
        self.real_id = self.window.batch.batch_id

    def make_window(self):
        window = MainWindow(dict(DEFAULTS), session_store=self.real_session, catalog=self.catalog)
        self.windows.append(window)
        self.app.processEvents()
        return window

    def complete_demo_batch(self):
        window = self.window
        self.assertTrue(window.demo_mode.enter())
        self.app.processEvents()
        window.start_manga_batch(self.real_title, [self.samples / "source-0.png", self.samples / "source-1.png"])
        window.preferences.update(api_key="fixture-only", model="fixture-only")
        window.worker_factory = FixtureWorker
        window.start_batch()
        self.assertTrue(window.worker.wait(2000))
        self.app.processEvents()
        self.assertTrue(window.batch.export_ready)
        return window.library_store.entries()[0]

    def tearDown(self):
        for window in self.windows:
            window.close()
            window.timer.stop()
            window.save_timer.stop()
            window.deleteLater()
        self.app.processEvents()

    def real_files(self):
        return {path.name: path.read_bytes() for path in self.real_session.path.parent.glob("*.json")}

    def test_open_demo_hides_entry_button_and_exit_restores_real_library(self):
        window = self.window
        original_files = self.real_files()
        original_library = window.library_store
        window.recommendation_page.demo_open.click()
        self.assertEqual(window.demo_mode.mode, "demo")
        self.assertEqual(window.recommendation_page.history.gallery.count(), 0)
        self.assertEqual(window.recommendation_page.recommendations.gallery.count(), 0)
        self.assertEqual(window.library_store.entries(), [])
        self.assertIs(window.catalog, self.catalog)
        self.assertIsNot(window.library_store, original_library)
        self.assertIn("DEMO", window.recommendation_page.footer.text())
        self.assertTrue(window.recommendation_page.demo_open.isHidden())
        self.assertFalse(window.recommendation_page.demo_exit.isHidden())
        self.assertEqual(window.recommendation_page.recommendations.columns, 10)   # 2 rows of 10
        demo_store = window.library_store
        self.assertTrue(window.demo_mode.enter())
        self.assertIs(window.library_store, demo_store)
        self.assertEqual(self.real_files(), original_files)
        window.recommendation_page.demo_exit.click()
        self.assertFalse(window.demo_mode.active)
        self.assertIsNone(window.recommendation_page.recommendations.columns)   # one scrolling row
        self.assertFalse(window.recommendation_page.demo_open.isHidden())
        self.assertIs(window.library_store, original_library)
        self.assertEqual(window.batch.batch_id, self.real_id)
        self.assertEqual(window.batch.manga["id"], self.real_title.id)
        self.assertEqual(window.recommendation_page.history.gallery.count(), 1)
        self.assertEqual(self.real_files(), original_files)

    def test_demo_buttons_are_disabled_and_explained_while_aborting(self):
        window = self.window
        page = window.recommendation_page
        self.assertTrue(window.demo_mode.enter())
        window.aborting = True
        window.demo_mode.sync()
        self.assertFalse(page.demo_exit.isEnabled())
        self.assertIn("aborting", page.demo_exit.toolTip())
        self.assertFalse(window.demo_mode.exit_demo())
        self.assertTrue(window.demo_mode.active)
        window.aborting = False
        window.demo_mode.sync()
        self.assertTrue(page.demo_exit.isEnabled())
        self.assertEqual(page.demo_exit.toolTip(), "Return to your library.")
        self.assertTrue(window.demo_mode.exit_demo())

    def start_gated_batch(self):
        window = self.window
        window.preferences.update(api_key="fixture-only", model="fixture-only")
        window.worker_factory = GateWorker
        window.start_batch()
        worker = window.worker
        self.assertIsInstance(worker, GateWorker)
        self.assertTrue(worker.isRunning())
        self.addCleanup(lambda: (worker.gate.set(), worker.wait(2000)))
        return worker

    def test_library_translation_continues_in_the_background_while_the_demo_is_open(self):
        window = self.window
        page = window.recommendation_page
        worker = self.start_gated_batch()
        running = window.batch
        window.demo_mode.sync()
        self.assertTrue(page.demo_open.isEnabled())
        self.assertIn("continues in the background", page.demo_open.toolTip())
        self.assertTrue(window.demo_mode.enter())
        self.assertIs(window.background["worker"], worker)
        self.assertIsNone(window.worker)
        self.assertIsNot(window.batch, running)
        self.assertEqual(page.demo_exit.text(), "Exit demo · translating 0/1")
        # One translation at a time: the demo's own batch waits.
        window.start_manga_batch(self.real_title, [self.samples / "source-1.png"])
        window.start_batch()
        self.assertIsNone(window.worker)
        self.assertEqual(window.notice.text(), BACKGROUND_BUSY)
        self.assertFalse(window.translate.isEnabled())
        demo_batch = window.batch.batch_id
        # The library's page finishes while the demo is open and is saved to the library.
        worker.finish(self.samples / "translated-0.png")
        self.app.processEvents()
        self.assertEqual(running.jobs[0].status, "complete")
        self.assertFalse(running.running)
        self.assertEqual(window.batch.jobs[0].status, "queued")   # the demo's batch is untouched
        saved = SessionStore(self.real_session.path).load()[0]
        self.assertEqual((saved.batch_id, saved.jobs[0].status), (self.real_id, "complete"))
        self.assertTrue(window.translate.isEnabled())
        self.assertEqual(page.demo_exit.text(), "Exit demo")
        # Exiting takes the finished batch back.
        self.assertTrue(window.demo_mode.exit_demo())
        self.assertIs(window.batch, running)
        self.assertIsNone(window.background)
        self.assertTrue(window.notice.text().startswith("Batch finished"))
        self.assertTrue(window.batch.export_ready)
        self.assertTrue(window.demo_mode.enter())
        self.assertEqual(window.batch.batch_id, demo_batch)

    def test_demo_translation_continues_in_the_background_and_is_taken_back(self):
        window = self.window
        page = window.recommendation_page
        self.assertTrue(window.demo_mode.enter())
        demo_store = window.library_store
        window.start_manga_batch(self.real_title, [self.samples / "source-1.png"])
        worker = self.start_gated_batch()
        running = window.batch
        self.assertTrue(window.demo_mode.exit_demo())
        self.assertEqual(window.batch.batch_id, self.real_id)
        self.assertIs(window.background["batch"], running)
        self.assertEqual(page.demo_open.text(), "Demo mode · translating 0/1")
        worker.event.emit(dict(kind="started", page_id=running.jobs[0].id, started=time.perf_counter()))
        self.assertEqual(running.jobs[0].status, "translating")
        self.assertEqual(window.batch.jobs[0].status, "queued")   # not the library's batch
        self.assertTrue(window.demo_mode.enter())
        self.assertIs(window.library_store, demo_store)
        self.assertIs(window.batch, running)
        self.assertIs(window.worker, worker)
        self.assertTrue(window.thumbnails[running.jobs[0].id][1].active)
        self.assertEqual(window.translate.text(), "Abort translation")
        worker.finish(self.samples / "translated-1.png")
        self.app.processEvents()
        self.assertEqual(window.batch.jobs[0].status, "complete")
        self.assertTrue(window.batch.export_ready)

    def test_closing_stops_a_background_translation(self):
        window = self.window
        worker = self.start_gated_batch()
        self.assertTrue(window.demo_mode.enter())
        window.close()
        self.assertTrue(worker.cancelled)
        self.assertTrue(worker.wait(2000))
        self.app.processEvents()
        self.assertFalse(window.background["batch"].running)

    def test_first_demo_opens_with_sample_user_history_once(self):
        from native_app import demo_history
        window = self.window
        self.seed.side_effect = demo_history.seed_demo_history
        original_files = self.real_files()
        self.assertTrue(window.demo_mode.enter())
        self.app.processEvents()
        store = window.library_store
        entries = store.entries()
        self.assertEqual(len(entries), len(demo_history.TITLES))
        self.assertEqual(window.recommendation_page.history.gallery.count(), len(demo_history.TITLES))
        self.assertEqual(entries[0].title, "Berserk")  # most recently updated
        self.assertTrue(all(entry.finished and entry.total_images == demo_history.PAGES for entry in entries))
        self.assertTrue(all(Path(entry.cover).is_file() for entry in entries))
        self.assertEqual(store.rating("33009"), 9)
        self.assertIsNone(store.rating("46765"))
        self.assertEqual(store.activity_values("30013")["status"], "CURRENT")
        self.assertEqual(self.real_files(), original_files)
        stone_ocean = next(entry for entry in entries if entry.manga_id == "33009")
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True):
            window.read_history_batch(stone_ocean.id)
        self.assertEqual(len(list((store.directory / f"reading-{stone_ocean.id}").iterdir())), demo_history.PAGES)
        bin_folder = self.root / "recycle-bin"
        bin_folder.mkdir()
        with patch("native_app.workspace_recycle.windows_recycle",
                   side_effect=lambda bundle: bundle.rename(bin_folder / bundle.name)):
            window.delete_history_manga(stone_ocean.id)
        self.assertEqual(len(store.entries()), len(demo_history.TITLES) - 1)
        window.demo_mode.exit_demo()
        self.assertTrue(window.demo_mode.enter())
        self.assertEqual(len(window.library_store.entries()), len(demo_history.TITLES) - 1)

    def test_user_completed_demo_batch_opens_folder_and_exports(self):
        window = self.window
        entry = self.complete_demo_batch()
        window.show_manga_details(entry.manga_id)
        self.assertTrue(window.details_page.batch_rows[entry.id].read.isEnabled())
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as viewer:
            window.read_history_batch(entry.id)
        folder = window.library_store.directory / f"reading-{entry.id}"
        self.assertEqual(Path(viewer.call_args.args[0].toLocalFile()), folder)
        self.assertEqual(sorted(page.name for page in folder.iterdir()), ["001.png", "002.png"])
        batch = window.library_store.session(entry.id).load(allow_legacy=False)[0]
        destination = self.root / "demo-results.zip"
        batch.export_zip(destination)
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(len(archive.namelist()), 2)

    def test_demo_ratings_and_reading_pages_use_demo_store(self):
        window = self.window
        original_files = self.real_files()
        entry = self.complete_demo_batch()
        window.show_manga_details(entry.manga_id)
        window.details_page.rating.setCurrentIndex(window.details_page.rating.findData(0))
        self.assertEqual(window.library_store.rating(entry.manga_id), 0)
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True):
            window.read_history_batch(entry.id)
        self.assertTrue((window.library_store.directory / f"reading-{entry.id}" / "002.png").is_file())
        self.assertEqual(self.real_files(), original_files)
        window.demo_mode.exit_demo()
        self.assertEqual(window.library_store.rating(self.real_title.id), 8)

    def test_demo_translation_run_files_stay_inside_demo_workspace(self):
        window = self.window
        self.complete_demo_batch()
        self.assertEqual(window.worker.directory.parent, window.session_store.runs)
        self.assertTrue(window.worker.directory.is_relative_to(window.demo_mode.root / "workspace"))
        self.assertTrue(all(Path(job.output).is_relative_to(window.session_store.runs) for job in window.batch.jobs))
        self.assertFalse(window.batch.running)

    def test_user_added_demo_content_survives_exit_and_reopening(self):
        window = self.window
        self.assertTrue(window.demo_mode.enter())
        window.start_manga_batch(self.real_title, [self.samples / "source-0.png"])
        demo_id = window.batch.batch_id
        window.library_store.set_rating(self.real_title.id, 9)
        window.demo_mode.exit_demo()
        self.assertEqual(window.batch.batch_id, self.real_id)
        self.assertTrue(window.demo_mode.enter())
        self.app.processEvents()
        self.assertEqual(window.batch.batch_id, demo_id)
        self.assertEqual(window.library_store.rating(self.real_title.id), 9)
        self.assertEqual(window.recommendation_page.history.gallery.count(), 1)
        self.assertEqual(window.recommendation_page.recommendations.gallery.count(), 0)

    def test_closing_demo_preserves_normal_startup_and_active_batch(self):
        window = self.window
        self.assertTrue(window.demo_mode.enter())
        window.start_manga_batch(window.catalog.titles[0], [self.samples / "source-1.png"])
        window.close()
        restored = self.make_window()
        self.assertFalse(restored.demo_mode.active)
        self.assertEqual(restored.batch.batch_id, self.real_id)
        self.assertEqual(restored.batch.manga["id"], self.real_title.id)
        self.assertEqual(restored.recommendation_page.history.gallery.count(), 1)

    def test_mode_switch_waits_for_export_and_aborting(self):
        window = self.window
        original_store = window.library_store
        for attribute in ("exporting", "aborting"):
            target = window
            setattr(target, attribute, True)
            try:
                self.assertFalse(window.demo_mode.enter())
                self.assertIs(window.library_store, original_store)
            finally:
                setattr(target, attribute, False)

    def test_unavailable_demo_storage_leaves_real_data_selected(self):
        window = self.window
        original_store = window.library_store
        with patch("native_app.demo_mode.QMessageBox.warning") as warning, \
                patch("native_app.demo_mode.LibraryStore", side_effect=OSError("Fixture failure")):
            self.assertFalse(window.demo_mode.enter())
            warning.assert_called_once()
        self.assertIs(window.library_store, original_store)
        self.assertFalse(window.demo_mode.active)
        self.assertEqual(window.batch.batch_id, self.real_id)


if __name__ == "__main__":
    unittest.main()
