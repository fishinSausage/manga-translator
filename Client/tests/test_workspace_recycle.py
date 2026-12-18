"""Recycle only fixture workspaces; leave originals and other manga intact."""
import json
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt, QThread, QTimer
from PyQt6.QtGui import QColor, QContextMenuEvent, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from native_app.catalog import DevelopmentCatalog
from native_app.library_store import LibraryStore
from native_app.metrics import RunMetrics
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.state import BatchState
from native_app.window import MainWindow, RecycleDialog
from native_app.workspace_recycle import run_references, windows_recycle


class WorkspaceRecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary_root = APP / "output/test-workspaces"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="recycle-", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.root = self.directory / "native-app"
        self.root.mkdir()
        self.trash = self.directory / "fixture-bin"
        self.trash.mkdir()
        self.store = LibraryStore(self.root)
        self.catalog = DevelopmentCatalog()
        self.rain = self.catalog.search("rain")[0]
        self.blue = self.catalog.search("blue")[0]
        self.source = self.directory / "original.png"
        image = QImage(30, 50, QImage.Format.Format_RGB32)
        image.fill(QColor("#263146"))
        self.assertTrue(image.save(str(self.source)))
        self.original_bytes = self.source.read_bytes()
        self.windows = []

    def tearDown(self):
        for window in self.windows:
            window.close()
            window.save_timer.stop()
            window.timer.stop()
            window.deleteLater()
        self.app.processEvents()

    def make_batch(self, title, with_run=True):
        batch = BatchState(manga=title.metadata())
        batch.add([self.source])
        run = None
        if with_run:
            run = self.root / "runs" / uuid.uuid4().hex
            for folder in ("sources/000000-000001", "images", "previews/000001"):
                (run / folder).mkdir(parents=True, exist_ok=True)
            backup = run / "sources/000000-000001/original.png"
            output = run / "images/translated.png"
            preview = run / "previews/000001/mask.png"
            for path in (backup, output, preview):
                path.write_bytes(self.original_bytes)
            job = batch.jobs[0]
            job.source_backup, job.output, job.status = str(backup), str(output), "complete"
            job.stages = {"preview": dict(path=str(preview), title="Preview", order=[1, 0, 0])}
            SessionStore(run / "run-stats.json").save(batch, job.id, {})
        self.store.save(batch, batch.jobs[0].id, {})
        return batch, run

    def read_pages(self, batch_id):
        """Files the former reader and the image viewer folder leave beside a batch."""
        (self.root / f"reader-{batch_id}.json").write_text('{"page_index": 0}', encoding="utf-8")
        (self.root / f"reading-{batch_id}").mkdir()
        (self.root / f"reading-{batch_id}" / "001.png").write_bytes(self.original_bytes)

    def fake_recycle(self, bundle):
        self.assertTrue(bundle.resolve().is_relative_to(self.root))
        destination = self.trash / bundle.name
        self.assertTrue(destination.resolve().is_relative_to(self.directory))
        bundle.rename(destination)

    def window(self):
        window = MainWindow(dict(DEFAULTS), session_store=SessionStore(self.root / "session.json"), catalog=self.catalog)
        self.windows.append(window)
        self.app.processEvents()
        return window

    def test_whole_manga_goes_to_one_bin_folder_and_other_data_is_preserved(self):
        first, first_run = self.make_batch(self.rain)
        second, second_run = self.make_batch(self.rain)
        other, other_run = self.make_batch(self.blue)
        SessionStore(self.root / "session.json").save(first, first.jobs[0].id, {})
        self.read_pages(first.batch_id)
        self.read_pages(second.batch_id)
        self.store.set_rating(self.rain.id, 8)
        (self.root / "settings.json").write_text("fixture settings", encoding="utf-8")
        removed = self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        self.assertEqual(set(removed), {first.batch_id, second.batch_id})
        self.assertEqual(len(list(self.trash.iterdir())), 1)
        archived = next(self.trash.iterdir())
        for batch, run in ((first, first_run), (second, second_run)):
            self.assertFalse(self.store.session(batch.batch_id).path.exists())
            self.assertFalse(run.exists())
            self.assertTrue((archived / "workspace" / run.relative_to(self.root) / "images/translated.png").is_file())
            self.assertTrue((archived / "workspace" / f"reader-{batch.batch_id}.json").is_file())
            self.assertTrue((archived / "workspace" / f"reading-{batch.batch_id}" / "001.png").is_file())
        self.assertTrue((archived / "workspace/session.json").is_file())
        self.assertTrue((archived / "RESTORE.txt").is_file())
        self.assertTrue(self.store.session(other.batch_id).path.is_file())
        self.assertTrue(other_run.is_dir())
        self.assertEqual(self.store.rating(self.rain.id), 8)
        self.assertEqual((self.root / "settings.json").read_text(encoding="utf-8"), "fixture settings")
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_failed_recycle_restores_every_staged_file(self):
        batch, run = self.make_batch(self.rain)
        self.read_pages(batch.batch_id)
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(OSError, "fixture failure"):
            self.store.recycle_manga(self.rain.id, recycle=lambda bundle: (_ for _ in ()).throw(OSError("fixture failure")))
        for relative, content in before.items():
            self.assertEqual((self.root / relative).read_bytes(), content)
        self.assertEqual(list((self.root / ".recycle").iterdir()), [])
        self.assertTrue(run.exists())

    def test_failed_staging_rolls_back_before_calling_the_bin(self):
        first, _ = self.make_batch(self.rain)
        second, _ = self.make_batch(self.rain)
        fail_path = sorted([self.store.session(first.batch_id).path, self.store.session(second.batch_id).path])[1]
        original_rename = Path.rename
        def fail_one(path, target):
            if path == fail_path:
                raise OSError("fixture staging failure")
            return original_rename(path, target)
        with patch.object(Path, "rename", new=fail_one), patch("native_app.workspace_recycle.windows_recycle") as recycle:
            with self.assertRaisesRegex(OSError, "staging failure"):
                self.store.recycle_manga(self.rain.id)
            recycle.assert_not_called()
        self.assertTrue(self.store.session(first.batch_id).path.is_file())
        self.assertTrue(self.store.session(second.batch_id).path.is_file())

    def test_shared_run_and_inputs_inside_runs_are_kept(self):
        batch, run = self.make_batch(self.rain)
        other, _ = self.make_batch(self.blue, with_run=False)
        other.jobs[0].source = Path(batch.jobs[0].output)
        self.store.save(other, other.jobs[0].id, {})
        self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        self.assertTrue(run.exists())
        self.assertTrue(other.jobs[0].source.is_file())
        # The same preservation rule applies to inputs selected by this manga.
        batch, run = self.make_batch(self.rain)
        batch.jobs[0].source = Path(batch.jobs[0].source_backup)
        self.store.save(batch, batch.jobs[0].id, {})
        self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        self.assertTrue(batch.jobs[0].source.is_file())

    def test_external_saved_paths_and_unrelated_run_are_not_moved(self):
        batch, _ = self.make_batch(self.rain, with_run=False)
        batch.jobs[0].output = str(self.source)
        batch.jobs[0].source_backup = str(self.source)
        self.store.save(batch, batch.jobs[0].id, {})
        unrelated = self.root / "runs" / uuid.uuid4().hex
        unrelated.mkdir(parents=True)
        (unrelated / "keep.txt").write_text("unrelated", encoding="utf-8")
        self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        self.assertTrue(unrelated.is_dir())
        self.assertEqual(self.source.read_bytes(), self.original_bytes)
        for invalid in (None, "", " "):
            with self.assertRaises(ValueError):
                self.store.recycle_manga(invalid, recycle=self.fake_recycle)

    def test_owned_retry_runs_are_recycled_even_without_current_job_references(self):
        batch, _ = self.make_batch(self.rain, with_run=False)
        retry = self.root / "runs" / uuid.uuid4().hex
        metrics = RunMetrics(retry, batch.jobs, batch_id=batch.batch_id, manga=batch.manga)
        raw = json.loads(metrics.store.path.read_text(encoding="utf-8"))
        self.assertEqual(raw["batch_id"], batch.batch_id)
        self.assertEqual(raw["manga"]["id"], self.rain.id)
        self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        self.assertFalse(retry.exists())

    def test_restoring_a_bin_folder_recovers_history_without_overwriting_current_session(self):
        batch, run = self.make_batch(self.rain)
        SessionStore(self.root / "session.json").save(batch, batch.jobs[0].id, {})
        self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle)
        archived = next(self.trash.iterdir())
        restored_folder = self.root / ".recycle" / archived.name
        self.assertTrue(restored_folder.resolve().is_relative_to(self.root))
        archived.rename(restored_folder)
        empty = BatchState()
        SessionStore(self.root / "session.json").save(empty, None, {})
        self.store.restore_recycled_workspaces()
        self.assertTrue(run.is_dir())
        self.assertEqual(self.store.entries()[0].id, batch.batch_id)
        current = json.loads((self.root / "session.json").read_text(encoding="utf-8"))
        self.assertEqual(current["batch_id"], empty.batch_id)
        self.assertEqual(len(list(self.root.glob("recovered-session-*.json"))), 1)
        self.assertFalse(restored_folder.exists())

    def test_interrupted_staging_is_recovered_on_next_start(self):
        batch, _ = self.make_batch(self.rain)
        snapshot = self.store.session(batch.batch_id).path
        bundle = self.root / ".recycle/Manga - interrupted"
        (bundle / "workspace").mkdir(parents=True)
        (bundle / "restore.json").write_text(json.dumps(dict(version=1, paths=[snapshot.name])), encoding="utf-8")
        snapshot.rename(bundle / "workspace" / snapshot.name)
        window = self.window()
        self.assertTrue(snapshot.is_file())
        self.assertEqual(window.recommendation_page.history.gallery.count(), 1)

    def test_recovery_rejects_parent_paths_and_preserves_conflicting_files(self):
        bundle = self.root / ".recycle/Manga - invalid"
        (bundle / "workspace").mkdir(parents=True)
        manifest = bundle / "restore.json"
        manifest.write_text(json.dumps(dict(version=1, paths=["../original.png"])), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.restore_recycled_workspaces()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)
        relative = "batch-" + uuid.uuid4().hex + ".json"
        manifest.write_text(json.dumps(dict(version=1, paths=[relative])), encoding="utf-8")
        (bundle / "workspace" / relative).write_text("restored copy", encoding="utf-8")
        (self.root / relative).write_text("current copy", encoding="utf-8")
        with self.assertRaisesRegex(OSError, "Both copies are kept"):
            self.store.restore_recycled_workspaces()
        self.assertEqual((self.root / relative).read_text(encoding="utf-8"), "current copy")
        self.assertEqual((bundle / "workspace" / relative).read_text(encoding="utf-8"), "restored copy")

    def test_right_click_delete_clears_active_batch_and_does_not_reappear_on_save(self):
        window = self.window()
        window.start_manga_batch(self.rain, [self.source])
        self.store.set_rating(self.blue.id, 6)
        window.library_store.set_activity(self.rain.id, "COMPLETED", True)
        original_id = window.batch.batch_id
        window.show_page(1)
        window.show()
        self.app.processEvents()
        gallery = window.recommendation_page.history.gallery
        position = gallery.visualItemRect(gallery.item(0)).center()
        def select_delete(menu, position):
            return next(action for action in menu.actions() if action.text() == "Delete")
        with patch.object(QMenu, "exec", new=select_delete), patch("native_app.workspace_recycle.windows_recycle", side_effect=self.fake_recycle):
            gallery.customContextMenuRequested.emit(position)
        self.assertNotEqual(window.batch.batch_id, original_id)
        self.assertEqual(window.batch.jobs, [])
        window.save_session()
        window.refresh_library()
        self.assertEqual(gallery.count(), 0)
        self.assertEqual(self.store.activity_values(self.rain.id), {})
        self.assertEqual(self.store.rating(self.blue.id), 6)   # other titles keep theirs
        self.assertFalse(self.store.session(original_id).path.exists())
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_one_batch_is_recycled_and_the_manga_keeps_its_other_batches(self):
        first, first_run = self.make_batch(self.rain)
        second, second_run = self.make_batch(self.rain)
        self.read_pages(first.batch_id)
        self.read_pages(second.batch_id)
        removed = self.store.recycle_manga(self.rain.id, recycle=self.fake_recycle, batch_id=first.batch_id)
        self.assertEqual(removed, (first.batch_id,))
        self.assertFalse(self.store.session(first.batch_id).path.exists())
        self.assertFalse(first_run.exists())
        archived = next(self.trash.iterdir())
        self.assertTrue((archived / "workspace" / first_run.relative_to(self.root) / "images/translated.png").is_file())
        self.assertTrue(self.store.session(second.batch_id).path.is_file())
        self.assertTrue(second_run.is_dir())
        self.assertTrue((self.root / f"reader-{second.batch_id}.json").is_file())
        self.assertTrue((self.root / f"reading-{second.batch_id}").is_dir())
        self.assertFalse((self.root / f"reading-{first.batch_id}").exists())
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_right_click_delete_on_a_batch_row_keeps_the_details_page(self):
        first, _ = self.make_batch(self.rain)
        second, _ = self.make_batch(self.rain)
        self.store.set_rating(self.rain.id, 8)
        window = self.window()
        window.show_manga_details(self.rain.id)
        row = window.details_page.batch_rows[first.batch_id]
        def select_delete(menu, position):
            return next(action for action in menu.actions() if action.text() == "Delete")
        with patch.object(QMenu, "exec", new=select_delete), patch("native_app.workspace_recycle.windows_recycle", side_effect=self.fake_recycle):
            QApplication.sendEvent(row, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, row.rect().center()))
        self.assertEqual(list(window.details_page.batch_rows), [second.batch_id])
        self.assertIs(window.pages.currentWidget(), window.details_page)
        self.assertFalse(self.store.session(first.batch_id).path.exists())
        self.assertTrue(self.store.session(second.batch_id).path.is_file())
        self.assertEqual(self.store.rating(self.rain.id), 8)   # still in the library
        with patch("native_app.workspace_recycle.windows_recycle", side_effect=self.fake_recycle):
            window.delete_history_manga(second.batch_id, whole_manga=False)
        self.assertIsNone(self.store.rating(self.rain.id))     # its last batch took it out

    def test_busy_or_failed_delete_preserves_active_workspace(self):
        window = self.window()
        window.start_manga_batch(self.rain, [self.source])
        original_id = window.batch.batch_id
        window.batch.running = True
        with patch("native_app.window.QMessageBox.information"), patch.object(window.library_store, "recycle_manga") as recycle:
            window.delete_history_manga(original_id)
            recycle.assert_not_called()
        window.batch.running = False
        with patch("native_app.window.QMessageBox.warning"), patch("native_app.workspace_recycle.windows_recycle", side_effect=OSError("fixture failure")):
            window.delete_history_manga(original_id)
        self.assertEqual(window.batch.batch_id, original_id)
        self.assertTrue(self.store.session(original_id).path.is_file())
        self.assertFalse(window.recycling_workspace)

    def test_other_batches_can_be_deleted_while_one_translates(self):
        finished, _ = self.make_batch(self.rain)
        other_title, _ = self.make_batch(self.blue)
        window = self.window()
        window.start_manga_batch(self.rain, [self.source])
        window.save_session()
        running = window.batch.batch_id
        window.batch.running = True
        self.addCleanup(setattr, window.batch, "running", False)
        with patch("native_app.window.QMessageBox.information") as told,                 patch("native_app.workspace_recycle.windows_recycle", side_effect=self.fake_recycle):
            window.delete_history_manga(finished.batch_id, whole_manga=False)   # another batch of the title
            window.delete_history_manga(other_title.batch_id)                   # another title
            told.assert_not_called()
            window.delete_history_manga(running, whole_manga=False)            # the translating batch
            window.delete_history_manga(running)                               # its whole title
            self.assertEqual(told.call_count, 2)
        self.assertFalse(self.store.session(finished.batch_id).path.exists())
        self.assertFalse(self.store.session(other_title.batch_id).path.exists())
        self.assertEqual(window.batch.batch_id, running)
        self.assertTrue(self.store.session(running).path.is_file())

    def test_slow_recycle_keeps_the_event_loop_alive_and_prevents_workspace_edits(self):
        window = self.window()
        window.start_manga_batch(self.rain, [self.source])
        batch_id = window.batch.batch_id
        recycling = threading.Event()
        observed = []
        worker_threads = []

        def slow_recycle(bundle):
            worker_threads.append(QThread.currentThread())
            recycling.set()
            time.sleep(.2)  # A slow Windows shell operation, only on a fixture.
            self.fake_recycle(bundle)

        def heartbeat():
            if not recycling.is_set():
                return
            dialog = window.findChild(RecycleDialog)
            observed.append((window.recycling_workspace, window.can_change_batch(),
                             window.demo_mode.can_switch(), dialog.status.text()))
            dialog.reject()
            self.assertTrue(dialog.isVisible())
            self.assertFalse(window.close())
            with patch.object(window.session_store, "save") as save:
                window.save_session()
                save.assert_not_called()

        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(heartbeat)
        timer.start()
        try:
            with patch("native_app.workspace_recycle.windows_recycle", side_effect=slow_recycle):
                window.delete_history_manga(batch_id, whole_manga=False)
        finally:
            timer.stop()
        self.assertTrue(observed)
        self.assertTrue(all(row == (True, False, False, "Moving saved files to the Recycle Bin…")
                            for row in observed))
        self.assertTrue(all(thread != self.app.thread() for thread in worker_threads))
        self.assertFalse(window.recycling_workspace)
        self.assertFalse(self.store.session(batch_id).path.exists())
        window.save_session()
        self.assertFalse(self.store.session(batch_id).path.exists())

    def test_large_batch_checks_each_run_once_and_reuses_resolved_artifacts(self):
        batch, run = self.make_batch(self.rain)
        output = str(run / "images/translated.png")
        raw = dict(jobs=[dict(output=output, stages={"final": dict(path=output)}) for _ in range(1242)])
        original = Path.resolve
        checked = []

        def resolve(path, *args, **kwargs):
            checked.append(path)
            return original(path, *args, **kwargs)

        cache = {}
        with patch.object(Path, "resolve", new=resolve):
            self.assertEqual(run_references(self.root, raw, resolved_paths=cache), {run})
            self.assertEqual(run_references(self.root, raw, resolved_paths=cache), {run})
        self.assertEqual(checked.count(Path(output)), 1)
        self.assertEqual(checked.count(run), 2)  # Once per scan, independent of page count.

    def test_menu_is_not_shown_over_empty_history(self):
        window = self.window()
        with patch.object(QMenu, "exec") as menu:
            window.recommendation_page.history_context_menu(window.recommendation_page.history.gallery.rect().center())
            menu.assert_not_called()

    def test_right_mouse_button_does_not_open_the_details_page(self):
        window = self.window()
        window.start_manga_batch(self.rain, [self.source])
        window.show_page(1)
        window.show()
        self.app.processEvents()
        gallery = window.recommendation_page.history.gallery
        position = gallery.visualItemRect(gallery.item(0)).center()
        with patch.object(QMenu, "exec", return_value=None):
            QTest.mouseClick(gallery.viewport(), Qt.MouseButton.RightButton, pos=position)
        self.assertEqual(window.pages.currentIndex(), 1)

    def test_the_bin_is_asked_again_while_a_file_is_briefly_open(self):
        class Bin:
            """Refuses the move while a scanner holds a file in the folder."""
            answers = []

            @staticmethod
            def supportsMoveToTrash():
                return True

            def __init__(self, path):
                self.path = path

            def moveToTrash(self):
                return Bin.answers.pop(0)

            def errorString(self):
                return "Unknown error 0x80270021."

        waits = []
        with patch("PyQt6.QtCore.QFile", Bin):
            Bin.answers = [False, False, True]
            windows_recycle(self.root, wait=waits.append)
            self.assertEqual(waits, [.25, .5])
            self.assertEqual(Bin.answers, [])
            Bin.answers = [False] * 5
            with self.assertRaisesRegex(OSError, "open in another program. Nothing was deleted"):
                windows_recycle(self.root, wait=waits.append)
            self.assertEqual(Bin.answers, [])

    @unittest.skipUnless(os.environ.get("MANGA_TEST_REAL_RECYCLE") == "1", "Native Bin smoke check is opt-in and uses only a temporary fixture")
    def test_real_windows_recycle_bin_with_temporary_fixture_only(self):
        title = replace(self.rain, id="dev:recycle-smoke", title="TEST FIXTURE - Recycle Bin check")
        batch, run = self.make_batch(title)
        window = self.window()
        with patch("native_app.window.QMessageBox.warning") as warning:
            window.delete_history_manga(batch.batch_id, whole_manga=False)
            warning.assert_not_called()
        self.assertFalse(window.recycling_workspace)
        self.assertFalse(run.exists())
        self.assertFalse(self.store.session(batch.batch_id).path.exists())
        self.assertTrue(self.source.exists())


if __name__ == "__main__":
    unittest.main()
