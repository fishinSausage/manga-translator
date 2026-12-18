"""Native flow checks; no network, translation API calls, or GPU models."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt, QThread, QPoint, pyqtSignal
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMenu

from native_app.catalog import DevelopmentCatalog
from native_app.library_store import LibraryStore
from native_app.library_ui import TitleSelectionDialog
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS, PREFERENCES, load_preferences, save_preferences
from native_app.window import MainWindow


class LocalWorker(QThread):
    event = pyqtSignal(object)
    completed = pyqtSignal(object)

    def __init__(self, jobs, preferences, parent=None):
        super().__init__(parent)
        self.jobs = jobs

    def run(self):
        for job in self.jobs:
            self.event.emit(dict(kind="finished", page_id=job.id, status="complete",
                                 seconds=1.5, output=str(job.source), error=None))
        self.completed.emit(dict(cancelled=False, stopped=time.perf_counter()))


class LibraryFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp_root = APP / "output/test-workspaces"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="manga-dev-tests-", dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.store = SessionStore(self.directory / "session.json")
        self.catalog = DevelopmentCatalog()
        self.windows = []
        self.images = []
        for name in ("page-10.png", "page-2.png", "page-1.png"):
            path = self.directory / name
            image = QImage(100, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#dce1d3"))
            self.assertTrue(image.save(str(path)))
            self.images.append(path)

    def tearDown(self):
        for window in self.windows:
            window.close()
            window.timer.stop()
            window.save_timer.stop()
            window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def window(self, worker_factory=None):
        options = dict(preferences=dict(DEFAULTS), session_store=self.store, catalog=self.catalog)
        if worker_factory is not None:
            options["worker_factory"] = worker_factory
        window = MainWindow(**options)
        self.windows.append(window)
        self.app.processEvents()
        return window

    def test_workspace_pages_form_one_scroll_at_source_size_linked_to_thumbnails(self):
        tall = []
        for index, width in enumerate((300, 500, 400)):
            path = self.directory / f"tall-{index}.png"
            image = QImage(width, 1200, QImage.Format.Format_RGB32)
            image.fill(QColor("#dce1d3"))
            self.assertTrue(image.save(str(path)))
            tall.append(path)
        window = self.window()
        window.start_manga_batch(self.catalog.search("blue")[0], tall)
        window.resize(1400, 800)
        window.show()
        self.app.processEvents()
        jobs = window.batch.jobs
        pages = [window.strip_images[job.id] for job in jobs]
        self.assertEqual([(page.width(), page.height()) for page in pages], [(300, 1200), (500, 1200), (400, 1200)])
        self.assertEqual([page.y() for page in pages], [0, 1200, 2400])
        bar = window.center_scroll.verticalScrollBar()
        window.thumbnails[jobs[2].id][1].clicked()
        self.app.processEvents()
        self.assertEqual((bar.value(), window.selected), (min(2400, bar.maximum()), jobs[2].id))
        bar.setValue(1300)
        self.assertEqual(window.selected, jobs[1].id)
        self.assertTrue(window.thumbnails[jobs[1].id][0].property("selected"))
        window.center_scroll.set_zoom(.5)
        self.assertEqual((pages[1].width(), pages[1].height()), (250, 600))

    def test_pages_wider_than_the_pane_fit_its_width_and_follow_resizes(self):
        path = self.directory / "wide.png"
        image = QImage(2000, 3000, QImage.Format.Format_RGB32)
        image.fill(QColor("#dce1d3"))
        self.assertTrue(image.save(str(path)))
        window = self.window()
        window.start_manga_batch(self.catalog.search("blue")[0], [path, self.images[0]])
        window.resize(1100, 800)
        window.show()
        self.app.processEvents()
        pages = {job.source.name: window.strip_images[job.id] for job in window.batch.jobs}
        wide, narrow = pages["wide.png"], pages[self.images[0].name]
        fit = window.center_scroll.fit_width
        self.assertLessEqual(fit, window.center_scroll.viewport().width())
        self.assertEqual((wide.width(), wide.height()), (fit, round(3000 * fit / 2000)))
        self.assertEqual((narrow.width(), narrow.height()), (100, 160))   # never enlarged
        self.assertEqual(window.center_scroll.horizontalScrollBar().maximum(), 0)
        window.resize(1400, 800)
        self.app.processEvents()
        self.assertGreater(window.center_scroll.fit_width, fit)
        self.assertEqual(wide.width(), window.center_scroll.fit_width)
        window.center_scroll.set_zoom(2.)   # Ctrl-zoom still goes past the pane
        self.assertEqual(wide.width(), 2 * window.center_scroll.fit_width)

    def test_dev_paths_are_independent(self):
        self.assertEqual(APP.name, "Client")
        self.assertTrue(PREFERENCES.is_relative_to(APP))
        self.assertFalse(APP.is_symlink())
        self.assertEqual(LibraryStore().directory, APP / "output/native-app")

    def test_catalog_requires_search_and_supports_korean_aliases(self):
        self.assertEqual(self.catalog.search("  "), [])
        self.assertEqual(self.catalog.search("북의요새에서")[0].id, "dev:north-fortress")
        self.assertEqual(self.catalog.search("ISEKAI WALKING")[0].title, "이세계 워킹")
        self.assertEqual(self.catalog.search("unknown title"), [])

    def test_title_selection_is_required_and_invalidated_by_search(self):
        dialog = TitleSelectionDialog(self.catalog)
        self.assertFalse(dialog.choose.isEnabled())
        dialog.accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
        dialog.search.setText("rain")
        self.assertFalse(dialog.choose.isEnabled())
        dialog.results.setCurrentRow(0)
        self.assertTrue(dialog.choose.isEnabled())
        self.assertEqual(dialog.selected_title.id, "dev:after-the-rain")
        dialog.search.setText("blue")
        self.assertFalse(dialog.choose.isEnabled())
        self.assertIsNone(dialog.selected_title)
        dialog.deleteLater()

    def test_canceling_title_or_file_picker_preserves_batch(self):
        window = self.window()
        title = self.catalog.search("rain")[0]
        window.start_manga_batch(title, self.images)
        original_id = window.batch.batch_id
        with patch.object(window, "select_manga", return_value=None), patch.object(window, "ask_for_pages") as picker:
            window.choose_files()
            picker.assert_not_called()
        with patch.object(window, "select_manga", return_value=title), patch.object(window, "ask_for_pages", return_value=[]) as picker:
            window.choose_files()
            picker.assert_not_called()
            window.upload_from_details()
        self.assertEqual(window.batch.batch_id, original_id)
        self.assertEqual(len(window.batch.jobs), 3)

    def test_search_opens_details_without_images_then_upload_uses_the_selected_title(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        with patch.object(window, "select_manga", return_value=title), patch.object(window, "ask_for_pages") as picker:
            window.choose_files()
            picker.assert_not_called()
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, title.id)
        self.assertEqual(window.batch.jobs, [])
        self.assertEqual(window.library_store.entries(), [])
        with patch.object(window, "ask_for_pages", return_value=[str(path) for path in self.images]):
            window.upload_from_details()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.manga["id"], title.id)
        self.assertEqual([job.source.name for job in window.batch.jobs], ["page-1.png", "page-2.png", "page-10.png"])
        self.assertIn("Blue Horizon", window.workspace_label.text())
        self.assertEqual(len(window.thumbnails), 3)
        self.assertTrue(window.translate.isEnabled())

    def test_clicking_a_search_result_accepts_the_title_without_an_image_step(self):
        dialog = TitleSelectionDialog(self.catalog, query="blue")
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        self.assertEqual(dialog.choose.text(), "Open manga")
        item = dialog.results.item(0)
        QTest.mouseClick(dialog.results.viewport(), Qt.MouseButton.LeftButton,
                         pos=dialog.results.visualItemRect(item).center())
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.selected_title.id, item.data(Qt.ItemDataRole.UserRole).id)

    def test_each_manga_batch_reopens_with_title_images_and_statistics(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("rain")[0], self.images[:1])
        first_id = window.batch.batch_id
        window.batch.jobs[0].tokens = 123
        window.batch.jobs[0].seconds = 4.5
        window.start_manga_batch(self.catalog.search("blue")[0], self.images[1:])
        second_id = window.batch.batch_id
        window.open_history_batch(first_id)
        self.app.processEvents()
        self.assertEqual(window.batch.batch_id, first_id)
        self.assertEqual(window.batch.manga["title"], "After the Rain")
        self.assertEqual(window.batch.jobs[0].tokens, 123)
        self.assertEqual(window.batch.jobs[0].seconds, 4.5)
        window.open_history_batch(second_id)
        self.app.processEvents()
        self.assertEqual(window.batch.manga["title"], "Blue Horizon")
        self.assertEqual(len(window.batch.jobs), 2)
        self.assertEqual(len(window.library_store.entries()), 2)
        window.show_page(1)
        self.assertEqual(window.recommendation_page.history.gallery.count(), 2)

    def test_saved_title_id_survives_restart(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("isekai")[0], self.images)
        batch_id = window.batch.batch_id
        window.close()
        restored = self.window()
        self.assertEqual(restored.batch.batch_id, batch_id)
        self.assertEqual(restored.batch.manga["id"], "dev:isekai-walking")
        self.assertEqual(restored.pages.currentIndex(), 1)
        self.assertEqual(restored.recommendation_page.history.gallery.count(), 1)

    def test_history_shows_one_card_per_manga_and_keeps_all_batches(self):
        window = self.window()
        rain, blue = self.catalog.search("rain")[0], self.catalog.search("blue")[0]
        rain_batches = []
        for title in (rain, rain, blue, rain):
            window.start_manga_batch(title, self.images[:1])
            if title.id == rain.id:
                rain_batches.append(window.batch.batch_id)
        window.show_page(1)
        gallery = window.recommendation_page.history.gallery
        self.assertEqual(len(window.library_store.entries()), 4)
        self.assertEqual(gallery.count(), 2)
        self.assertEqual(gallery.item(0).text(), "After the Rain\nNot rated")
        self.assertEqual(gallery.item(1).text(), "Blue Horizon\nNot rated")
        window.save_manga_rating(rain.id, 9)
        self.assertEqual(gallery.item(0).text(), "After the Rain\n★★★★⯪")
        window.save_manga_rating(rain.id, 0)
        self.assertEqual(gallery.item(0).text(), "After the Rain\n☆☆☆☆☆")
        window.recommendation_page.history.entryActivated.emit(gallery.item(0).data(Qt.ItemDataRole.UserRole))
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, rain.id)
        self.assertEqual(set(window.details_page.batch_rows), set(rain_batches))
        self.assertEqual(window.details_page.results.count(), 3)

    def test_shared_header_keeps_manga_identity_and_navigation_across_pages(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        window.start_manga_batch(title, self.images[:1])
        batch_id = window.batch.batch_id
        window.show()
        self.app.processEvents()
        workspace = window.workspace_header
        self.assertEqual(workspace.title.full_text, title.title)
        self.assertEqual(workspace._identity[1], title.cover)
        self.assertEqual(workspace.batch.text(), "Batch · 1 image")
        self.assertIsNone(window.upload.menu())
        self.assertEqual((window.clear_button.text(), window.upload.text()), ("Clear batch", "Add images to this manga…"))
        self.assertTrue(window.clear_button.isVisible() and window.upload.isEnabled())
        self.assertLess(window.clear_button.mapTo(window, QPoint(0, 0)).x(), window.upload.mapTo(window, QPoint(0, 0)).x())
        positions = [widget.mapTo(window, QPoint(0, 0)) for widget in
                     (workspace.cover, workspace.title, workspace.action, workspace.settings)]
        workspace.manga_link.click()
        self.app.processEvents()
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, title.id)
        details = window.details_page.header
        self.assertEqual(details.title.full_text, title.title)
        self.assertEqual(details._identity[1], title.cover)
        self.assertEqual(positions, [widget.mapTo(window, QPoint(0, 0)) for widget in
                                   (details.cover, details.title, details.action, details.settings)])
        self.assertEqual(window.batch.batch_id, batch_id)
        details.library.click()
        self.assertEqual(window.pages.currentIndex(), 1)
        window.open_history_batch(batch_id)
        window.add_paths(self.images[1:])
        self.assertEqual(workspace.batch.text(), "Batch · 3 images")
        self.assertEqual(workspace.title.full_text, title.title)
        # Clear batch deletes the batch like Delete on its row, and keeps the title, so
        # images can be added straight away.
        bin_folder = self.directory / "fixture-bin"
        bin_folder.mkdir()
        recycled = lambda bundle: bundle.rename(bin_folder / bundle.name)
        with patch("native_app.workspace_recycle.windows_recycle", side_effect=recycled):
            window.clear_button.click()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual((workspace.batch.text(), workspace.title.full_text), ("Batch · 0 images", title.title))
        self.assertEqual((window.upload.text(), window.upload.isEnabled()), ("Add images to this manga…", True))
        self.assertNotEqual(window.batch.batch_id, batch_id)
        self.assertNotIn(batch_id, {entry.id for entry in window.history_entries(title.id)})
        self.assertEqual(len(list(bin_folder.iterdir())), 1)
        with patch.object(window, "ask_for_pages", return_value=[str(self.images[0])]):
            window.upload.click()
        self.assertEqual((workspace.batch.text(), window.batch.manga["id"]), ("Batch · 1 image", title.id))
        self.assertIn(window.batch.batch_id, {entry.id for entry in window.history_entries(title.id)})
        # An empty batch has nothing to delete; Clear batch just keeps the title.
        empty_id = window.batch.batch_id
        window.clear_batch(keep_manga=True)
        window.clear_button.click()
        self.assertEqual((window.batch.manga["id"], len(list(bin_folder.iterdir()))), (title.id, 1))
        self.assertIn(empty_id, {entry.id for entry in window.history_entries(title.id)})
        window.clear_batch()
        self.assertEqual(workspace.title.full_text, "Batch workspace")
        self.assertFalse(workspace.manga_link.isEnabled())
        # A cleared batch has no manga: the button asks for the title, then the images.
        self.assertEqual((window.upload.text(), window.upload.isEnabled()), ("＋ Upload images", True))
        with patch.object(window, "choose_files") as choose_files:
            window.upload.click()
        choose_files.assert_called_once_with()

    def test_shared_header_handles_long_titles_and_settings_on_both_pages(self):
        from dataclasses import replace
        window = self.window()
        title = replace(self.catalog.search("rain")[0], title="A very long manga title " * 12)
        self.catalog.titles.append(replace(title, id="dev:long-title"))
        title = self.catalog.titles[-1]
        window.resize(1000, 760)
        window.start_manga_batch(title, self.images[:1])
        window.show()
        self.app.processEvents()
        with patch("native_app.window.SettingsDialog") as settings:
            settings.return_value.exec.return_value = QDialog.DialogCode.Rejected
            window.workspace_header.settings.click()
            window.workspace_header.manga_link.click()
            self.app.processEvents()
            window.details_page.header.settings.click()
            self.assertEqual(settings.call_count, 2)
        for header in (window.workspace_header, window.details_page.header):
            self.assertEqual(header.title.toolTip(), title.title)
            self.assertLessEqual(header.settings.geometry().right(), header.width())
            self.assertLess(header.title.geometry().right(), header.action.geometry().left())
        self.assertEqual(window.width(), 1000)

    def test_panel_model_presets_save_model_and_reasoning_and_follow_settings(self):
        window = self.window()
        box = window.model_choice
        labels = [box.itemText(index) for index in range(box.count())]
        self.assertEqual(labels, ["Cheapest · ≈ $0.009–0.017/page · GPT-5.4 mini (low)",
                                  "Mid-price · ≈ $0.04–0.07/page · GPT-5.4 (low)",
                                  "Most expensive · ≈ $0.17–0.24/page · GPT-5.4 (medium)"])
        self.assertEqual(box.currentIndex(), -1)

        def pick(index):
            box.setCurrentIndex(index)
            box.activated.emit(index)

        with patch("native_app.window.save_preferences") as save:
            pick(2)
            expected = dict(model="gpt-5.4-2026-03-05", reasoning_effort="medium")
            self.assertEqual({key: window.preferences[key] for key in expected}, expected)
            self.assertEqual(save.call_args.args[0]["reasoning_effort"], "medium")
            pick(0)
            self.assertEqual(window.preferences["reasoning_effort"], "low")
            self.assertEqual(save.call_count, 2)
            save.side_effect = OSError("disk full")
            pick(1)
        self.assertEqual(window.preferences["model"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(box.currentText(), "Cheapest · ≈ $0.009–0.017/page · GPT-5.4 mini (low)")
        self.assertIn("Could not save the model", window.notice.text())
        with patch("native_app.window.SettingsDialog") as settings:
            settings.return_value.exec.return_value = QDialog.DialogCode.Accepted
            settings.return_value.values.return_value = dict(window.preferences, model="gpt-5.4-2026-03-05")
            window.open_settings()
        self.assertEqual(box.currentText(), "Mid-price · ≈ $0.04–0.07/page · GPT-5.4 (low)")
        # A saved model outside the presets stays selectable instead of being lost.
        window.preferences.update(model="gpt-5.5-2026-04-23", reasoning_effort="low")
        window.show_model_choice()
        self.assertEqual((box.count(), box.currentText()), (4, "gpt-5.5-2026-04-23"))

    def test_reasoning_effort_is_saved_and_unknown_values_fall_back_to_low(self):
        path = Path(self.temp.name) / "settings.json"
        values = dict(DEFAULTS, api_key="local-test-only", model="gpt-5.4-mini-2026-03-17", reasoning_effort="medium")
        save_preferences(values, path)
        self.assertEqual(load_preferences(path)["reasoning_effort"], "medium")
        save_preferences(dict(values, reasoning_effort="extreme"), path)
        self.assertEqual(load_preferences(path)["reasoning_effort"], "low")

    def test_recommender_choice_is_saved_and_switches_the_shelf(self):
        path = Path(self.temp.name) / "settings.json"
        values = dict(DEFAULTS, api_key="local-test-only", model="gpt-5.4-mini-2026-03-17")
        self.assertEqual(load_preferences(path)["recommender"], "bipn")
        save_preferences(dict(values, recommender="lightgcn"), path)
        self.assertEqual(load_preferences(path)["recommender"], "lightgcn")
        save_preferences(dict(values, recommender="other"), path)
        self.assertEqual(load_preferences(path)["recommender"], "bipn")

        window = self.window()
        reloads = []
        window.catalog = type("Catalog", (), dict(recommender="lightgcn",
                                                  reload_recommendations=lambda _self: reloads.append(1)))()
        with patch("native_app.window.save_preferences") as save:
            window.choose_recommender("bipn")
            window.choose_recommender("bipn")
            self.assertEqual(save.call_count, 1)
            self.assertEqual(save.call_args.args[0]["recommender"], "bipn")
            save.side_effect = OSError("disk full")
            window.choose_recommender("lightgcn")
        self.assertEqual((window.catalog.recommender, len(reloads)), ("lightgcn", 2))
        self.assertIn("Could not remember the recommendation model", window.notice.text())
        with patch("native_app.window.SettingsDialog.exec", return_value=QDialog.DialogCode.Accepted):
            window.preferences["recommender"] = "bipn"
            window.preferences.update(api_key="local-test-only", model="gpt-5.4-mini-2026-03-17")
            with patch("native_app.window.save_preferences"):
                window.open_settings()
        self.assertEqual(window.preferences["recommender"], "bipn")

    def test_original_workspace_worker_events_and_zip_export_still_work(self):
        window = self.window(worker_factory=LocalWorker)
        window.preferences.update(api_key="local-test-only", model="local-test-only")
        window.start_manga_batch(self.catalog.search("rain")[0], self.images)
        window.start_batch()
        self.assertTrue(window.worker.wait(2000))
        self.app.processEvents()
        self.assertFalse(window.batch.running)
        self.assertTrue(window.batch.export_ready)
        self.assertTrue(window.download.isEnabled())
        destination = self.directory / "translated.zip"
        window.batch.export_zip(destination)
        self.assertTrue(destination.is_file())
        self.assertEqual(window.batch.manga["id"], "dev:after-the-rain")

    def test_next_page_shows_translating_while_the_worker_is_still_starting(self):
        window = self.window(worker_factory=LocalWorker)
        window.preferences.update(api_key="local-test-only", model="local-test-only")
        window.start_manga_batch(self.catalog.search("rain")[0], self.images)
        first, second = window.batch.jobs[0].id, window.batch.jobs[1].id
        with patch.object(LocalWorker, "start"):   # spawned, but no page reported yet
            window.start_batch()
        self.assertTrue(window.thumbnails[first][1].active)
        self.assertTrue(window.strip_images[first].active)
        self.assertFalse(window.thumbnails[second][1].active)
        # Once the worker reports a page, only that page shows it.
        window.on_event(dict(kind="started", page_id=second, started=time.perf_counter()))
        self.assertFalse(window.thumbnails[first][1].active)
        self.assertTrue(window.thumbnails[second][1].active)
        window.aborting = True
        window.update_thumbnail_states()
        self.assertFalse(window.thumbnails[second][1].active)
        window.aborting = False
        window.batch.running = False
        window.worker = None

    def test_quiet_translation_panel_keeps_live_results_and_export_available(self):
        window = self.window(worker_factory=LocalWorker)
        window.preferences.update(api_key="local-test-only", model="local-test-only")
        window.start_manga_batch(self.catalog.search("rain")[0], self.images)
        window.show()
        self.app.processEvents()
        self.assertEqual(window.batch_summary.text(), "3 images · Ready to translate")
        self.assertTrue(window.statistics_scroll.isVisible())
        window.start_batch()
        self.assertTrue(window.worker.wait(2000))
        self.app.processEvents()
        self.assertEqual(window.batch_summary.text(), "3 images · Translation complete")
        self.assertTrue(window.download.isEnabled())
        self.assertTrue(window.statistics_scroll.isVisible())
        self.assertEqual(window.table.rowCount(), 3)
        self.assertEqual(window.metric_values["median_seconds"].text(), "1.5s")
        window.table.cellClicked.emit(1, 0)
        self.assertEqual(window.selected, window.batch.jobs[1].id)
        self.assertTrue(window.download.isEnabled())

    def test_statistics_beside_progress_and_errors(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("blue")[0], self.images)
        window.show()
        window.batch.running = True
        window.batch.jobs[0].status = "translating"
        window.refresh()
        self.assertEqual(window.batch_summary.text(), "0/3 translated · In progress")
        self.assertEqual(window.translate.text(), "Abort translation")
        self.assertIn(self.images[2].name, window.notice.text())
        self.assertTrue(window.statistics_scroll.isVisible())
        window.on_completed({"error": "Fixture translation service unavailable"})
        self.assertEqual(window.batch_summary.text(), "0/3 translated · 3 failed")
        self.assertIn("Fixture translation service unavailable", window.notice.text())
        self.assertTrue(window.notice.isVisible())
        self.assertTrue(window.statistics_scroll.isVisible())
        self.assertTrue(window.translate.isEnabled())

    def test_wide_saved_panel_and_window_resizing_leave_space_for_preview(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("blue")[0], self.images)
        self.store.save(window.batch, window.selected,
                        dict(width=1800, height=950, panes=[220, 500, 1000]))
        restored = self.window()
        restored.show_page(0)
        restored.show()
        self.app.processEvents()
        self.assertLessEqual(restored.translation_panel.width(), 340)
        self.assertLessEqual(restored.splitter.sizes()[2], 340)
        self.assertGreater(restored.splitter.sizes()[1], restored.translation_panel.width() * 2)
        restored.resize(1000, 760)
        self.app.processEvents()
        self.assertEqual(restored.width(), 1000)
        self.assertLessEqual(restored.translation_panel.width(), 340)
        self.assertLessEqual(restored.splitter.sizes()[2], 340)
        self.assertGreater(restored.splitter.sizes()[1], restored.translation_panel.width())
        self.assertTrue(restored.translate.isVisible())
        self.assertTrue(restored.statistics_scroll.isVisible())

    def test_dropping_on_library_cannot_bypass_title_selection(self):
        window = self.window()
        with patch.object(window, "select_manga", return_value=None) as choose:
            window.add_paths(self.images)
            choose.assert_called_once()
        self.assertEqual(window.batch.jobs, [])

    def test_busy_batch_cannot_be_replaced(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("rain")[0], self.images[:1])
        batch_id = window.batch.batch_id
        window.batch.running = True
        self.assertFalse(window.start_manga_batch(self.catalog.search("blue")[0], self.images[1:]))
        self.assertEqual(window.batch.batch_id, batch_id)
        window.batch.running = False

    def test_history_rejects_path_traversal_and_corrupt_snapshots(self):
        library = LibraryStore(self.directory)
        with self.assertRaises(ValueError):
            library.session("../session")
        (self.directory / "batch-corrupt.json").write_text("null", encoding="utf-8")
        self.assertEqual(library.entries(), [])

    def test_shelves_have_independent_always_visible_horizontal_scrollbars(self):
        window = self.window()
        page = window.recommendation_page
        for shelf in (page.history, page.recommendations):
            self.assertEqual(shelf.gallery.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            self.assertEqual(shelf.gallery.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.assertIsNot(page.history.gallery.horizontalScrollBar(), page.recommendations.gallery.horizontalScrollBar())

    def test_recommendation_cover_opens_details_without_starting_upload(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        with patch.object(window, "select_manga") as search, patch.object(window, "ask_for_pages") as picker:
            window.recommendation_page.recommendations.entryActivated.emit(title.id)
            search.assert_not_called()
            picker.assert_not_called()
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.title.text(), "Blue Horizon")
        self.assertFalse(window.details_page.cover.pixmap().isNull())
        self.assertEqual([window.details_page.rating.itemData(i) for i in range(12)], [None, *range(11)])
        self.assertEqual(window.details_page.results.count(), 0)
        self.assertFalse(window.details_page.empty.isHidden())

    def test_history_cover_opens_details_and_results_are_filtered_by_title_id(self):
        window = self.window()
        rain = self.catalog.search("rain")[0]
        window.start_manga_batch(rain, self.images[:1])
        first_id = window.batch.batch_id
        window.batch.jobs[0].status = "complete"
        window.batch.jobs[0].output = str(self.images[0])
        window.start_manga_batch(self.catalog.search("blue")[0], self.images[1:])
        window.start_manga_batch(rain, self.images[1:2])
        window.show_page(1)
        window.recommendation_page.history.entryActivated.emit(first_id)
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, rain.id)
        self.assertEqual(window.details_page.results.count(), 2)
        item = next(window.details_page.results.item(i) for i in range(2)
                    if window.details_page.results.item(i).data(Qt.ItemDataRole.UserRole) == first_id)
        self.assertIn("1 translated", item.text())
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
            window.details_page.batch_rows[first_id].read.click()
            self.app.processEvents()
        self.assertEqual(Path(opener.call_args.args[0].toLocalFile()).name, f"reading-{first_id}")
        self.assertEqual(window.pages.currentIndex(), 2)
        window.details_page.results.itemClicked.emit(item)   # clicking the row opens the workspace
        self.app.processEvents()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.batch_id, first_id)
        self.assertEqual(window.batch.jobs[0].output, str(self.images[0]))

    def test_batch_progress_counts_saved_outputs_and_updates_existing_row(self):
        window = self.window()
        title = self.catalog.search("rain")[0]
        window.start_manga_batch(title, self.images)
        batch_id = window.batch.batch_id
        window.show_manga_details(title.id)
        row = window.details_page.batch_rows[batch_id]
        self.assertEqual(row.progress.maximum(), 3)
        self.assertEqual(row.progress.value(), 0)
        self.assertFalse(row.read.isEnabled())
        self.assertTrue(row.workspace.isEnabled())
        for source, color in zip(self.images, ("red", "green", "blue")):
            image = QImage(100, 160, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            self.assertTrue(image.save(str(source)))
        window.batch.jobs[0].status = "complete"
        window.batch.jobs[0].output = str(self.images[0])
        window.batch.jobs[1].status = "failed"
        window.save_session()
        self.assertIs(row, window.details_page.batch_rows[batch_id])
        self.assertEqual(row.progress.value(), 1)
        self.assertIn("33%", row.status.text())
        self.assertTrue(row.read.isEnabled())
        folder = window.library_store.directory / f"reading-{batch_id}"
        window.batch.running = True
        window.batch.jobs[2].status = "translating"
        try:
            with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
                row.read.click()
            self.assertEqual(Path(opener.call_args.args[0].toLocalFile()), folder)
            self.assertEqual(sorted(page.name for page in folder.iterdir()), ["001.png", "002.png"])
            self.assertEqual(window.pages.currentIndex(), 2)
            self.assertTrue(window.batch.running)
        finally:
            window.batch.running = False
        window.batch.jobs[2].status = "failed"
        window.save_session()
        self.assertTrue(row.read.isEnabled())
        self.assertFalse(window.library_store.entries()[0].finished)
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
            row.read.click()
        self.assertEqual(Path(opener.call_args.args[0].toLocalFile()), folder)
        for position, source in enumerate((self.images[0], window.batch.jobs[1].source, window.batch.jobs[2].source), 1):
            self.assertEqual((folder / f"{position:03}.png").read_bytes(), source.read_bytes())
        for job in window.batch.jobs:
            job.status, job.output = "complete", str(self.images[0])
        window.save_session()
        self.assertIs(row, window.details_page.batch_rows[batch_id])
        self.assertEqual(row.progress.value(), 3)
        self.assertTrue(row.read.isEnabled())
        self.assertTrue(window.library_store.entries()[0].finished)
        window.batch.jobs[1].output = str(self.directory / "missing-output.png")
        window.save_session()
        self.assertEqual(row.progress.value(), 2)
        self.assertTrue(row.read.isEnabled())
        self.assertFalse(window.library_store.entries()[0].finished)

    def test_incomplete_row_and_workspace_button_open_workspace(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        window.start_manga_batch(title, self.images)
        batch_id = window.batch.batch_id
        window.show_manga_details(title.id)
        window.show()
        self.app.processEvents()
        row = window.details_page.batch_rows[batch_id]
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=QPoint(120, 18))
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.batch_id, batch_id)
        for job in window.batch.jobs:
            job.status, job.output = "complete", str(job.source)
        window.save_session()
        window.show_manga_details(title.id)
        row = window.details_page.batch_rows[batch_id]
        self.assertTrue(row.read.isEnabled())
        row.workspace.click()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.batch_id, batch_id)

    def test_read_button_opens_the_folder_and_a_row_click_opens_the_workspace(self):
        window = self.window()
        rain, blue = self.catalog.search("rain")[0], self.catalog.search("blue")[0]
        chapter_pages = ["Ch.00026.000_P00001", "Ch.00026.000_P00002", "Ch.00026.500_P00001"]
        sources = [self.directory / f"{stem}.webp" for stem in chapter_pages]
        for source in sources:
            self.assertTrue(QImage(str(self.images[0])).save(str(source)))
        window.start_manga_batch(rain, sources)
        finished_id = window.batch.batch_id
        outputs = []
        for index, job in enumerate(window.batch.jobs):
            translated = self.directory / f"translated-{index}.png"
            self.assertTrue(QImage(str(job.source)).save(str(translated)))
            job.status, job.output = "complete", str(translated)
            outputs.append(translated)
        window.save_session()
        window.start_manga_batch(blue, self.images[:1])
        active_id = window.batch.batch_id
        window.show_manga_details(rain.id)
        window.show()
        self.app.processEvents()
        row = window.details_page.batch_rows[finished_id]
        folder = window.library_store.directory / f"reading-{finished_id}"
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
            row.read.click()
            self.assertEqual(Path(opener.call_args.args[0].toLocalFile()), folder)
            pages = sorted(folder.iterdir())
            self.assertEqual([page.name for page in pages], [f"{stem}.png" for stem in chapter_pages])
            self.assertTrue(all(page.read_bytes() == output.read_bytes() for page, output in zip(pages, outputs)))
            self.assertEqual(window.pages.currentIndex(), 2)
            self.assertEqual(window.batch.batch_id, active_id)
            self.assertEqual(len(window.batch.jobs), 1)
            stale = [folder / name for name in ("004.png", f"{chapter_pages[0]}.webp")]
            for page in stale:
                page.write_bytes(b"stale")
            window.details_page.batch_rows[finished_id].read.click()
            self.assertEqual(opener.call_count, 2)
        self.assertFalse(any(page.exists() for page in stale))  # the folder is rebuilt each time
        self.assertEqual(window.batch.batch_id, active_id)
        # Clicking the row itself opens even a finished batch in the workspace.
        with patch("native_app.window.QDesktopServices.openUrl") as opener:
            QTest.mouseClick(window.details_page.batch_rows[finished_id], Qt.MouseButton.LeftButton, pos=QPoint(120, 18))
            opener.assert_not_called()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.batch_id, finished_id)
        self.assertEqual([job.output for job in window.batch.jobs], [str(path) for path in outputs])

    def test_read_rechecks_missing_outputs_while_another_batch_runs(self):
        window = self.window()
        rain, blue = self.catalog.search("rain")[0], self.catalog.search("blue")[0]
        window.start_manga_batch(rain, self.images[:1])
        translated = self.directory / "translated.png"
        translated.write_bytes(self.images[0].read_bytes())
        window.batch.jobs[0].status, window.batch.jobs[0].output = "complete", str(translated)
        finished_id = window.batch.batch_id
        window.save_session()
        window.start_manga_batch(blue, self.images[1:])
        active_id = window.batch.batch_id
        window.show_manga_details(rain.id)
        try:
            window.batch.running = True
            with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
                window.details_page.batch_rows[finished_id].read.click()
            opener.assert_called_once()
            self.assertEqual(window.batch.batch_id, active_id)
            window.open_history_batch(active_id)
            self.assertEqual(window.pages.currentIndex(), 0)
            self.assertTrue(window.batch.running)
        finally:
            window.batch.running = False
        window.show_manga_details(rain.id)
        translated.unlink()
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
            window.details_page.batch_rows[finished_id].read.click()
        page = Path(opener.call_args.args[0].toLocalFile()) / "001.png"
        self.assertEqual(page.read_bytes(), self.images[0].read_bytes())
        self.assertEqual(window.batch.batch_id, active_id)

    def test_reading_lays_out_pages_and_reports_missing_ones_or_folder_errors(self):
        from native_app.reading import reading_pages
        from native_app.state import ImageJob
        jobs = [ImageJob(str(index), path, status="complete", output=str(path)) for index, path in enumerate(self.images)]
        jobs.insert(1, ImageJob("missing", self.directory / "missing.png", status="failed"))
        batch = type("Batch", (), dict(jobs=jobs))()
        pages = reading_pages(batch, self.directory / "reading-fixture")
        self.assertEqual([page.name if page else None for page in pages], ["001.png", None, "003.png", "004.png"])

        window = self.window()
        rain = self.catalog.search("rain")[0]
        window.start_manga_batch(rain, self.images[:2])
        for job in window.batch.jobs:
            job.status, job.output = "complete", str(job.source)
        batch_id = window.batch.batch_id
        window.save_session()
        window.show_manga_details(rain.id)
        with patch("native_app.window.QDesktopServices.openUrl", return_value=False), \
             patch("native_app.window.QMessageBox.warning") as warning:
            window.read_history_batch(batch_id)
        self.assertIn("File Explorer", warning.call_args.args[2])
        with patch("native_app.window.QDesktopServices.openUrl", return_value=True) as opener:
            window.read_history_batch(batch_id)
        opener.assert_called_once()

    def test_rating_is_saved_per_title_including_zero_and_ten(self):
        window = self.window()
        rain, blue = self.catalog.search("rain")[0], self.catalog.search("blue")[0]
        window.show_manga_details(rain.id)
        window.details_page.rating.setCurrentIndex(window.details_page.rating.findData(0))
        window.show_manga_details(blue.id)
        self.assertIsNone(window.details_page.rating.currentData())
        window.details_page.rating.setCurrentIndex(window.details_page.rating.findData(10))
        self.assertEqual(LibraryStore(self.directory).rating(rain.id), 0)
        self.assertEqual(LibraryStore(self.directory).rating(blue.id), 10)
        window.show_manga_details(rain.id)
        self.assertEqual(window.details_page.rating.currentData(), 0)
        window.details_page.rating.setCurrentIndex(0)
        self.assertIsNone(LibraryStore(self.directory).rating(rain.id))
        for invalid in (-1, 11, True, 7.5):
            with self.assertRaises(ValueError):
                window.library_store.set_rating(rain.id, invalid)

    def test_details_upload_uses_displayed_title_and_cancellation_preserves_batch(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("rain")[0], self.images[:1])
        original_id = window.batch.batch_id
        blue = self.catalog.search("blue")[0]
        window.show_manga_details(blue.id)
        with patch.object(window, "select_manga") as search, patch.object(window, "ask_for_pages", return_value=[]):
            window.details_page.upload.click()
            search.assert_not_called()
        self.assertEqual(window.batch.batch_id, original_id)
        self.assertEqual(window.pages.currentIndex(), 2)
        with patch.object(window, "ask_for_pages", return_value=[str(self.images[1])]):
            window.details_page.upload.click()
        self.assertEqual(window.pages.currentIndex(), 0)
        self.assertEqual(window.batch.manga["id"], blue.id)
        self.assertEqual(window.batch.jobs[0].source, self.images[1])

    def test_upload_opens_image_picker_directly_and_folder_drop_keeps_chapter_order(self):
        window = self.window()
        chapters = self.directory / "Downloaded title"
        for chapter in ("Ch.1", "Ch.2", "Ch.10"):
            (chapters / chapter).mkdir(parents=True)
            for page in ("01.png", "02.png"):
                image = QImage(100, 160, QImage.Format.Format_RGB32)
                image.fill(QColor("white"))
                self.assertTrue(image.save(str(chapters / chapter / page)))
        with patch.object(QMenu, "exec") as menu, \
                patch("native_app.window.QFileDialog.getOpenFileNames", return_value=([str(self.images[0])], "")):
            self.assertEqual(window.ask_for_pages("Choose images"), [str(self.images[0])])
            menu.assert_not_called()
        with patch("native_app.window.QFileDialog.getOpenFileNames", return_value=([], "")):
            self.assertEqual(window.ask_for_pages("Choose images"), [])
        blue = self.catalog.search("blue")[0]
        window.show_manga_details(blue.id)
        window.add_paths([str(chapters)])
        self.assertEqual(window.batch.manga["id"], blue.id)
        self.assertEqual([f"{job.source.parent.name}/{job.source.name}" for job in window.batch.jobs],
                         [f"{chapter}/{page}" for chapter in ("Ch.1", "Ch.2", "Ch.10") for page in ("01.png", "02.png")])

    def test_drop_on_details_uses_displayed_title_instead_of_previous_batch(self):
        window = self.window()
        window.start_manga_batch(self.catalog.search("rain")[0], self.images[:1])
        blue = self.catalog.search("blue")[0]
        window.show_manga_details(blue.id)
        window.add_paths(self.images[1:])
        self.assertEqual(window.batch.manga["id"], blue.id)
        self.assertEqual(len(window.batch.jobs), 2)

    def test_mouse_back_over_child_widgets_returns_through_parent_screens(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        window.start_manga_batch(title, self.images)
        batch_id = window.batch.batch_id
        QTest.mouseClick(window.center_scroll.viewport(), Qt.MouseButton.BackButton)
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, title.id)
        QTest.mouseClick(window.details_page.cover, Qt.MouseButton.BackButton)
        self.assertEqual(window.pages.currentIndex(), 1)
        QTest.mouseClick(window.recommendation_page.history.gallery.viewport(), Qt.MouseButton.BackButton)
        self.assertEqual(window.pages.currentIndex(), 1)
        self.assertEqual(window.batch.batch_id, batch_id)

    def test_keyboard_browser_back_and_alt_left_work_over_rating_control(self):
        window = self.window()
        title = self.catalog.search("rain")[0]
        window.show_manga_details(title.id)
        QTest.keyClick(window.details_page.rating, Qt.Key.Key_Back)
        self.assertEqual(window.pages.currentIndex(), 1)
        window.show_manga_details(title.id)
        QTest.keyClick(window.details_page.rating, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
        self.assertEqual(window.pages.currentIndex(), 1)

    def test_escape_goes_back_like_the_back_key(self):
        window = self.window()
        title = self.catalog.search("blue")[0]
        window.start_manga_batch(title, self.images)
        QTest.keyClick(window.center_scroll.viewport(), Qt.Key.Key_Escape)
        self.assertEqual(window.pages.currentIndex(), 2)
        self.assertEqual(window.details_page.manga.id, title.id)
        QTest.keyClick(window.details_page.rating, Qt.Key.Key_Escape)
        self.assertEqual(window.pages.currentIndex(), 1)
        QTest.keyClick(window.recommendation_page.history.gallery.viewport(), Qt.Key.Key_Escape)
        self.assertEqual(window.pages.currentIndex(), 1)
        window.show_manga_details(title.id)
        QTest.keyClick(window.details_page.rating, Qt.Key.Key_Escape, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(window.pages.currentIndex(), 2)  # only a plain Esc goes back

    def test_back_button_does_not_navigate_under_an_open_modal(self):
        window = self.window()
        window.show_manga_details(self.catalog.search("rain")[0].id)
        dialog = TitleSelectionDialog(window.catalog, window)
        dialog.setModal(True)
        dialog.show()
        self.app.processEvents()
        try:
            QTest.mouseClick(dialog.search, Qt.MouseButton.BackButton)
            self.assertEqual(window.pages.currentIndex(), 2)
            QTest.keyClick(dialog.search, Qt.Key.Key_Escape)  # Esc closes the dialog only
            self.assertFalse(dialog.isVisible())
            self.assertEqual(window.pages.currentIndex(), 2)
        finally:
            dialog.close()
            dialog.deleteLater()

    def test_back_in_another_window_does_not_affect_this_window(self):
        first = self.window()
        first.show_manga_details(self.catalog.search("rain")[0].id)
        second = self.window()
        QTest.mouseClick(second.recommendation_page, Qt.MouseButton.BackButton)
        self.assertEqual(first.pages.currentIndex(), 2)
        self.assertEqual(second.pages.currentIndex(), 1)


if __name__ == "__main__":
    unittest.main()
