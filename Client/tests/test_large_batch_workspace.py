"""A run on a batch of hundreds of pages keeps the window's per-refresh work to what changed."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImageReader, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from native_app.bubble_text import write_png
from native_app.catalog import DevelopmentCatalog
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.window import MainWindow

PAGES = 200


class IdleWorker(QThread):
    """Reports nothing until the test sends its events."""
    event = pyqtSignal(object)
    completed = pyqtSignal(object)
    coalesce_events = True

    def __init__(self, jobs, *args, **kwargs):
        super().__init__()
        self.directory = APP / "output/test-workspaces/idle-run"

    def cancel(self):
        pass

    def run(self):
        pass


class LargeBatchWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix="manga-large-batch-", dir=root)
        cls.pages = []
        for number in range(PAGES):
            path = Path(cls.temp.name) / f"{number:03}.png"
            write_png(path, np.full((24, 16, 3), 200, np.uint8))
            cls.pages.append(path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="manga-large-session-", dir=APP / "output/test-workspaces")
        self.addCleanup(self.temp.cleanup)
        catalog = DevelopmentCatalog()
        self.window = MainWindow(preferences=dict(DEFAULTS, panel_mode="enlarge"), catalog=catalog,
                                 session_store=SessionStore(Path(self.temp.name) / "session.json"),
                                 enlarge_worker_factory=IdleWorker)
        for cleanup in (self.window.deleteLater, self.window.save_timer.stop, self.window.timer.stop,
                        self.window.burst_timer.stop):
            self.addCleanup(cleanup)
        self.window.start_manga_batch(catalog.search("rain")[0], self.pages)
        self.jobs = self.window.batch.jobs
        self.assertEqual(len(self.jobs), PAGES)

    def start(self):
        cards = [card for card, _image, _status in self.window.thumbnails.values()]
        self.window.start_batch()
        self.addCleanup(lambda: setattr(self.window.batch, "running", False))
        self.assertTrue(self.window.batch.running)
        return cards

    def test_pressing_enlarge_keeps_the_page_widgets(self):
        cards = self.start()
        self.assertEqual([card for card, _image, _status in self.window.thumbnails.values()], cards)
        self.assertEqual(self.window.thumbnails[self.jobs[0].id][1].active, True)

    def test_opening_a_slow_saved_batch_keeps_events_running_and_reads_sizes_off_thread(self):
        window = self.window
        store = window.library_store.session(window.batch.batch_id)
        original_load, original_size = SessionStore.load, QImageReader.size
        load_threads, size_threads, ticks = [], [], []

        def slow_load(session, *args, **kwargs):
            load_threads.append(QThread.currentThread())
            time.sleep(.15)
            return original_load(session, *args, **kwargs)

        def size(reader):
            size_threads.append(QThread.currentThread())
            return original_size(reader)

        def heartbeat():
            if window.loading_workspace:
                ticks.append((window.can_change_batch(), window.demo_mode.can_switch()))
                window.save_session()

        timer = QTimer()
        timer.setInterval(10)
        timer.timeout.connect(heartbeat)
        timer.start()
        try:
            with patch.object(SessionStore, "load", new=slow_load), patch.object(QImageReader, "size", new=size), \
                    patch.object(window.session_store, "save") as save:
                self.assertTrue(window.restore_session(store))
                save.assert_not_called()
        finally:
            timer.stop()
        self.assertGreater(len(ticks), 3)
        self.assertTrue(all(state == (False, False) for state in ticks))
        self.assertTrue(load_threads and all(thread != self.app.thread() for thread in load_threads))
        self.assertTrue(size_threads and all(thread != self.app.thread() for thread in size_threads))
        self.assertEqual(len(window.batch.jobs), PAGES)

    def test_refresh_during_a_run_does_not_check_every_page_file(self):
        self.start()
        for job, page in zip(self.jobs[:100], self.pages):
            job.status, job.output = "complete", str(page)
        with patch.object(Path, "is_file", autospec=True, side_effect=Path.is_file) as is_file:
            self.window.refresh()
        self.assertEqual(is_file.call_count, 0)
        self.assertEqual(self.window.translate.text(), "Abort")

    def test_only_pages_that_changed_are_redrawn(self):
        self.start()
        self.window.apply_job_event(self.window.batch, dict(kind="started", page_id=self.jobs[0].id,
                                                            started=time.perf_counter()), False)
        self.window.refresh_after_burst()
        texts, items = [], []
        for _card, _image, status in self.window.thumbnails.values():
            status.setText = lambda text, _set=status.setText: (texts.append(text), _set(text))
        table_item = self.window.table.item
        self.window.table.item = lambda row, column: (items.append(row), table_item(row, column))[1]
        self.window.apply_job_event(self.window.batch, dict(kind="started", page_id=self.jobs[150].id,
                                                            started=time.perf_counter()), False)
        self.window.refresh_after_burst()
        self.assertEqual(texts, [self.jobs[150].status_text])
        self.assertEqual(sorted(set(items)), [150])

    def test_saves_during_a_run_wait_their_turn_and_skip_reading_progress(self):
        self.start()
        window = self.window
        window.save_timer.stop()
        window.schedule_save()
        first = window.save_timer.remainingTime()
        time.sleep(.05)
        window.schedule_save()   # a page event: it must not push the save back
        self.assertLess(window.save_timer.remainingTime(), first - 30)
        with patch.object(window.library_store, "refresh_progress") as progress:
            window.save_session()
            progress.assert_not_called()
            window.batch.running = False
            window.save_session()
            progress.assert_called_once()

    def test_scrolling_highlights_the_page_at_the_middle_of_the_view(self):
        window = self.window
        window.show()
        self.addCleanup(window.hide)
        self.app.processEvents()
        window.center_content.layout().activate()
        tops = [(job.id, window.strip_images[job.id].y()) for job in self.jobs]
        self.assertLess(tops[0][1], tops[-1][1])
        middle = window.center_scroll.viewport().height() // 2
        for value in (0, tops[37][1], tops[150][1] - middle + 1, tops[-1][1] + 500):
            window.follow_scroll(value)
            expected = [page_id for page_id, top in tops if top <= value + middle][-1:] or [tops[0][0]]
            self.assertEqual(window.selected, expected[0])

    def test_a_wheel_notch_moves_one_page_card_or_a_third_of_the_page_view(self):
        window = self.window
        window.resize(1600, 1000)
        window.show()
        self.addCleanup(window.hide)
        self.app.processEvents()
        window.left_content.layout().activate()
        cards = [card for card, _image, _status in window.thumbnails.values()]
        lines = QApplication.wheelScrollLines() / 3
        for area, distance in ((window.left_scroll, (cards[1].y() - cards[0].y()) * lines),
                               (window.center_scroll, window.center_scroll.viewport().height() / 3 * lines)):
            bar = area.verticalScrollBar()
            bar.setValue(0)
            point = QPointF(area.viewport().rect().center())
            notch = QWheelEvent(point, area.viewport().mapToGlobal(point), QPoint(), QPoint(0, -120),
                                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(area.viewport(), notch)
            self.assertAlmostEqual(bar.value(), min(distance, bar.pageStep()), delta=4)

    def test_scrolling_saves_the_view_without_working_out_reading_progress(self):
        window = self.window
        window.show()
        self.addCleanup(window.hide)
        self.app.processEvents()
        window.save_session()
        with patch.object(window.library_store, "refresh_progress") as progress:
            window.center_scroll.verticalScrollBar().setValue(window.center_scroll.verticalScrollBar().maximum() // 2)
            window.left_scroll.verticalScrollBar().setValue(500)
            self.assertNotEqual(window.selected, self.jobs[0].id)      # the page in view is highlighted
            self.assertTrue(window.save_timer.isActive())
            QTest.qWait(400)
            self.assertFalse(window.save_timer.isActive())
            progress.assert_not_called()
            self.assertEqual(window.session_store.load()[1], window.selected)
            window.schedule_save()                                     # a page changed
            QTest.qWait(400)
            progress.assert_called_once()

    def test_statistics_columns_fit_the_rows_in_view(self):
        self.assertEqual(self.window.table.horizontalHeader().resizeContentsPrecision(), 0)


if __name__ == "__main__":
    unittest.main()
