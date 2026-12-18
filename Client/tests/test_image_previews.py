"""Page decoding must not hold up scrollbar input or replace a newer preview."""
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QSize, QThread, QTimer
from PyQt6.QtGui import QColor, QImage, QImageReader
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

from native_app.settings import APP
from native_app.widgets import ImageView, WindowedScrollArea, ZoomScrollArea


class ImagePreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="preview-", dir=root)
        self.addCleanup(self.temp.cleanup)
        self.paths = []
        for name, color in (("old", "red"), ("new", "blue")):
            path = Path(self.temp.name) / f"{name}.png"
            image = QImage(80, 100, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            self.assertTrue(image.save(str(path)))
            self.paths.append(path)
        self.view = ImageView(self.paths[0])
        self.addCleanup(self.cleanup_view)

    def cleanup_view(self):
        self.view.release()
        self.view.hide()
        self.view.deleteLater()
        self.app.processEvents()

    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(condition())

    def test_slow_decoder_leaves_input_events_free(self):
        started, release = threading.Event(), threading.Event()
        threads, ticks = [], []
        original = QImageReader.read

        def slow_read(reader):
            threads.append(QThread.currentThread())
            started.set()
            release.wait(3)
            return original(reader)

        timer = QTimer()
        timer.setInterval(10)
        timer.timeout.connect(lambda: ticks.append(time.monotonic()))
        timer.start()
        try:
            with patch.object(QImageReader, "read", new=slow_read):
                self.view.show()
                self.wait_for(started.is_set)
                before = len(ticks)
                QTest.qWait(80)
                self.assertGreater(len(ticks), before + 2)
                self.assertIsNone(self.view.pixmap)
                self.assertTrue(all(thread != self.app.thread() for thread in threads))
                release.set()
                self.wait_for(lambda: self.view.pixmap is not None)
                self.assertEqual(self.view.pixmap.toImage().pixelColor(0, 0), QColor("red"))
        finally:
            release.set()
            timer.stop()

    def test_new_output_wins_over_an_older_decode_and_release_cancels_it(self):
        started, release = threading.Event(), threading.Event()
        original = QImageReader.read

        def slow_old_read(reader):
            if Path(reader.fileName()) == self.paths[0]:
                started.set()
                release.wait(3)
            return original(reader)

        try:
            with patch.object(QImageReader, "read", new=slow_old_read):
                self.view.show()
                self.wait_for(started.is_set)
                old = self.view.decode
                self.view.set_path(self.paths[1])
                self.assertTrue(old.cancelled.is_set())
                self.wait_for(lambda: self.view.pixmap is not None)
                release.set()
                QTest.qWait(80)
                self.assertEqual(self.view.pixmap.toImage().pixelColor(0, 0), QColor("blue"))
                self.view.release()
                self.assertIsNone(self.view.pixmap)
        finally:
            release.set()

    def test_pages_scrolled_out_of_view_are_not_decoded(self):
        with patch.object(QImageReader, "read", autospec=True) as read:
            self.view.show()
            self.app.processEvents()  # Paint schedules the decode, without doing it.
            self.view.hide()
            QTest.qWait(80)
            read.assert_not_called()

    def test_prefetched_sizes_do_not_reopen_the_file_on_the_window_thread(self):
        with patch("native_app.widgets.QImageReader", side_effect=AssertionError("Unexpected file read")):
            view = ImageView(self.paths[0], source_size=QSize(80, 100))
        self.assertEqual(view.source_size, QSize(80, 100))
        view.deleteLater()

    def test_large_scroll_jumps_repaint_the_visible_page_pixels(self):
        area = ZoomScrollArea()
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        layout.addSpacing(500000)
        other = ImageView(self.paths[1])
        layout.addWidget(other)
        area.watch(self.view)
        area.watch(other)
        area.setWidgetResizable(True)
        area.setWidget(content)
        area.resize(200, 180)
        area.show()
        self.app.processEvents()
        content.layout().activate()
        try:
            for at_end, view, color in ((True, other, "blue"), (False, self.view, "red"),
                                        (True, other, "blue"), (False, self.view, "red")):
                bar = area.verticalScrollBar()
                bar.setValue(bar.maximum() if at_end else 0)
                self.wait_for(lambda: view.pixmap is not None)
                self.app.processEvents()
                grabbed = area.viewport().grab().toImage()
                origin = view.mapTo(area.viewport(), QPoint(0, 0))
                for row in range(0, 100, 3):
                    self.assertEqual(grabbed.pixelColor(origin.x() + 40, origin.y() + row), QColor(color))
        finally:
            area.hide()
            other.release()
            self.view.setParent(None)
            area.deleteLater()

    def test_million_pixel_scroll_uses_viewport_coordinates_and_only_visible_rows(self):
        area = WindowedScrollArea()
        area.setWidget(QWidget())
        area.resize(200, 180)
        area.show()
        self.addCleanup(area.deleteLater)
        self.addCleanup(area.close)
        area.set_rows(range(2447), lambda _, width: QSize(width, 1500),
                      lambda key, parent: ImageView(self.paths[key % 2], parent=parent))
        for index, expected in ((700, "red"), (2445, "blue"), (0, "red")):
            area.scroll_to_row(index, align_top=True)
            view = area.rows[index]
            self.wait_for(lambda: view.pixmap is not None)
            self.assertEqual(view.y(), 0)
            self.assertLessEqual(len(area.rows), 2)
            pixels = area.viewport().grab().toImage()
            self.assertEqual(pixels.pixelColor(40, 50), QColor(expected))
        self.assertGreater(area.verticalScrollBar().maximum(), 3_000_000)


if __name__ == "__main__":
    unittest.main()
