"""Shortcuts that keep switching libraries quick: path relocation and decoded covers."""
import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QSize
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import QApplication

from native_app.library_ui import COVER_CACHE, cover_icon
from native_app.session import relocated_path
from native_app.settings import APP


class SwitchSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="switch-speed-", dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_unmoved_workspace_keeps_paths_and_a_moved_one_is_rebased(self):
        old, new = self.root / "old", self.root / "new"
        saved = str(old / "runs" / "page.png")
        self.assertEqual(relocated_path(saved, str(old), old), saved)
        self.assertEqual(relocated_path(saved, str(old), new), str(new / "runs" / "page.png"))
        outside = str(self.root / "elsewhere.png")
        self.assertEqual(relocated_path(outside, str(old), new), outside)

    def test_covers_are_decoded_once_until_the_file_changes(self):
        path = self.root / "cover.png"
        for color, width in (("#336699", 40), ("#993366", 80)):
            image = QImage(width, 60, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            self.assertTrue(image.save(str(path)))
            os.utime(path, ns=(time.time_ns(), time.time_ns() + width))   # a new modification time
            first = cover_icon(path, "Cover", QSize(142, 190))
            self.assertIs(cover_icon(path, "Cover", QSize(142, 190)), first)
            size = first.availableSizes()[0] if first.availableSizes() else first.actualSize(QSize(400, 400))
            self.assertAlmostEqual(size.width() / size.height(), width / 60, delta=.02)   # the current file's shape
        cached = len(COVER_CACHE)
        cover_icon(self.root / "missing.png", "Missing")
        self.assertEqual(len(COVER_CACHE), cached)   # placeholders are not kept


if __name__ == "__main__":
    unittest.main()
