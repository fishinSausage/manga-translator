"""Hover chapter navigation stays light and jumps both page lists to chapter starts."""
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget

from native_app.chapter_jump import ChapterJump
from native_app.chapters import navigation_chapters
from native_app.catalog import DevelopmentCatalog
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.window import MainWindow


class ChapterNavigationLabelsTests(unittest.TestCase):
    def test_fractional_flat_and_legacy_names_and_japanese_titles(self):
        paths = ['book/001.png', 'book/Ch.1/001.png', 'book/Ch.3.1/001.png',
                 'book/Ch.00003.200_P00001.png', 'book/第十二話/001.png', 'book/next.png']
        self.assertEqual(navigation_chapters(paths), [None, '1', '3.1', '3.2', '12', '12'])

    def test_corrections_win_and_cached_ocr_is_used_without_image_io(self):
        self.assertEqual(navigation_chapters(['Ch.1/001.png', 'Ch.2/001.png'],
                                            {'starts': {'0': 7}}), ['7', '7'])
        self.assertEqual(navigation_chapters(['001.png', '002.png'],
                                            {'detected': [None, 3]}), [None, '3'])
        self.assertEqual(navigation_chapters(['001.png']), [None])


class ChapterJumpWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_hover_child_buttons_and_mouse_exit(self):
        parent = QWidget()
        parent.resize(300, 500)
        anchor = QScrollArea(parent)
        anchor.setGeometry(9, 35, 280, 440)
        menu = ChapterJump(parent, anchor)
        menu.set_chapters([(str(n), str(n)) for n in range(1, 61)])
        parent.show()
        self.addCleanup(parent.deleteLater)
        self.addCleanup(parent.close)
        self.app.processEvents()
        QTest.mouseMove(parent, QPoint(290, 10))
        QTest.mouseMove(menu, QPoint(5, 40))
        self.app.processEvents()
        self.assertTrue(menu.expanded)
        self.assertGreater(menu.width(), menu.RAIL)
        QTest.mouseMove(menu.buttons['1'], QPoint(20, 12))
        QTest.qWait(160)
        self.assertTrue(menu.expanded)
        menu.scroll.ensureWidgetVisible(menu.buttons['60'])
        self.assertGreater(menu.scroll.verticalScrollBar().value(), 0)
        QTest.mouseMove(parent, QPoint(290, 10))
        QTest.qWait(170)
        self.assertFalse(menu.expanded)
        self.assertEqual(menu.width(), menu.RAIL)
        menu.set_chapters([])
        self.assertTrue(menu.isHidden())


class ChapterJumpWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / 'output/test-workspaces'
        root.mkdir(exist_ok=True, parents=True)
        self.temp = tempfile.TemporaryDirectory(prefix='chapter-jump-', dir=root)
        self.addCleanup(self.temp.cleanup)
        directory = Path(self.temp.name)
        catalog = DevelopmentCatalog()
        self.window = MainWindow(preferences=dict(DEFAULTS), catalog=catalog,
                                 session_store=SessionStore(directory / 'session.json'))
        for cleanup in (self.window.deleteLater, self.window.timer.stop, self.window.save_timer.stop, self.window.close):
            self.addCleanup(cleanup)
        self.window.resize(1150, 700)
        self.window.show()
        image = QImage(100, 160, QImage.Format.Format_RGB32)
        image.fill(QColor('#dce1d3'))
        paths = []
        for chapter in ('00001.000', '00003.100', '00003.200', '00010.000'):
            for page in range(1, 5):
                path = directory / f'Ch.{chapter}_P{page:05d}.png'
                self.assertTrue(image.save(str(path)))
                paths.append(path)
        self.window.start_manga_batch(catalog.titles[0], paths)
        self.app.processEvents()

    def test_buttons_jump_both_panes_to_the_first_page_of_fractional_chapter(self):
        window = self.window
        self.assertEqual([button.text() for button in window.chapter_jump.buttons.values()],
                         ['Chapter 1', 'Chapter 3.1', 'Chapter 3.2', 'Chapter 10'])
        target = window.batch.jobs[8].id
        window.chapter_jump.buttons[target].click()
        self.app.processEvents()
        self.assertEqual(window.selected, target)
        self.assertEqual(window.center_scroll.verticalScrollBar().value(), window.strip_images[target].y())
        self.assertEqual(window.left_scroll.verticalScrollBar().value(), window.thumbnails[target][0].y())
        self.assertTrue(window.chapter_jump.buttons[target].isChecked())
        window.select_job(window.batch.jobs[9].id)
        self.assertTrue(window.chapter_jump.buttons[target].isChecked())

    def test_corrected_chapters_replace_names_and_clear_removes_buttons(self):
        window = self.window
        window.library_store.set_chapter_starts(window.batch.batch_id, {0: 7, 4: 8})
        window.rebuild_chapter_jump()
        self.assertEqual([button.text() for button in window.chapter_jump.buttons.values()], ['Chapter 7', 'Chapter 8'])
        window.clear_batch()
        self.assertFalse(window.chapter_jump.buttons)
        self.assertTrue(window.chapter_jump.isHidden())
