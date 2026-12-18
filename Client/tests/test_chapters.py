"""Chapter detection from Japanese names and title text, batch headings and chapter progress."""
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt6.QtWidgets import QApplication
from native_app import chapters
from native_app.library_store import LibraryEntry, LibraryStore
from native_app.manga_details import batch_heading
from native_app.state import BatchState, ImageJob


class ChapterRuleTests(unittest.TestCase):
    def test_names_and_titles_in_japanese_and_scan_styles(self):
        for text, expected in [('第12話', 12), ('第十二話', 12), ('第二十三話', 23), ('第百二回', 102),
                               ('第３章', 3), ('１２話', 12), ('Chapter 12', 12), ('ch_012', 12),
                               ('One Piece v01 c003 p012', 3), ('Ep.7', 7)]:
            with self.subTest(text=text):
                self.assertEqual(chapters.find_chapter(text), expected)
        for text in ['001', 'pic01', 'page_12', 'scan']:
            with self.subTest(text=text):
                self.assertIsNone(chapters.find_chapter(text))

    def test_folder_names_are_used_when_page_files_are_numbered(self):
        self.assertEqual(chapters.chapter_from_path(Path('ワンピース/第5話/001.png')), 5)
        self.assertIsNone(chapters.chapter_from_path(Path('Downloads/scan/001.png')))

    def test_names_win_and_fill_following_pages(self):
        pages = [('c010/001.png', []), ('c010/002.png', []), ('c011/001.png', ['第99話'])]
        self.assertEqual(chapters.detect_chapters(pages), [10, 10, 11])

    def test_title_text_starts_chapters_and_dialogue_mentions_are_ignored(self):
        pages = [('001.png', ['表紙']), ('002.png', ['第12話', '冒険']), ('003.png', ['第3話で話したことを覚えている？']),
                 ('004.png', ['第3話']), ('005.png', ['第十三話'])]
        self.assertEqual(chapters.detect_chapters(pages), [None, 12, 12, 12, 13])

    def test_chapter_counts_only_when_its_last_page_is_translated(self):
        pages = [12, 12, 13, 13]
        self.assertEqual(chapters.chapters_translated(pages, [0, 1, 2]), {12})
        self.assertEqual(chapters.chapters_translated(pages, [3]), {13})
        self.assertEqual(chapters.chapter_label(pages), 'Chapters 12–13')
        self.assertEqual(chapters.chapter_label([None, 7]), 'Chapter 7')
        self.assertEqual(chapters.chapters_from_starts({1: 4, 3: 5}, 4), [None, 4, 4, 5])


class BatchChapterStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = LibraryStore(self.directory / 'library')
        batch = BatchState(manga=dict(id='30013', title='One Piece', source='server'), created_at=1764900000.)
        for number, name in enumerate(['第1話/001.png', '第1話/002.png', '第2話/001.png'], 1):
            source = self.directory / 'uploads' / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b'image')
            batch.jobs.append(ImageJob(f'{number:06d}', source))
        self.batch_id = batch.batch_id
        self.store.session(self.batch_id).save(batch, None, {})

    def test_entry_has_chapters_and_creation_time_and_corrections_replace_detection(self):
        entry = self.store.entries('30013')[0]
        self.assertEqual((entry.chapters, entry.created_at), ('Chapters 1–2', 1764900000.))
        self.assertEqual(self.store.page_chapters(self.batch_id), [1, 1, 2])
        self.store.set_chapter_starts(self.batch_id, {0: 7})
        self.assertEqual(self.store.page_chapters(self.batch_id), [7, 7, 7])
        self.assertEqual(self.store.entries('30013')[0].chapters, 'Chapter 7')
        self.store.set_chapter_starts(self.batch_id, None)
        self.assertEqual(self.store.page_chapters(self.batch_id), [1, 1, 2])

    def test_heading_shows_chapter_or_batch_number_with_date(self):
        entry = LibraryEntry('a' * 32, 'One Piece', '', '', created_at=1764900000., chapters='Chapter 3')
        self.assertRegex(batch_heading(entry, 2), r'^Chapter 3 · \d{4}-\d{2}-\d{2} \d{2}:\d{2}$')
        plain = LibraryEntry('a' * 32, 'One Piece', '', '', created_at=1764900000.)
        self.assertRegex(batch_heading(plain, 2), r'^Batch 2 · \d{4}-\d{2}-\d{2} \d{2}:\d{2} · No chapter detected$')
