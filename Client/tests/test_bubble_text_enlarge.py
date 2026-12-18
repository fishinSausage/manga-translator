"""Bubble-text enlargement: local image processing only, no API calls or models."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication

from native_app.bubble_text import _block_parts, _diagonal_passages, _escaped_glyph, _spilled, _text_blocks, _text_lines, enlarge_bubble_text, read_image, write_png
from native_app.catalog import DevelopmentCatalog
from native_app.enlarge import FILL_SCALE, NO_BUBBLES, TextEnlargeWorker
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS, load_preferences, save_preferences
from native_app.window import MainWindow


def page_with_bubble():
    """A grey page with one outlined white bubble holding a small block of 'glyphs'."""
    page = np.full((1200, 1000, 3), 120, np.uint8)
    cv2.ellipse(page, (250, 300), (150, 200), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (250, 300), (150, 200), 0, 0, 360, (0, 0, 0), 3)
    for column in range(3):
        for row in range(4):
            x, y = 225 + column * 18, 265 + row * 20
            cv2.rectangle(page, (x, y), (x + 9, y + 12), (0, 0, 0), -1)
    return page


def page_with_full_bubble():
    """A grey page with a small outlined bubble whose two lines of 'letters' leave it no
    room to grow to 2x."""
    page = np.full((600, 600, 3), 120, np.uint8)
    cv2.ellipse(page, (300, 300), (62, 40), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (300, 300), (62, 40), 0, 0, 360, (0, 0, 0), 3)
    for left, row, letters in ((266, 280, 5), (287, 302, 2)):
        for letter in range(letters):
            x = left + letter * 14
            cv2.rectangle(page, (x, row), (x + 10, row + 15), (0, 0, 0), -1)
    return page


def page_with_diagonal_bubbles():
    page = np.full((1200, 1000, 3), 170, np.uint8)
    paper = np.zeros(page.shape[:2], np.uint8)
    for center, axes in (((560, 420), (135, 175)), ((380, 550), (115, 155))):
        cv2.ellipse(paper, center, axes, 0, 0, 360, 1, -1)
    page[paper > 0] = 255
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(page, contours, -1, (0, 0, 0), 3)
    outline = (page[:, :, 0] < 100).astype(np.uint8)
    for word, center, tops, color in (("RIGHT ONE", 560, (345, 380, 415, 450), (0, 0, 0)),
                                     ("LEFT TWO", 380, (455, 490, 525), (0, 0, 60))):
        width, height = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, .65, 1)[0]
        for top in tops:
            cv2.putText(page, word, (center - width // 2, top + height),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv2.LINE_AA)
    return page, outline


def page_with_toned_bubble(line=False):
    """A pale page with one outlined bubble filled with a dot screen, holding two lines
    of black 'letters' edged in white, as lettering on screentone is set; with line, a
    drawn line runs from the bubble's edge into the lettering."""
    page = np.full((700, 700, 3), 235, np.uint8)
    inside = np.zeros((700, 700), np.uint8)
    cv2.ellipse(inside, (350, 350), (170, 120), 0, 0, 360, 1, -1)
    tone = np.full((700, 700, 3), 185, np.uint8)
    for y in range(0, 700, 6):
        for x in range(y // 6 % 2 * 3, 700, 6):
            cv2.circle(tone, (x, y), 1, (90, 90, 90), -1)
    page[inside > 0] = tone[inside > 0]
    cv2.ellipse(page, (350, 350), (170, 120), 0, 0, 360, (0, 0, 0), 3)
    if line:
        cv2.line(page, (182, 330), (284, 334), (0, 0, 0), 2)
    for x, y in TONED_LETTERS:
        cv2.rectangle(page, (x - 3, y - 3), (x + 11, y + 16), (255, 255, 255), -1)
    for x, y in TONED_LETTERS:
        cv2.rectangle(page, (x, y), (x + 8, y + 13), (0, 0, 0), -1)
    return page


# Words of three letters: three on the first line, two on the second.
TONED_LETTERS = [(start + 11 * k, top) for top, starts in ((330, (290, 334, 378)), (352, (306, 350)))
                 for start in starts for k in range(3)]


def ink_box(page):
    """Bounding box (w, h) of dark marks strictly inside the bubble."""
    inside = np.zeros(page.shape[:2], np.uint8)
    cv2.ellipse(inside, (250, 300), (135, 185), 0, 0, 360, 1, -1)
    ys, xs = np.nonzero((cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) < 100) & inside.astype(bool))
    return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


class EnlargeImageTests(unittest.TestCase):
    def test_sideways_separated_dialogue_stays_in_distinct_blocks(self):
        lines = [(23, 41, [(283, 345)]), (43, 83, [(275, 351)]),
                 (105, 126, [(187, 276)])]
        lines += [(136 + row * 20, 155 + row * 20, [(75, 155)]) for row in range(7)]
        self.assertEqual(_text_blocks(lines), [(0, 3), (3, 10)])

    def test_rectangular_caption_with_no_background_in_its_crop_enlarges(self):
        page = np.full((600, 600, 3), 130, np.uint8)
        cv2.rectangle(page, (160, 180), (360, 330), (0, 0, 0), -1)
        cv2.rectangle(page, (163, 183), (357, 327), (255, 255, 255), -1)
        for y in (226, 252):
            cv2.putText(page, "CAPTION TEXT", (179, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 2)
        _, balloons = enlarge_bubble_text(page, 1.5, toned=False, spill=False)
        self.assertEqual([balloon.scale for balloon in balloons], [1.5])

    def test_outside_text_is_opt_in_and_keeps_the_detached_ellipsis(self):
        page = np.full((480, 640, 3), (48, 62, 135), np.uint8)
        cv2.line(page, (195, 90), (430, 370), (100, 158, 171), 28)
        for y, line in ((190, "OUTSIDE"), (221, "CAPTION")):
            for color, width in (((255, 255, 255), 8), ((0, 0, 0), 2)):
                cv2.putText(page, line, (240, y), cv2.FONT_HERSHEY_SIMPLEX, .75, color, width, cv2.LINE_AA)
        for x in (286, 294, 302):
            cv2.circle(page, (x, 239), 5, (255, 255, 255), -1)
            cv2.circle(page, (x, 239), 2, (0, 0, 0), -1)
        unchanged, original = enlarge_bubble_text(page, 1.5, toned=False)
        updated, captions = enlarge_bubble_text(page, 1.5, toned=False, outside=True)
        self.assertFalse(original)
        np.testing.assert_array_equal(unchanged, page)
        self.assertEqual([caption.scale for caption in captions], [1.5])
        np.testing.assert_array_equal(updated[:90], page[:90])
        dots = (cv2.cvtColor(updated[249:263, 275:325], cv2.COLOR_BGR2GRAY) < 35).astype(np.uint8)
        self.assertEqual(cv2.connectedComponents(dots)[0] - 1, 3)

    def test_diagonal_passages_with_overlapping_rows_keep_all_their_letters(self):
        page, outline = page_with_diagonal_bubbles()
        result, bubbles = enlarge_bubble_text(page, 1.75, toned=False)
        self.assertEqual(len(bubbles), 1)
        self.assertGreater(bubbles[0].scale, 1.)

        def texts(image):
            blue, green, red = [image[:, :, channel].astype(int) for channel in range(3)]
            black = (red < 100) & (red - green < 10) & (cv2.dilate(outline, np.ones((5, 5), np.uint8)) == 0)
            colored = (red - green > 15) & (green < 100)
            return black.astype(np.uint8), colored.astype(np.uint8)

        original_black, original_colored = texts(page)
        black, colored = texts(result)
        for before, after in ((original_black, black), (original_colored, colored)):
            self.assertEqual(cv2.connectedComponents(before, connectivity=8)[0],
                             cv2.connectedComponents(after, connectivity=8)[0])
            self.assertGreater(after.sum(), before.sum())
        self.assertFalse((cv2.dilate(black, np.ones((5, 5), np.uint8)) & colored).any())
        self.assertGreater(np.nonzero(black)[1].mean(), np.nonzero(colored)[1].mean() + 100)

    def test_one_oval_is_not_misread_as_diagonally_joined_bubbles(self):
        filled = np.zeros((600, 500), np.uint8)
        cv2.ellipse(filled, (250, 300), (200, 270), 0, 0, 360, 1, -1)
        holes = np.zeros_like(filled)
        for text, left, top in (("ONE TWO", 120, 220), ("THREE FOUR", 240, 350)):
            cv2.putText(holes, text, (left, top), cv2.FONT_HERSHEY_SIMPLEX, .5, 1, 1)
        self.assertIsNone(_diagonal_passages(holes, filled))

    def test_joined_lobes_are_split_at_the_waist_when_original_text_is_off_center(self):
        filled = np.zeros((400, 300), np.uint8)
        for center in ((150, 110), (150, 290)):
            cv2.ellipse(filled, center, (100, 100), 0, 0, 360, 1, -1)
        lines = [(35, 50, [(100, 200)]), (60, 75, [(100, 200)]),
                 (270, 285, [(100, 200)]), (295, 310, [(100, 200)])]
        upper, lower = _block_parts(lines, filled, [(0, 2), (2, 4)])
        self.assertTrue(upper[195, 150])
        self.assertFalse(upper[205, 150])
        self.assertFalse(lower[195, 150])
        self.assertTrue(lower[205, 150])
        self.assertTrue(np.all(upper ^ lower))

    def test_page_edge_reduces_enlargement_instead_of_shifting_text_sideways(self):
        page = np.full((1000, 1000, 3), 170, np.uint8)
        cv2.ellipse(page, (900, 500), (90, 120), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (900, 500), (90, 120), 0, 0, 360, (0, 0, 0), 3)
        outline = (page[:, :, 0] < 100).astype(np.uint8)
        word = "CONSCIOUSNESS."
        width, height = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0]
        cv2.putText(page, word, (900 - width // 2, 500 + height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        result, bubbles = enlarge_bubble_text(page, 1.75, toned=False)
        self.assertEqual(len(bubbles), 1)
        self.assertGreater(bubbles[0].scale, 1.)
        self.assertLess(bubbles[0].scale, 1.75)
        text = (result[:, :, 0] < 100) & (cv2.dilate(outline, np.ones((5, 5), np.uint8)) == 0)
        ys, xs = np.nonzero(text)
        self.assertAlmostEqual((xs.min() + xs.max()) / 2, 900, delta=3)
        self.assertAlmostEqual((ys.min() + ys.max()) / 2, 500, delta=3)

    def test_joined_bubbles_keep_each_passage_centered_when_the_text_spills(self):
        page = np.full((1200, 1000, 3), 120, np.uint8)
        paper = np.zeros(page.shape[:2], np.uint8)
        for center in ((500, 350), (500, 730)):
            cv2.ellipse(paper, center, (110, 160), 0, 0, 360, 1, -1)
        cv2.rectangle(paper, (480, 480), (520, 600), 1, -1)
        page[paper > 0] = 255
        contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(page, contours, -1, (0, 0, 0), 3)
        outline = (page[:, :, 0] < 100).astype(np.uint8)
        for first, count in ((318, 3), (650, 7)):
            for row in range(count):
                text = "ONE TWO SIX"
                width, height = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 1)[0]
                cv2.putText(page, text, (500 - width // 2, first + row * 26 + height),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1, cv2.LINE_AA)
        result, bubbles = enlarge_bubble_text(page, 1.75, toned=False)
        self.assertEqual([bubble.scale for bubble in bubbles], [1.75])
        text = (result[:, :, 0] < 100) & (cv2.dilate(outline, np.ones((5, 5), np.uint8)) == 0)
        for start, stop, center in ((0, 540, 350), (540, 1200, 730)):
            ys, xs = np.nonzero(text[start:stop])
            self.assertGreater(len(ys), 100)
            self.assertAlmostEqual((ys.min() + ys.max()) / 2 + start, center, delta=20)
            self.assertAlmostEqual((xs.min() + xs.max()) / 2, 500, delta=10)

    def test_spilling_joined_passages_does_not_allow_them_to_overlap(self):
        pieces = [((0, 40, 0, 50), (100., 100.)), ((100, 140, 0, 50), (100., 150.))]
        blocks = [(0, 40), (100, 140)]
        self.assertIsNone(_spilled(pieces, 1., 2., 0, 0, (500, 500), blocks))
        self.assertIsNotNone(_spilled(pieces, 1., 1.1, 0, 0, (500, 500), blocks))

    def test_detached_flecks_beside_a_glow_are_not_a_cut_off_letter(self):
        image = np.full((300, 300), 170, np.uint8)
        filled = np.ones((100, 100), np.uint8)
        holes = np.zeros_like(filled)
        holes[40:54, 8:18] = 1
        holes[40:54, 22:32] = 1
        image[100:200, 100:200] = 255
        image[100:200, 100:200][holes > 0] = 0
        # A few dark pixels of hatching sit outside the paper, near the words.
        image[140:142, 98:100] = 0
        self.assertFalse(_escaped_glyph(image, filled, holes, 100, 100, 14))
        # An actual letter running beyond the paper must still block enlargement.
        image[140:154, 95:100] = 0
        self.assertTrue(_escaped_glyph(image, filled, holes, 100, 100, 14))

    def test_short_exclamation_in_a_large_outlined_bubble_is_not_a_speck(self):
        def page(outlined=True, specks=False):
            image = np.full((1000, 1000, 3), 180, np.uint8)
            cv2.ellipse(image, (500, 500), (150, 200), 0, 0, 360, (255, 255, 255), -1)
            if outlined:
                cv2.ellipse(image, (500, 500), (150, 200), 0, 0, 360, (0, 0, 0), 3)
            if specks:
                for x in (495, 500, 505):
                    cv2.circle(image, (x, 500), 1, (0, 0, 0), -1)
            else:
                cv2.putText(image, "AH!", (487, 505), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
            return image

        source = page()
        ink = (source[450:550, 450:550, 0] < 150).sum()
        self.assertLess(ink / (np.pi * 150 * 200), .005)
        result, bubbles = enlarge_bubble_text(source, 1.75, toned=False)
        self.assertEqual([bubble.scale for bubble in bubbles], [1.75])
        self.assertFalse(np.array_equal(result, source))
        for other in (page(outlined=False), page(specks=True)):
            unchanged, bubbles = enlarge_bubble_text(other, 1.75, toned=False)
            self.assertEqual(bubbles, [])
            self.assertTrue(np.array_equal(unchanged, other))

    def test_dark_words_grow_over_dominant_faint_art_in_a_translucent_bubble(self):
        page = np.full((1000, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (450, 450), (160, 210), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (450, 450), (160, 210), 0, 0, 360, (0, 0, 0), 3)
        # Pale fabric and its folds show through the bubble, with far more area
        # than the letters, while the actual lettering stays dark and compact.
        cv2.fillPoly(page, [np.array([(340, 515), (545, 345), (540, 570), (410, 620)])], (190, 190, 190))
        cv2.line(page, (340, 515), (545, 345), (160, 160, 160), 3)
        cv2.line(page, (390, 585), (515, 445), (165, 165, 165), 2)
        cv2.putText(page, "I WISH", (390, 430), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(page, "FOR THAT.", (375, 465), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2, cv2.LINE_AA)
        result, bubbles = enlarge_bubble_text(page, 1.75, toned=False)
        self.assertEqual(len(bubbles), 1)
        self.assertAlmostEqual(bubbles[0].scale, 1.75)
        self.assertFalse(np.array_equal(result, page))
        pale = page[:, :, 0] == 190
        self.assertLess((result[:, :, 0][pale] > 240).mean(), .01)
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (450, 450), (155, 205), 0, 0, 360, 0, -1)
        self.assertTrue(np.array_equal(result[outside > 0], page[outside > 0]))

    def test_complete_text_in_a_bubble_cropped_by_one_page_edge_grows(self):
        for center, axes, text in (((300, 570), (100, 130), (300, 532)),
                                   ((300, 30), (100, 130), (300, 68)),
                                   ((30, 300), (130, 100), (68, 300)),
                                   ((570, 300), (130, 100), (532, 300))):
            with self.subTest(edge=center):
                source = np.full((600, 600, 3), 120, np.uint8)
                cv2.ellipse(source, center, axes, 0, 0, 360, (255, 255, 255), -1)
                cv2.ellipse(source, center, axes, 0, 0, 360, (0, 0, 0), 3)
                for row in (text[1] - 11, text[1] + 11):
                    for word in range(2):
                        for letter in range(3):
                            x = text[0] - 37 + word * 43 + letter * 11
                            cv2.rectangle(source, (x, row), (x + 8, row + 12), (0, 0, 0), -1)
                result, bubbles = enlarge_bubble_text(source, 1.75)
                self.assertEqual(len(bubbles), 1)
                self.assertGreater(bubbles[0].scale, 1.3)
                # The outline and surrounding art stay where they are.
                outside = np.ones(source.shape[:2], np.uint8)
                cv2.ellipse(outside, center, (axes[0] - 5, axes[1] - 5), 0, 0, 360, 0, -1)
                self.assertTrue(np.array_equal(result[outside > 0], source[outside > 0]))
                self.assertFalse(np.array_equal(result, source))

    def test_cropped_lettering_and_unoutlined_page_margins_stay_unchanged(self):
        for outlined in (False, True):
            with self.subTest(outlined=outlined):
                page = np.full((600, 600, 3), 120, np.uint8)
                cv2.ellipse(page, (300, 570), (100, 130), 0, 0, 360, (255, 255, 255), -1)
                if outlined:
                    cv2.ellipse(page, (300, 570), (100, 130), 0, 0, 360, (0, 0, 0), 3)
                for row in (577, 595):
                    for letter in range(7):
                        x = 270 + letter * 9
                        cv2.rectangle(page, (x, row), (x + 5, row + 12), (0, 0, 0), -1)
                result, bubbles = enlarge_bubble_text(page, 1.75)
                self.assertEqual(bubbles, [])
                self.assertTrue(np.array_equal(result, page))

    def test_bubble_lettering_grows_by_the_chosen_factor_and_stays_inside(self):
        page = page_with_bubble()
        before = ink_box(page)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual(len(bubbles), 1)
        self.assertAlmostEqual(bubbles[0].scale, 1.5)
        after = ink_box(result)
        self.assertAlmostEqual(after[0] / before[0], 1.5, delta=.1)
        self.assertAlmostEqual(after[1] / before[1], 1.5, delta=.1)
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (250, 300), (160, 210), 0, 0, 360, 0, -1)
        outside = outside.astype(bool)
        # Nothing outside the bubble changes, and the input image is untouched.
        self.assertTrue(np.array_equal(result[outside], page[outside]))
        self.assertTrue(np.array_equal(page, page_with_bubble()))

    def test_light_lettering_enlarges_in_both_joined_dark_balloons(self):
        page = np.full((900, 1000, 3), 130, np.uint8)
        body = np.zeros(page.shape[:2], np.uint8)
        for center, axes in (((375, 440), (90, 150)), ((502, 320), (112, 185))):
            cv2.ellipse(body, center, axes, 0, 0, 360, 1, -1)
        page[cv2.dilate(body, np.ones((5, 5), np.uint8)) > 0] = 255
        page[body > 0] = 0
        passages = ((["AND", "OVER", "THERE", "IT WAS", "WAITING"], 365, 389, 29, (70, 230, 255)),
                    (["THE", "OTHER", "SPEAKER", "WAS", "STILL HERE", "WITH US", "NOW"],
                     506, 237, 27, (255, 255, 255)))
        for lines, center, first, step, color in passages:
            for index, line in enumerate(lines):
                width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .8, 2)[0][0]
                cv2.putText(page, line, (center - width // 2, first + index * step),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2, cv2.LINE_AA)

        result, balloons = enlarge_bubble_text(page, 1.5, toned=False)
        self.assertEqual(len(balloons), 2)
        self.assertTrue(all(balloon.scale > 1.2 for balloon in balloons))
        np.testing.assert_array_equal(result[body == 0], page[body == 0])

        def light_ink(image):
            blue, _, red = image.astype(np.int16).transpose(2, 0, 1)
            lit = (red > 160) & (body > 0)
            return lit & (red - blue > 100), lit & (red - blue < 5)

        for before, after in zip(light_ink(page), light_ink(result)):
            self.assertGreater(after.sum(), before.sum())
        left, right = light_ink(result)
        self.assertFalse((cv2.dilate(left.astype(np.uint8), np.ones((3, 3), np.uint8)) & right).any())

    def test_white_edged_lettering_on_screentone_grows_over_its_tone(self):
        page = page_with_toned_bubble()
        unchanged, bubbles = enlarge_bubble_text(page, 2., toned=False)
        self.assertEqual(bubbles, [])
        self.assertTrue(np.array_equal(unchanged, page))
        result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual([bubble.scale for bubble in bubbles], [2.])
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        inner = np.zeros(gray.shape, np.uint8)
        cv2.ellipse(inner, (350, 350), (164, 114), 0, 0, 360, 1, -1)
        ink = (gray < 50) & inner.astype(bool)
        ys, xs = np.nonzero(ink)
        self.assertAlmostEqual((xs.max() - xs.min() + 1) / 119, 2., delta=.1)
        # The new lettering keeps its white edge and stays on the bubble's tone.
        outside = np.ones(gray.shape, np.uint8)
        cv2.ellipse(outside, (350, 350), (176, 126), 0, 0, 360, 0, -1)
        self.assertTrue(np.array_equal(result[outside.astype(bool)], page[outside.astype(bool)]))
        self.assertEqual(int(((gray < 50) & ~inner.astype(bool) & ~outside.astype(bool)).sum()),
                         int(((cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) < 50) & ~inner.astype(bool)
                              & ~outside.astype(bool)).sum()))
        # Where no new lettering lands, the old lettering and its white edge are gone,
        # tone in their place.
        lettering = cv2.dilate(((gray < 50) | (gray >= 250)).astype(np.uint8) & inner, np.ones((5, 5), np.uint8))
        old = np.zeros(gray.shape, np.uint8)
        for x, y in TONED_LETTERS:
            old[y - 3:y + 17, x - 3:x + 12] = 1
        uncovered = gray[(old > 0) & (lettering == 0)]
        self.assertGreater(len(uncovered), 200)
        self.assertTrue(((uncovered > 60) & (uncovered < 240)).all())

    def test_lettering_a_drawn_line_runs_into_stays_as_it_is(self):
        # Its erased spot would need the line drawn on under it.
        page = page_with_toned_bubble(line=True)
        result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual(bubbles, [])
        self.assertTrue(np.array_equal(result, page))

    def test_fill_stops_at_the_bubble_edge(self):
        # Writing not read as lines of words, here a block of columns, never spills.
        result, bubbles = enlarge_bubble_text(page_with_bubble(), 10.)
        self.assertEqual(len(bubbles), 1)
        self.assertGreater(bubbles[0].scale, 2.)
        self.assertLess(bubbles[0].scale, 10.)
        width, height = ink_box(result)
        self.assertLess(height, 2 * 185)
        self.assertLess(width, 2 * 135)

    def test_pages_without_bubbles_or_with_figures_stay_unchanged(self):
        blank = np.full((400, 300, 3), 90, np.uint8)
        figure = blank.copy()
        cv2.rectangle(figure, (50, 50), (250, 350), (255, 255, 255), -1)
        cv2.circle(figure, (150, 200), 80, (0, 0, 0), -1)   # one large dark shape, not lettering
        for page in (blank, figure):
            result, bubbles = enlarge_bubble_text(page, 2.)
            self.assertEqual(bubbles, [])
            self.assertTrue(np.array_equal(result, page))

    def test_horizontal_lines_rewrap_to_fill_a_tall_oval(self):
        page = np.full((1200, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (500, 600), (110, 210), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (500, 600), (110, 210), 0, 0, 360, (0, 0, 0), 3)
        words = []
        for line in range(2):           # two lines of three short "words"
            for word in range(3):
                x, y = 445 + word * 40, 580 + line * 22
                cv2.rectangle(page, (x, y), (x + 29, y + 12), (0, 0, 0), -1)
                words.append((x, y))
        result, bubbles = enlarge_bubble_text(page, 2.5)
        self.assertEqual(len(bubbles), 1)
        # Scaled as one block, the 110 px wide lines stop near 1.8× at the oval's sides;
        # re-wrapped, the words stack and reach 2.5× inside it, with nothing spilling.
        self.assertEqual(bubbles[0].scale, 2.5)
        dark = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) < 100
        inside = np.zeros(dark.shape, np.uint8)
        cv2.ellipse(inside, (500, 600), (105, 205), 0, 0, 360, 1, -1)
        outline = np.zeros(dark.shape, np.uint8)
        cv2.ellipse(outline, (500, 600), (110, 210), 0, 0, 360, 1, 5)
        self.assertFalse(np.any(dark & ~inside.astype(bool) & ~outline.astype(bool) & (cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) > 200)))
        _, _, stats, _ = cv2.connectedComponentsWithStats((dark & inside.astype(bool)).astype(np.uint8))
        self.assertEqual(len(stats) - 1, 6)   # every word is kept, none lost or merged

    def test_lettering_running_into_a_soft_edge_is_left_alone(self):
        page = np.full((1200, 1000, 3), 170, np.uint8)   # a light glow, no outline
        cv2.ellipse(page, (500, 600), (150, 120), 0, 0, 360, (255, 255, 255), -1)
        for word in range(4):
            cv2.rectangle(page, (480 + word * 40, 595), (509 + word * 40, 607), (0, 0, 0), -1)
        cv2.rectangle(page, (636, 595), (658, 607), (0, 0, 0), -1)   # last letter crosses the edge at x=650
        result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual(bubbles, [])
        self.assertTrue(np.array_equal(result, page))

    def test_spiky_glow_joined_to_a_white_area_on_the_page_edge_is_enlarged(self):
        page = np.full((1200, 1000, 3), 110, np.uint8)
        center, axes = (400, 500), (120, 160)
        cv2.ellipse(page, center, axes, 0, 0, 360, (255, 255, 255), -1)
        for step in range(120):   # dark spikes pointing inward all around the glow
            angle = step * 2 * np.pi / 120
            outer = (center[0] + axes[0] * np.cos(angle), center[1] + axes[1] * np.sin(angle))
            inner = (center[0] + (axes[0] - 30) * np.cos(angle), center[1] + (axes[1] - 30) * np.sin(angle))
            cv2.line(page, tuple(map(round, outer)), tuple(map(round, inner)), (0, 0, 0), 2)
        cv2.rectangle(page, (395, 655), (405, 1050), (255, 255, 255), -1)   # thin neck down to
        cv2.rectangle(page, (250, 1050), (550, 1199), (255, 255, 255), -1)  # a white shirt on the edge
        for line in range(2):
            for word in range(3):
                x, y = 345 + word * 40, 485 + line * 22
                cv2.rectangle(page, (x, y), (x + 29, y + 12), (0, 0, 0), -1)
        before = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) < 100
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual(len(bubbles), 1)
        self.assertAlmostEqual(bubbles[0].scale, 1.5)
        inside = np.zeros(before.shape, np.uint8)
        cv2.ellipse(inside, center, (axes[0] - 40, axes[1] - 40), 0, 0, 360, 1, -1)
        inside = inside.astype(bool)
        after = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) < 100
        self.assertGreater((after & inside).sum(), (before & inside).sum() * 2)
        # The spikes and the shirt stay as they were.
        self.assertTrue(np.array_equal(result[~inside], page[~inside]))

    def test_a_letter_drawn_over_a_panel_border_moves_with_its_word(self):
        page = np.full((1200, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (450, 600), (160, 110), 0, 0, 360, (255, 255, 255), -1)
        cv2.rectangle(page, (560, 0), (563, 1199), (0, 0, 0), -1)   # the panel border cuts the bubble
        for left in (330, 370, 410, 450, 490):
            cv2.rectangle(page, (left, 590), (left + 29, 602), (0, 0, 0), -1)
        cv2.rectangle(page, (530, 590), (546, 602), (0, 0, 0), -1)
        cv2.rectangle(page, (550, 590), (563, 602), (0, 0, 0), -1)   # its last letter runs into the border
        for left in (380, 420, 460):
            cv2.rectangle(page, (left, 612), (left + 29, 624), (0, 0, 0), -1)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual(len(bubbles), 1)
        self.assertGreater(bubbles[0].scale, 1.2)
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        self.assertTrue(np.all(gray[:, 560:564] < 60))                  # the border stays whole,
        self.assertFalse(np.any(gray[560:640, 556:560] < 100))          # the letter left it,
        _, _, stats, _ = cv2.connectedComponentsWithStats((gray[:, :556] < 100).astype(np.uint8))
        self.assertEqual(len(stats) - 1, 10)                            # and every mark is kept
        self.assertTrue(np.array_equal(result[:, 564:], page[:, 564:]))

    def test_tightly_spaced_words_still_rewrap_word_by_word(self):
        page = np.full((1200, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (500, 600), (120, 220), 0, 0, 360, (255, 255, 255), -1)
        # Letters a pixel apart, words a sixth of a line apart: one line too wide to grow.
        for word in range(3):
            for letter in range(4):
                left = 396 + word * 71 + letter * 17
                cv2.rectangle(page, (left, 590), (left + 15, 613), (0, 0, 0), -1)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual([bubble.scale for bubble in bubbles], [1.5])
        ink = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) < 100
        rows = np.flatnonzero(np.diff(np.concatenate(([0], ink.any(axis=1), [0])).astype(int)))
        self.assertGreater(len(rows) // 2, 1)                               # the line wrapped,
        widths = []
        for top, bottom in zip(rows[::2], rows[1::2]):
            columns = np.flatnonzero(ink[top:bottom].any(axis=0))
            breaks = np.flatnonzero(np.diff(columns) > 4)                    # at word spaces only:
            starts, ends = np.concatenate(([0], breaks + 1)), np.concatenate((breaks, [len(columns) - 1]))
            widths += list(columns[ends] - columns[starts] + 1)
        for width in widths:
            self.assertAlmostEqual(width, 67 * 1.5, delta=3)                # every word whole
        self.assertEqual(len(widths), 3)

    def test_lettering_outlined_in_white_over_art_is_left_alone(self):
        page = np.full((1000, 1000, 3), 120, np.uint8)
        cv2.rectangle(page, (300, 300), (620, 560), (255, 255, 255), -1)
        words = [(420, left) for left in (320, 406, 492, 578)] + [(456, left) for left in (340, 426, 512)]
        for letter in range(0, 72, 18):   # the last word runs off the white, outlined in white
            cv2.rectangle(page, (578 + letter - 3, 417), (578 + letter + 18, 446), (255, 255, 255), -1)
        for row, left in words:
            for letter in range(0, 72, 18):
                cv2.rectangle(page, (left + letter, row), (left + letter + 15, row + 23), (0, 0, 0), -1)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual(bubbles, [])
        self.assertTrue(np.array_equal(result, page))

    def test_glow_whose_white_runs_into_a_white_background_is_enlarged(self):
        page = np.full((1000, 1000, 3), 255, np.uint8)   # its white joins the page's own
        for degrees in np.arange(0, 360, 2.5):
            angle = np.radians(degrees)
            inner = 130 * 110 / np.hypot(110 * np.cos(angle), 130 * np.sin(angle))
            start = (round(500 + inner * np.cos(angle)), round(500 + inner * np.sin(angle)))
            end = (round(500 + (inner + 60) * np.cos(angle)), round(500 + (inner + 60) * np.sin(angle)))
            cv2.line(page, start, end, (0, 0, 0), 2, cv2.LINE_8)
        for row, lefts in ((480, (420, 475, 530)), (505, (440, 495, 550))):
            for left in lefts:
                for letter in range(0, 39, 13):
                    cv2.rectangle(page, (left + letter, row), (left + letter + 10, row + 14), (0, 0, 0), -1)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual(len(bubbles), 1)
        self.assertGreater(bubbles[0].scale, 1.2)
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (500, 500), (128, 108), 0, 0, 360, 0, -1)
        self.assertTrue(np.array_equal(result[outside > 0], page[outside > 0]))   # spikes as drawn

    def test_strokes_of_a_mouth_are_not_lettering(self):
        page = np.full((1000, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (500, 500), (60, 70), 0, 0, 360, (255, 255, 255), -1)   # a face
        cv2.ellipse(page, (502, 516), (11, 10), 0, 0, 180, (0, 0, 0), 3)           # an open mouth:
        cv2.line(page, (485, 518), (486, 525), (0, 0, 0), 3)                       # two strokes in a row
        result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual(bubbles, [])
        self.assertTrue(np.array_equal(result, page))

    def test_text_with_no_room_spills_past_its_bubble_at_the_chosen_size(self):
        page = page_with_full_bubble()
        result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual([bubble.scale for bubble in bubbles], [2.0])   # 1.2x fits inside
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (300, 300), (66, 44), 0, 0, 360, 0, -1)
        dark = (cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) < 100) & outside.astype(bool)
        self.assertGreater(dark.sum(), 200)                             # the letters spill out
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        for row in np.flatnonzero(dark.any(axis=1)):
            columns = np.flatnonzero(dark[row])
            # Paper fills in behind them: no grey page between letters of a line.
            self.assertFalse(np.any(gray[row, columns[0]:columns[-1] + 1] == 120), row)

    def test_text_still_spills_after_a_bubble_where_text_fit(self):
        page = page_with_full_bubble()
        cv2.ellipse(page, (300, 110), (150, 70), 0, 0, 360, (255, 255, 255), -1)   # a roomy bubble
        cv2.ellipse(page, (300, 110), (150, 70), 0, 0, 360, (0, 0, 0), 3)          # handled first
        for letter in range(4):
            cv2.rectangle(page, (276 + letter * 13, 103), (285 + letter * 13, 117), (0, 0, 0), -1)
        _result, bubbles = enlarge_bubble_text(page, 2.)
        self.assertEqual([(bubble.y, bubble.scale) for bubble in bubbles], [(43, 2.), (263, 2.)])
        _result, bubbles = enlarge_bubble_text(page, 2., spill=False)
        self.assertEqual(bubbles[0].scale, 2.)
        self.assertLess(bubbles[1].scale, 1.5)   # the size that fits inside

    def test_spilled_text_never_covers_another_bubble(self):
        def page(lettered):
            page = page_with_full_bubble()
            if not lettered:
                cv2.ellipse(page, (300, 300), (59, 37), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(page, (400, 250), (40, 30), 0, 0, 360, (255, 255, 255), -1)   # a neighbour where
            cv2.ellipse(page, (400, 250), (40, 30), 0, 0, 360, (0, 0, 0), 3)          # the text would spill
            for left in (390, 403):
                cv2.rectangle(page, (left, 244), (left + 7, 255), (0, 0, 0), -1)
            return page
        result, bubbles = enlarge_bubble_text(page(True), 2.)
        scales = {bubble.x: bubble.scale for bubble in bubbles}
        self.assertLess(scales[241], 2.)        # spills less, short of the neighbour
        self.assertGreater(scales[241], 1.5)    # still past the size that fits in its bubble
        self.assertEqual(scales[363], 2.)       # the neighbour still grows
        neighbour = np.zeros(result.shape[:2], np.uint8)
        cv2.ellipse(neighbour, (400, 250), (42, 32), 0, 0, 360, 1, -1)       # with its outline
        alone = enlarge_bubble_text(page(False), 2.)[0]
        self.assertTrue(np.array_equal(result[neighbour > 0], alone[neighbour > 0]))

    def test_closed_eyes_and_a_smile_never_spill_over_the_art(self):
        page = np.full((600, 600, 3), 120, np.uint8)
        cv2.ellipse(page, (300, 300), (40, 36), 0, 0, 360, (255, 255, 255), -1)   # a pale face
        cv2.ellipse(page, (283, 296), (11, 5), 0, 180, 360, (0, 0, 0), 2)          # closed eyes
        cv2.ellipse(page, (318, 299), (7, 5), 0, 180, 360, (0, 0, 0), 2)
        cv2.circle(page, (312, 307), 1, (0, 0, 0), -1)
        cv2.ellipse(page, (302, 318), (7, 4), 0, 0, 180, (0, 0, 0), 2)             # a smile
        cv2.line(page, (295, 318), (309, 318), (0, 0, 0), 2)
        result, _ = enlarge_bubble_text(page, 2.)
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (300, 300), (40, 36), 0, 0, 360, 0, -1)
        self.assertTrue(np.array_equal(result[outside > 0], page[outside > 0]))

    def test_lettering_on_pale_paper_with_art_seen_through_it_grows(self):
        page = np.full((1000, 1000, 3), 120, np.uint8)
        cv2.ellipse(page, (500, 500), (190, 140), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (500, 500), (190, 140), 0, 0, 360, (0, 0, 0), 3)
        cv2.line(page, (470, 400), (470, 600), (185, 185, 185), 1)   # a faint line of art behind
        for row in (476, 500):                                       # two lines of four words
            for word in range(4):
                for letter in range(3):
                    left = 404 + word * 50 + letter * 13
                    cv2.rectangle(page, (left, row), (left + 9, row + 13), (0, 0, 0), -1)
        result, bubbles = enlarge_bubble_text(page, 1.5)
        self.assertEqual([bubble.scale for bubble in bubbles], [1.5])
        # The art stays where no lettering lands.
        for rows in (slice(400, 440), slice(560, 600)):
            self.assertTrue(np.array_equal(result[rows, 470], page[rows, 470]))

    def test_small_lettering_in_a_large_bubble_grows_but_a_mark_to_one_side_does_not(self):
        def page(left):
            page = np.full((1000, 1000, 3), 120, np.uint8)
            cv2.ellipse(page, (500, 500), (200, 150), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(page, (500, 500), (200, 150), 0, 0, 360, (0, 0, 0), 3)
            for row in (490, 504):                  # two lines of three words, under 1% of the white
                for word in range(3):
                    for letter in range(3):
                        x = left + word * 30 + letter * 7
                        cv2.rectangle(page, (x, row), (x + 4, row + 7), (0, 0, 0), -1)
            return page
        self.assertEqual([bubble.scale for bubble in enlarge_bubble_text(page(460), 1.5)[1]], [1.5])
        self.assertEqual(enlarge_bubble_text(page(318), 1.5)[1], [])

    def test_a_kerned_letter_stays_with_its_word(self):
        holes = np.zeros((60, 200), np.uint8)
        holes[10:30, 10:60] = 1      # letters set touching, then a letter a kerned gap off
        holes[10:30, 65:78] = 1
        holes[36:56, 10:40] = 1      # a line with letters two pixels apart
        holes[36:56, 42:72] = 1
        holes[36:56, 74:90] = 1
        self.assertEqual(_text_lines(holes), [(10, 30, [(10, 78)]), (36, 56, [(10, 90)])])

    def test_small_lettering_keeps_a_wider_letter_gap_in_its_word(self):
        # "IS FINAL." 14 pixels tall: letters 1 to 3 pixels apart, the word space 8.
        holes = np.zeros((36, 89), np.uint8)
        for left, right in ((11, 13), (15, 26), (34, 44), (46, 47), (50, 58), (59, 69), (71, 78)):
            holes[11:25, left:right] = 1
        self.assertEqual(_text_lines(holes), [(11, 25, [(11, 26), (34, 78)])])

    def test_unicode_paths_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "페이지 一.png"
            write_png(path, page_with_bubble())
            self.assertTrue(np.array_equal(read_image(path), page_with_bubble()))


class EnlargeWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="manga-enlarge-tests-", dir=root)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.images = []
        for name, page in (("001.png", page_with_bubble()), ("002.png", np.full((300, 200, 3), 90, np.uint8))):
            write_png(self.directory / name, page)
            self.images.append(self.directory / name)

    def worker(self, jobs, scale, parent=None, toned=True, *, outside=False):
        self.toned = toned
        worker = TextEnlargeWorker(jobs, scale, parent, toned=toned, outside=outside)
        worker.directory = self.directory / "runs" / "enlarge"
        return worker

    def test_enlarge_mode_needs_no_api_key_and_exports_enlarged_pages(self):
        catalog = DevelopmentCatalog()
        window = MainWindow(preferences=dict(DEFAULTS), session_store=SessionStore(self.directory / "session.json"),
                            catalog=catalog, enlarge_worker_factory=self.worker)
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.save_timer.stop)
        self.addCleanup(window.timer.stop)
        window.start_manga_batch(catalog.search("rain")[0], self.images)
        self.assertEqual(window.panel_mode.text(), "Translate batch")
        self.assertTrue(window.model_row.isVisibleTo(window) and not window.size_row.isVisibleTo(window))
        self.assertFalse(window.toned_choice.isVisibleTo(window))
        with patch("native_app.window.save_preferences") as save:
            window.mode_actions[True].trigger()
        self.assertEqual(save.call_args.args[0]["panel_mode"], "enlarge")
        self.assertEqual(window.panel_mode.text(), "Enlarge bubble text")
        self.assertTrue(window.size_row.isVisibleTo(window) and not window.model_row.isVisibleTo(window))
        self.assertTrue(window.toned_choice.isVisibleTo(window) and window.toned_choice.isChecked())
        self.assertEqual(window.translate.text(), "Enlarge text")
        self.assertFalse(window.preferences["api_key"])
        window.start_batch()   # no settings dialog: nothing here needs a key
        self.assertTrue(self.toned)
        self.assertTrue(window.worker.wait(10000))
        self.app.processEvents()
        jobs = window.batch.jobs
        self.assertFalse(window.batch.running)
        self.assertEqual([job.status for job in jobs], ["complete", "complete"])
        self.assertTrue(all(job.enlarged and Path(job.output).is_file() for job in jobs))
        self.assertEqual((jobs[0].warnings, jobs[1].warnings), ([], [NO_BUBBLES]))
        self.assertEqual(jobs[0].tokens + jobs[1].tokens, 0)
        self.assertIn("2 enlarged", window.notice.text())
        self.assertEqual(window.translate.text(), "All pages finished")
        self.assertTrue(window.panel_mode.isEnabled())
        destination = self.directory / "enlarged.zip"
        window.batch.export_zip(destination)
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(sorted(archive.namelist()), ["001_enlarged.png", "002_enlarged.png"])
        window.save_session()
        restored = SessionStore(self.directory / "session.json").load()[0]
        self.assertTrue(all(job.enlarged for job in restored.jobs))
        # Chapter detection after a finished batch must not look for OCR text: that
        # loads the translation pipeline and froze the window for seconds.
        with patch("native_app.chapters.page_texts") as page_texts:
            self.assertEqual(len(window.library_store.page_chapters(window.batch.batch_id)), 2)
        page_texts.assert_not_called()
        window.close()

    def test_fill_each_bubble_keeps_text_inside_its_bubble(self):
        page = page_with_full_bubble()
        source = self.directory / "full.png"
        write_png(source, page)
        outside = np.ones(page.shape[:2], np.uint8)
        cv2.ellipse(outside, (300, 300), (66, 44), 0, 0, 360, 0, -1)
        outside = outside.astype(bool)
        results = {}
        for scale in (2., FILL_SCALE):
            worker = self.worker([SimpleNamespace(id=f"page-{scale}", input_source=str(source))], scale)
            worker.run()
            results[scale] = read_image(next((worker.directory / "enlarged").glob(f"page-{scale}-*.png")))
        # Up to 2x spills as a last resort; Fill each bubble grows the text as far as
        # the bubble allows and changes nothing outside it.
        self.assertFalse(np.array_equal(results[2.][outside], page[outside]))
        self.assertTrue(np.array_equal(results[FILL_SCALE][outside], page[outside]))
        self.assertFalse(np.array_equal(results[FILL_SCALE], page))

    def test_text_size_options_and_saved_values(self):
        window = self.window_with(dict(DEFAULTS))
        self.assertEqual([window.size_choice.itemText(index) for index in range(window.size_choice.count())],
                         ["Up to 1.25×", "Up to 1.5×", "Up to 1.75×", "Fill each bubble"])
        for saved, expected in ((1.25, 1.25), (1.5, 1.5), (2., 1.75)):
            self.assertEqual(self.window_with(dict(DEFAULTS, enlarge_scale=saved)).size_choice.currentData(), expected)

    def test_changing_size_restarts_a_saved_batch_from_its_originals(self):
        preferences = dict(DEFAULTS, panel_mode="enlarge", enlarge_scale=1.75)
        window = self.window_with(preferences.copy())
        window.start_manga_batch(DevelopmentCatalog().search("rain")[0], self.images)
        batch_id = window.batch.batch_id
        first, second = window.batch.jobs
        old_output = self.directory / "old-result.png"
        write_png(old_output, np.full((300, 200, 3), 45, np.uint8))
        first.status, first.output, first.enlarged = "complete", str(old_output), True
        second.status = "failed"
        window.save_session()
        window.close()

        reopened = self.window_with(preferences.copy())
        self.app.processEvents()
        reopened.enlarge_worker_factory = self.worker
        self.assertEqual(reopened.batch.enlarge_scale, 1.75)  # old snapshot uses the saved dropdown size
        self.assertEqual(reopened.translate.text(), "Enlarge remaining")
        with patch("native_app.window.save_preferences"):
            reopened.size_choice.setCurrentIndex(reopened.size_choice.findData(1.25))
            self.assertEqual(reopened.translate.text(), "Restart enlargement")
            self.assertEqual(reopened.batch.jobs[0].output, str(old_output))
            reopened.size_choice.setCurrentIndex(reopened.size_choice.findData(1.75))
            self.assertEqual(reopened.translate.text(), "Enlarge remaining")
            reopened.size_choice.setCurrentIndex(reopened.size_choice.findData(1.25))
        reopened.translate.click()
        self.assertEqual([path for _, path in reopened.worker.jobs], self.images)
        self.assertEqual(reopened.worker.max_scale, 1.25)
        self.assertTrue(reopened.worker.wait(10000))
        self.app.processEvents()
        self.assertEqual(reopened.batch.batch_id, batch_id)
        self.assertEqual([job.status for job in reopened.batch.jobs], ["complete", "complete"])
        self.assertNotEqual(reopened.batch.jobs[0].output, str(old_output))
        self.assertEqual(reopened.translate.text(), "All pages finished")
        reopened.save_session()
        saved = SessionStore(self.directory / "session.json").load()[0]
        self.assertEqual(saved.enlarge_scale, 1.25)
        with patch("native_app.window.save_preferences"):
            reopened.size_choice.setCurrentIndex(reopened.size_choice.findData(FILL_SCALE))
        self.assertEqual(reopened.translate.text(), "Restart enlargement")
        self.assertTrue(reopened.translate.isEnabled())

    def test_cancel_stops_pages_running_in_other_processes(self):
        source = self.directory / "full.png"
        write_png(source, page_with_full_bubble())
        jobs = [SimpleNamespace(id=f"{number:03}", input_source=str(source)) for number in range(60)]
        worker = TextEnlargeWorker(jobs, FILL_SCALE, processes=2)
        worker.directory = self.directory / "runs" / "cancel"
        finished, results = [], []

        def event(payload):
            if payload["kind"] == "finished":
                finished.append(payload)
                worker.cancel()
        worker.event.connect(event)
        worker.completed.connect(results.append)
        worker.run()
        self.assertEqual([page["status"] for page in finished], ["complete"])
        self.assertTrue(results[0]["cancelled"])
        self.assertNotIn("error", results[0])

    def window_with(self, preferences):
        window = MainWindow(preferences=preferences, catalog=DevelopmentCatalog(),
                            session_store=SessionStore(self.directory / "session.json"))
        for cleanup in (window.deleteLater, window.save_timer.stop, window.timer.stop, window.close):
            self.addCleanup(cleanup)
        return window

    def test_last_mode_and_text_size_are_remembered(self):
        path = self.directory / "settings.json"
        window = self.window_with(dict(DEFAULTS))
        with patch("native_app.window.save_preferences",
                   side_effect=lambda values: save_preferences(values, path)):
            window.mode_actions[True].trigger()
            for scale in (1.25, FILL_SCALE, 1.5):
                window.size_choice.setCurrentIndex(window.size_choice.findData(scale))
                self.assertEqual(load_preferences(path)["enlarge_scale"], scale)
            window.toned_choice.setChecked(False)
            window.outside_choice.setChecked(True)
        saved = load_preferences(path)
        self.assertEqual((saved["panel_mode"], saved["enlarge_scale"], saved["enlarge_toned"]),
                         ("enlarge", 1.5, False))
        reopened = self.window_with(saved)
        self.assertTrue(reopened.enlarge_mode)
        self.assertEqual(reopened.panel_mode.text(), "Enlarge bubble text")
        self.assertEqual((reopened.size_row.isHidden(), reopened.model_row.isHidden()), (False, True))
        self.assertEqual(reopened.size_choice.currentData(), 1.5)
        self.assertFalse(reopened.toned_choice.isChecked())
        self.assertTrue(reopened.outside_choice.isChecked())
        # Exactly one of the two menu items shows the drawn checkmark.
        checked = [action.text() for action in reopened.mode_actions.values()
                   if action.icon().pixmap(18).toImage().pixelColor(9, 13).alpha()]
        self.assertEqual(checked, ["Enlarge bubble text"])
        # Saving the settings dialog keeps the panel choice.
        from native_app.window import SettingsDialog
        self.assertEqual({key: SettingsDialog(saved).values()[key] for key in ("panel_mode", "enlarge_toned")},
                         dict(panel_mode="enlarge", enlarge_toned=False))


if __name__ == "__main__":
    unittest.main()
