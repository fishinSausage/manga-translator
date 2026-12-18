"""Overlay mode: captions on plain backgrounds get a patch of that background."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.osb_overlay import overlay_backing, render_overlay_text


def page(background, size=(200, 300)):
    return np.full((size[1], size[0], 3), background, dtype=np.uint8)


def lettering(pixels, box, colour):
    """Strokes covering about a third of the box, like a column of text."""
    x0, y0, x1, y1 = box
    for y in range(y0 + 2, y1 - 2, 6):
        pixels[y:y + 2, x0 + 3:x1 - 3] = colour
    return pixels


BOX = (60, 40, 100, 260)


class OverlayBackingTests(unittest.TestCase):
    def test_a_caption_on_black_gets_a_black_patch(self):
        image = Image.fromarray(lettering(page(12), BOX, 240))
        patch_box, colour = overlay_backing(image, BOX)
        self.assertEqual((patch_box, colour), ((58, 38, 102, 262), (12, 12, 12)))

    def test_rule_lines_beside_a_margin_column_do_not_count_as_artwork(self):
        pixels = lettering(page(255), BOX, 0)
        pixels[:, 55:57] = 0   # Rules left and right of the column.
        pixels[:, 104:107] = 90
        self.assertEqual(overlay_backing(Image.fromarray(pixels), BOX)[1], (255, 255, 255))

    def test_text_over_artwork_keeps_the_original_pixels(self):
        pixels = page(255)
        pixels[:, :] = np.random.default_rng(1).integers(0, 256, pixels.shape[:2], dtype=np.uint8)[..., None]
        pixels[BOX[1]:BOX[3], BOX[0]:BOX[2]] = 255
        lettering(pixels, BOX, 0)
        self.assertIsNone(overlay_backing(Image.fromarray(pixels), BOX))

    def test_a_badge_in_another_colour_than_its_surroundings_is_left(self):
        pixels = page(255)
        pixels[BOX[1]:BOX[3], BOX[0]:BOX[2]] = 0
        self.assertIsNone(overlay_backing(Image.fromarray(lettering(pixels, BOX, 255)), BOX))


class OverlayRenderTests(unittest.TestCase):
    def render(self, tag):
        config = SimpleNamespace(rendering=SimpleNamespace(font_dir="fonts"),
            outside_text=SimpleNamespace(osb_min_font_size=8, osb_max_font_size=20, osb_font_dir=""))
        image = Image.fromarray(lettering(page(12), BOX, 240))
        item = dict(bbox=list(BOX), render_tag=tag, is_dark_text=False)
        with patch("core.text.text_renderer.render_text_skia", side_effect=lambda target, *a, **k: target.copy()):
            result = render_overlay_text(image, "번역", item, config)
        return np.asarray(result)[BOX[1]:BOX[3], BOX[0]:BOX[2]], item

    def test_captions_are_drawn_on_the_patch_in_a_contrasting_colour(self):
        area, item = self.render("ON")
        self.assertTrue((area == 12).all())
        self.assertTrue(item["is_dark_text"])

    def test_sound_effects_keep_the_original_lettering(self):
        area, item = self.render("SFX")
        self.assertTrue((area == 240).any())
        self.assertFalse(item["is_dark_text"])


if __name__ == "__main__":
    unittest.main()
