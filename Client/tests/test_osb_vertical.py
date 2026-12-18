"""Outside-bubble captions in tall narrow columns stay vertical regardless of length."""
from types import SimpleNamespace
import unittest

from core.pipeline import _osb_should_use_vertical_stack


def config(max_chars=35):
    return SimpleNamespace(outside_text=SimpleNamespace(
        osb_auto_vertical=True, osb_vertical_aspect_ratio=1.45, osb_vertical_max_chars=max_chars))


def decide(width, height, characters, max_chars=35):
    text = "가" * characters
    return _osb_should_use_vertical_stack({}, text, config(), max_chars, layout_bbox=(0, 0, width, height))[0]


class TallColumnTests(unittest.TestCase):
    def test_tall_narrow_columns_stay_vertical_for_short_and_long_captions(self):
        # 004.jpg's side caption is about 70 characters; the shorter one about 33.
        for characters in (10, 33, 70, 200):
            with self.subTest(characters=characters):
                self.assertTrue(decide(45, 700, characters))

    def test_moderately_tall_regions_keep_the_character_limit(self):
        self.assertTrue(decide(100, 200, 35))
        self.assertFalse(decide(100, 200, 36))
        self.assertFalse(decide(200, 200, 10))

    def test_disabled_auto_vertical_is_respected(self):
        disabled = config()
        disabled.outside_text.osb_auto_vertical = False
        self.assertFalse(_osb_should_use_vertical_stack({}, "가" * 70, disabled, 35,
                                                        layout_bbox=(0, 0, 45, 700))[0])


if __name__ == "__main__":
    unittest.main()
