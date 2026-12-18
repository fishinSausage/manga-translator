"""Bubble cleaning: a side column whose segmentation mask covers only part of it."""
import unittest

import numpy as np

from core.image.cleaning import _complete_tall_column_mask


def mask(rows):
    """200×100 mask with the column x20–40 filled on the given rows."""
    result = np.zeros((200, 100), dtype=np.uint8)
    result[rows[0]:rows[1], 20:40] = 255
    return result


class TallColumnMaskTests(unittest.TestCase):
    def test_a_column_masked_only_at_the_top_is_completed_to_its_box(self):
        completed = _complete_tall_column_mask(mask((10, 80)), (20, 10, 40, 190))
        self.assertTrue((completed[10:190, 20:40] == 255).all())
        self.assertEqual(int(completed.sum()), 255 * 180 * 20)

    def test_a_mostly_masked_column_is_kept(self):
        original = mask((10, 150))
        self.assertIs(_complete_tall_column_mask(original, (20, 10, 40, 190)), original)

    def test_ordinary_bubbles_and_bad_boxes_are_kept(self):
        original = mask((10, 30))
        for box in ((20, 10, 80, 100), None, ("a", 0, 1, 2), (40, 10, 20, 190)):
            self.assertIs(_complete_tall_column_mask(original, box), original)

    def test_an_empty_mask_stays_empty(self):
        original = mask((0, 0))
        self.assertIs(_complete_tall_column_mask(original, (20, 10, 40, 190)), original)


if __name__ == "__main__":
    unittest.main()
