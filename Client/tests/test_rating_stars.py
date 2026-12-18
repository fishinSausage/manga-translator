"""History cards draw their star line as shapes, so a missing half-star glyph cannot show as a box."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem

from native_app.library_ui import MangaShelf, StarLineDelegate, rating_stars


class RatingStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def paint(self, subtitle):
        """Paints one card; returns (text the style drew, number of star polygons)."""
        shelf = MangaShelf("History", "empty")
        shelf.set_entries([("batch", "After the Rain", "", subtitle)])
        gallery = shelf.gallery
        delegate = gallery.itemDelegate()
        self.assertIsInstance(delegate, StarLineDelegate)
        option = QStyleOptionViewItem()
        gallery.initViewItemOption(option)
        option.rect = QRect(0, 0, 166, 242)
        drawn, polygons = [], []
        style_class = type(gallery.style())  # Qt hands back a QStyle subclass, e.g. QCommonStyle
        original = style_class.drawControl

        def draw(style, element, item_option, painter, widget=None):
            if element == QStyle.ControlElement.CE_ItemViewItem:
                drawn.append(item_option.text)
            return original(style, element, item_option, painter, widget)

        image = QImage(166, 242, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        try:
            with patch.object(style_class, "drawControl", draw), \
                    patch.object(QPainter, "drawPolygon", lambda own, *args: polygons.append(args)):
                delegate.paint(painter, option, gallery.model().index(0, 0))
        finally:
            painter.end()
        return drawn, len(polygons)

    def test_stars_are_drawn_as_shapes_not_text(self):
        drawn, polygons = self.paint(rating_stars(9))
        self.assertEqual(drawn, ["After the Rain\u2028\u00a0"])  # the star line is left blank for the shapes
        self.assertEqual(polygons, 6)  # 4 full stars, then a half star's fill and outline

    def test_empty_stars_are_outlines_and_unrated_stays_text(self):
        self.assertEqual(self.paint(rating_stars(0)), (["After the Rain\u2028\u00a0"], 5))
        self.assertEqual(self.paint(rating_stars(None)), ([], 0))  # plain text, drawn the usual way


if __name__ == "__main__":
    unittest.main()
