"""Library home and title search for opening details or associating dropped images."""
import math
import os

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QImageReader, QPainter, QPalette, QPixmap, QPolygonF
from PyQt6.QtWidgets import (QButtonGroup, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout,
    QWidget, QFrame, QMenu)


LIBRARY_STYLE = """
QWidget#libraryHome { background: #161b26; color: #edf1fa; }
QWidget#libraryHome QLabel { color: #edf1fa; background: transparent; }
QWidget#libraryHome QLabel#libraryHeading { font-size: 28px; font-weight: 600; }
QWidget#libraryHome QLabel#libraryMuted { color: #a5b1c6; }
QWidget#libraryHome QFrame#libraryShelf { background: #1d2432; border: 1px solid #303b50; border-radius: 10px; }
QWidget#libraryHome QLabel#shelfHeading { font-size: 17px; font-weight: 600; }
QWidget#libraryHome QListWidget { background: #1d2432; color: #edf1fa; border: none; outline: none; }
QWidget#libraryHome QListWidget::item { background: #161b26; border: 1px solid transparent; border-radius: 5px; padding: 3px; }
QWidget#libraryHome QListWidget::item:hover { background: #263146; }
QWidget#libraryHome QListWidget::item:selected { background: #263146; border-color: #8b9dff; }
QWidget#libraryHome QPushButton { background: #687dee; color: white; border: none; padding: 11px 17px; border-radius: 7px; font-weight: 600; }
QWidget#libraryHome QPushButton:hover { background: #7e90ff; }
QWidget#libraryHome QPushButton:disabled { background: #303b60; color: #8b96b4; }
QWidget#libraryHome QPushButton#shelfArrow { background: #263146; color: #edf1fa; border: 1px solid #3b4860; padding: 3px; }
QWidget#libraryHome QPushButton#shelfArrow:disabled { background: #1d2433; color: #5f6a83; border-color: #2a3447; }
QWidget#libraryHome QPushButton#recommenderMode { background: #263146; color: #a5b1c6; border: 1px solid #3b4860; padding: 8px 12px; }
QWidget#libraryHome QPushButton#recommenderMode:checked { background: #2f6f5b; color: white; border-color: #58c39b; }
QWidget#libraryHome QScrollBar:horizontal { background: #161b26; height: 12px; }
QWidget#libraryHome QScrollBar::handle:horizontal { background: #45516b; border-radius: 5px; min-width: 30px; }
QWidget#libraryHome QScrollBar::add-line:horizontal, QWidget#libraryHome QScrollBar::sub-line:horizontal { width: 0; }
"""


COVER_CACHE = {}       # (path, modified, size, width, height) -> QIcon
COVER_CACHE_SIZE = 600


def cover_icon(path, title, bounds=QSize(142, 190)):
    """The cover scaled into bounds; switching libraries reuses covers already decoded."""
    try:
        stat = os.stat(path) if path else None
    except (OSError, TypeError, ValueError):
        stat = None
    key = (str(path), stat.st_mtime_ns, stat.st_size, bounds.width(), bounds.height()) if stat else None
    if key in COVER_CACHE:
        return COVER_CACHE[key]
    icon = _read_cover(path, title, bounds)
    if key is not None:
        if len(COVER_CACHE) >= COVER_CACHE_SIZE:
            COVER_CACHE.pop(next(iter(COVER_CACHE)))
        COVER_CACHE[key] = icon
    return icon


def _read_cover(path, title, bounds):
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(size.scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if not image.isNull():
            return QIcon(QPixmap.fromImage(image))
    # Genuine empty library entries stay empty; sample recommendations have covers.
    pixmap = QPixmap(bounds)
    pixmap.fill(QColor("#263146"))
    painter = QPainter(pixmap)
    painter.setPen(QColor("#a5b1c6"))
    painter.setFont(QFont("Roboto", 14, QFont.Weight.DemiBold))
    painter.drawText(pixmap.rect().adjusted(12, 12, -12, -12),
                     Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, title)
    painter.end()
    return QIcon(pixmap)


STAR_GLYPHS = {"★": 2, "⯪": 1, "☆": 0}  # points per star: full, half, empty


def star_shape(center, radius):
    """A five-pointed star polygon, point up."""
    return QPolygonF([QPointF(center.x() + (radius if i % 2 == 0 else radius * 0.45) * math.sin(i * math.pi / 5),
                              center.y() - (radius if i % 2 == 0 else radius * 0.45) * math.cos(i * math.pi / 5))
                      for i in range(10)])


class StarLineDelegate(QStyledItemDelegate):
    """Draws a card's star line as shapes: not every Windows font has the half star (U+2BEA)."""

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        # Qt hands the text over with each newline turned into U+2028, the line separator.
        title, separator, stars = opt.text.replace("\u2028", "\n").rpartition("\n")
        if not separator or len(stars) != 5 or any(glyph not in STAR_GLYPHS for glyph in stars):
            return super().paint(painter, option, index)
        # Keep the two-line layout: a no-break space holds the line the stars go on (a plain one collapses).
        opt.text = title + "\u2028\u00a0"
        widget = opt.widget
        style = widget.style() if widget is not None else None
        if style is None:
            return super().paint(painter, option, index)
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        text = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, widget)
        metrics = opt.fontMetrics
        line = QRectF(text.left(), text.top() + metrics.lineSpacing(), text.width(), metrics.height())
        size = metrics.ascent() * 0.95
        gap = size * 0.12
        left = line.center().x() - (5 * size + 4 * gap) / 2
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        color = opt.palette.color(QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for number, glyph in enumerate(stars):
            center = QPointF(left + number * (size + gap) + size / 2, line.center().y())
            shape = star_shape(center, size / 2)
            painter.setPen(Qt.PenStyle.NoPen)
            if STAR_GLYPHS[glyph]:
                painter.save()
                if STAR_GLYPHS[glyph] == 1:  # the left half filled
                    painter.setClipRect(QRectF(center.x() - size, center.y() - size, size, 2 * size))
                painter.setBrush(color)
                painter.drawPolygon(shape)
                painter.restore()
            if STAR_GLYPHS[glyph] < 2:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(color)
                painter.drawPolygon(shape)
        painter.restore()


class MangaShelf(QFrame):
    entryActivated = pyqtSignal(str)

    def __init__(self, title, empty_text, parent=None):
        super().__init__(parent)
        self.setObjectName("libraryShelf")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 12)
        header = QHBoxLayout()
        self.header = header
        heading = QLabel(title)
        self.heading = heading
        heading.setObjectName("shelfHeading")
        header.addWidget(heading)
        header.addStretch()
        self.gallery = QListWidget()
        self.gallery.setAccessibleName(title)
        self.columns = None  # None: one scrolling row; a number: that many per row, fitted to the width
        self.arrows = []
        for direction, text in ((-1, "‹"), (1, "›")):
            button = QPushButton(text)
            button.setObjectName("shelfArrow")
            button.setFixedSize(28, 28)
            button.setAccessibleName(f"Scroll {title.lower()} {'left' if direction < 0 else 'right'}")
            button.clicked.connect(lambda checked=False, step=direction: self.scroll(step))
            header.addWidget(button)
            self.arrows.append(button)
        layout.addLayout(header)
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setMovement(QListWidget.Movement.Static)
        self.gallery.setFlow(QListWidget.Flow.LeftToRight)
        self.gallery.setWrapping(False)
        self.gallery.setWordWrap(False)
        self.gallery.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.gallery.setItemDelegate(StarLineDelegate(self.gallery))
        self.gallery.setIconSize(QSize(142, 190))
        self.gallery.setGridSize(QSize(166, 242))
        self.gallery.setSpacing(7)
        self.gallery.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.gallery.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.gallery.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.gallery.setMinimumHeight(263)
        self.gallery.itemClicked.connect(self.activate)
        self.gallery.itemActivated.connect(self.activate)
        self.gallery.viewport().installEventFilter(self)
        layout.addWidget(self.gallery)
        self.empty = QLabel(empty_text, self.gallery.viewport())
        self.empty.setObjectName("libraryMuted")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        overlay = QVBoxLayout(self.gallery.viewport())
        overlay.addWidget(self.empty)
        self._entries = None

    def set_columns(self, columns):
        """Lay the entries out as rows of `columns` that fill the width, or as one scrolling row (None)."""
        self.columns = columns
        grid = columns is not None
        self.gallery.setWrapping(grid)
        self.gallery.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if grid
                                                  else Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        for button in self.arrows:
            button.setVisible(not grid)
        if not grid:
            self.gallery.setIconSize(QSize(142, 190))
            self.gallery.setGridSize(QSize(166, 242))
            self.gallery.setMaximumHeight(16777215)
            self.gallery.setMinimumHeight(263)
        self.fit_columns()

    def fit_columns(self):
        if self.columns is None:
            return
        cell = max(60, self.gallery.viewport().width() // self.columns)
        # Covers keep their 142 x 190 shape and are never drawn larger than that.
        width = min(142, cell - 24)
        icon = QSize(width, round(width * 190 / 142))
        self.gallery.setIconSize(icon)
        self.gallery.setGridSize(QSize(cell, icon.height() + 52))
        rows = max(1, -(-self.gallery.count() // self.columns))
        height = rows * (icon.height() + 52) + 2 * self.gallery.frameWidth() + 4
        self.gallery.setMinimumHeight(height)
        self.gallery.setMaximumHeight(height)

    def eventFilter(self, watched, event):
        # The list's viewport gets its new width last, so fit the grid on the viewport's resize.
        if watched is self.gallery.viewport() and event.type() == QEvent.Type.Resize:
            self.fit_columns()
        return super().eventFilter(watched, event)

    def scroll(self, direction):
        bar = self.gallery.horizontalScrollBar()
        bar.setValue(bar.value() + direction * max(166, self.gallery.viewport().width() // 2))

    def activate(self, item):
        self.entryActivated.emit(item.data(Qt.ItemDataRole.UserRole))

    def set_entries(self, entries):
        entries = tuple(entries)
        if entries == self._entries:
            return
        if (self._entries and len(entries) == len(self._entries)
                and all(old[:3] == new[:3] for old, new in zip(self._entries, entries))):
            # Chapter progress changes frequently. Keep the covers and selection in place.
            for index, (_, title, _, subtitle) in enumerate(entries):
                if subtitle != self._entries[index][3]:
                    item = self.gallery.item(index)
                    label = f"{title}\n{subtitle}" if subtitle else title
                    item.setText(label)
                    item.setToolTip(label)
            self._entries = entries
            return
        self._entries = entries
        scroll = self.gallery.horizontalScrollBar().value()
        self.gallery.clear()
        for entry_id, title, cover, subtitle in entries:
            label = f"{title}\n{subtitle}" if subtitle else title
            item = QListWidgetItem(cover_icon(cover, title), label)
            item.setData(Qt.ItemDataRole.UserRole, entry_id)
            item.setToolTip(label)
            self.gallery.addItem(item)
        self.empty.setVisible(not entries)
        self.gallery.horizontalScrollBar().setValue(scroll)
        self.fit_columns()


def rating_stars(rating):
    """A 0-10 rating as five stars, one point per half star; None is unrated."""
    if rating is None:
        return "Not rated"
    full, half = divmod(rating, 2)
    return "★" * full + "⯪" * half + "☆" * (5 - full - half)


class LibraryPage(QWidget):
    uploadRequested = pyqtSignal()
    historyRequested = pyqtSignal(str)
    recommendationRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)
    recommenderChanged = pyqtSignal(str)
    RECOMMENDERS = (("lightgcn", "LightGCN", "Recommend with LightGCN, from the titles you liked"),
                    ("bipn", "BIPN", "Recommend with BIPN (top 3 behaviors), from every title in your library"))

    def __init__(self, catalog, parent=None):
        super().__init__(parent)
        self.setObjectName("libraryHome")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(LIBRARY_STYLE)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        top = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Your library")
        title.setObjectName("libraryHeading")
        titles.addWidget(title)
        subtitle = QLabel("Pick up where you left off. Find your next story.")
        subtitle.setObjectName("libraryMuted")
        titles.addWidget(subtitle)
        top.addLayout(titles)
        top.addStretch()
        # Checkable pair, shown only in demo mode; the checked button reads "● Name · on".
        self.recommender_enabled = False
        self.recommender_buttons = {}
        self.recommender_group = QButtonGroup(self)
        for model, name, tip in self.RECOMMENDERS:
            button = QPushButton(name)
            button.setObjectName("recommenderMode")
            button.setCheckable(True)
            button.setMinimumHeight(40)
            button.setToolTip(tip)
            self.recommender_group.addButton(button)
            self.recommender_buttons[model] = button
            button.clicked.connect(lambda _checked, model=model: self.choose_recommender(model))
            top.addWidget(button)
        top.addSpacing(12)
        self.demo_open = QPushButton("Demo mode")
        self.demo_open.setObjectName("shelfArrow")
        self.demo_open.setMinimumHeight(40)
        self.demo_open.setMinimumWidth(125)
        self.demo_open.setToolTip("Open your separate demo library")
        top.addWidget(self.demo_open)
        self.demo_exit = QPushButton("Exit demo")
        self.demo_exit.setObjectName("shelfArrow")
        self.demo_exit.setMinimumHeight(40)
        self.demo_exit.setMinimumWidth(85)
        self.demo_exit.hide()
        top.addWidget(self.demo_exit)
        self.upload = QPushButton("＋ Add manga")
        self.upload.clicked.connect(self.uploadRequested.emit)
        top.addWidget(self.upload)
        layout.addLayout(top)
        layout.addSpacing(12)
        self.history = MangaShelf("History", "Your imported manga will appear here.")
        self.history_cards = {}
        self.history.entryActivated.connect(self.historyRequested.emit)
        self.history.gallery.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history.gallery.customContextMenuRequested.connect(self.history_context_menu)
        layout.addWidget(self.history)
        layout.addSpacing(8)
        self.recommendations = MangaShelf("Recommendations", "Recommendations are not available yet.")
        self.recommendations.entryActivated.connect(self.recommendationRequested.emit)
        self.recommendations_retry = QPushButton("Retry")
        self.recommendations_retry.setObjectName("shelfArrow")
        self.recommendations_retry.setToolTip("Load popular manga again")
        self.recommendations_retry.clicked.connect(self.retry_popular_manga)
        self.recommendations_retry.hide()
        self.recommendations.header.insertWidget(2, self.recommendations_retry)
        self.popular_refresh_timer = QTimer(self)
        self.popular_refresh_timer.setSingleShot(True)
        self.popular_refresh_timer.setInterval(200)
        self.popular_refresh_timer.timeout.connect(self._show_popular_covers)
        layout.addWidget(self.recommendations)
        layout.addStretch()
        footer = QLabel(catalog.label)
        footer.setObjectName("libraryMuted")
        footer.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addWidget(footer)
        self.footer = footer
        self.set_catalog(catalog)

    def set_catalog(self, catalog):
        previous = getattr(self, "catalog", None)
        if previous is not None and hasattr(previous, "recommendationsFinished"):
            previous.recommendationsFinished.disconnect(self.popular_manga_ready)
            previous.recommendationsFailed.disconnect(self.popular_manga_failed)
            previous.coverReady.disconnect(self.refresh_popular_covers)
        self.catalog = catalog
        self.popular_enabled = True
        self.recommendations_retry.hide()
        demo = getattr(catalog, "demo_recommendations", None)
        recommendations = demo if demo is not None else [title for title in catalog.titles
                                                        if title.source == "development"]
        self.recommendations.set_entries((title.id, title.title, title.cover,
            "Demo recommendation" if demo is not None else "Development sample") for title in recommendations)
        self.footer.setText(catalog.label)
        self.recommendations.heading.setText("Recommendations")
        for button in self.recommender_buttons.values():
            button.setVisible(self.recommender_enabled and hasattr(catalog, "recommender"))
        if hasattr(catalog, "recommender"):
            self.set_recommender(catalog.recommender)
        if hasattr(catalog, "recommendationsFinished"):
            self.recommendations.heading.setText("Recommendations · 인기순")
            self.recommendations.empty.setText("Loading popular manga…")
            catalog.recommendationsFinished.connect(self.popular_manga_ready)
            catalog.recommendationsFailed.connect(self.popular_manga_failed)
            catalog.coverReady.connect(self.refresh_popular_covers)
            catalog.load_recommendations()

    def popular_manga_ready(self, titles):
        if not self.popular_enabled:
            return
        self.recommendations_retry.hide()
        basis = getattr(self.catalog, "recommendation_basis", "")
        names = {model: name for model, name, _tip in self.RECOMMENDERS}
        if basis in names:
            self.recommendations.heading.setText(f"Recommendations · 맞춤 추천 · {names[basis]}")
            self.recommendations.heading.setToolTip(
                "Picked by LightGCN from the titles you liked" if basis == "lightgcn" else
                "Picked by BIPN from the titles in your library, your ratings and reading progress")
        else:
            self.recommendations.heading.setText("Recommendations · 인기순")
            self.recommendations.heading.setToolTip(
                "AniList's most popular manga; add titles to your library for BIPN picks"
                if getattr(self.catalog, "recommender", "") == "bipn" else
                "AniList's most popular manga; rate titles for LightGCN picks based on your ratings")
        self.recommendations.empty.setText("No popular manga are available in the catalog yet.")
        self.recommendations.set_entries((title.id, title.title, title.cover, "")
                                         for title in titles)

    def set_recommender(self, model):
        """Check the button of the model in use and mark it, without emitting a change."""
        for key, name, _tip in self.RECOMMENDERS:
            button = self.recommender_buttons[key]
            button.setChecked(key == model)
            button.setText(f"● {name} · on" if key == model else name)

    def choose_recommender(self, model):
        current = getattr(self.catalog, "recommender", None)
        self.set_recommender(model)
        if model != current:
            self.recommendations.heading.setText("Recommendations · loading…")
            self.recommenderChanged.emit(model)

    def popular_manga_failed(self, message):
        if self.popular_enabled:
            self.recommendations.set_entries([])
            self.recommendations.empty.setText(message)
            self.recommendations_retry.show()

    def retry_popular_manga(self):
        if self.popular_enabled and hasattr(self.catalog, "load_recommendations"):
            self.recommendations_retry.hide()
            self.recommendations.empty.setText("Loading popular manga…")
            self.catalog.load_recommendations()

    def refresh_popular_covers(self, manga_id):
        # Covers arrive one by one; the shelf is rebuilt once per burst.
        if self.popular_enabled and hasattr(self.catalog, "recommendations"):
            self.popular_refresh_timer.start()

    def _show_popular_covers(self):
        if self.popular_enabled and hasattr(self.catalog, "recommendations"):
            self.popular_manga_ready(self.catalog.recommendations)

    def set_history(self, entries, ratings=None):
        """One card per manga with its rating as stars; ratings maps manga ID to 0-10 or None."""
        # Entries arrive newest first; keep each manga in most-recently-used order.
        mangas = {}
        for entry in entries:
            mangas.setdefault(entry.manga_id, []).append(entry)
        ratings = ratings or {}
        self.history_cards = {manga_id: (batches[0].id, batches[0].title,
            next((entry.cover for entry in batches if entry.cover), ""),
            rating_stars(ratings.get(manga_id)))
            for manga_id, batches in mangas.items()}
        self.show_history_cards()

    def show_history_cards(self):
        self.history.set_entries(list(self.history_cards.values()))

    def history_context_menu(self, position):
        item = self.history.gallery.itemAt(position)
        if item is None:
            return
        self.history.gallery.setCurrentItem(item)
        batch_id = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        delete = menu.addAction("Delete")
        delete.setToolTip("Move this manga and all its saved workspaces to the Recycle Bin")
        if menu.exec(self.history.gallery.viewport().mapToGlobal(position)) == delete:
            self.deleteRequested.emit(batch_id)


class TitleSelectionDialog(QDialog):
    def __init__(self, catalog, parent=None, query="", *, image_import=False):
        super().__init__(parent)
        self.catalog = catalog
        self.remote = hasattr(catalog, "searchFinished")
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(250)
        self.debounce.timeout.connect(lambda: self.catalog.search(self.search.text().strip()))
        self.selected_title = None
        self.setObjectName("titleSelection")
        self.setStyleSheet("""
            QDialog#titleSelection, QDialog#titleSelection QWidget { background: #10141d; color: #edf1fa; }
            QDialog#titleSelection QLineEdit { background: #101722; border: 1px solid #3b4860; border-radius: 6px; padding: 10px; }
            QDialog#titleSelection QListWidget { background: #161b26; border: 1px solid #303b50; border-radius: 6px; }
            QDialog#titleSelection QListWidget::item { padding: 5px; }
            QDialog#titleSelection QListWidget::item:selected { background: #263146; color: #edf1fa; }
            QDialog#titleSelection QLabel#muted { color: #a5b1c6; }
            QDialog#titleSelection QPushButton { background: #263146; color: #edf1fa; border: 1px solid #3b4860; border-radius: 6px; padding: 10px 16px; }
            QDialog#titleSelection QPushButton#primary { background: #687dee; color: white; border: none; }
            QDialog#titleSelection QPushButton#primary:disabled { background: #303b60; color: #8b96b4; }
        """)
        self.setWindowTitle("Find your manga")
        self.setMinimumWidth(490)
        layout = QVBoxLayout(self)
        heading = QLabel("Choose the manga title for these images." if image_import else
                         "Find a manga to open its details or upload images.")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search a manga title…")
        self.search.setAccessibleName("Search manga titles")
        layout.addWidget(self.search)
        self.results = QListWidget()
        self.results.setAccessibleName("Matching manga titles")
        self.results.setMinimumHeight(210)
        self.results.setIconSize(QSize(42, 56))
        layout.addWidget(self.results)
        self.status = QLabel("Search and select a title to continue.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        note = QLabel(catalog.label)
        note.setObjectName("muted")
        layout.addWidget(note)
        buttons = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addStretch()
        self.choose = QPushButton("Use this title" if image_import else "Open manga")
        self.choose.setObjectName("primary")
        self.choose.setEnabled(False)
        self.choose.clicked.connect(self.accept)
        buttons.addWidget(self.choose)
        layout.addLayout(buttons)
        self.search.textChanged.connect(self.find_titles)
        self.results.currentItemChanged.connect(self.select_title)
        self.results.itemActivated.connect(lambda _item: self.accept())
        if not image_import:
            self.results.itemClicked.connect(lambda _item: self.accept())
        if self.remote:
            catalog.searchFinished.connect(self.show_matches)
            catalog.searchFailed.connect(self.show_error)
            catalog.coverReady.connect(self.update_cover)
            self.finished.connect(self.stop_search)
        self.search.setText(query)
        self.search.setFocus()

    def find_titles(self, query):
        self.selected_title = None
        self.choose.setEnabled(False)
        self.results.clear()
        if self.remote:
            self.debounce.stop()
            self.catalog.cancel_search()
            if query.strip():
                self.status.setText("Searching your server…")
                self.debounce.start()
            else:
                self.status.setText("Search and select a title to continue.")
            return
        self.show_matches(query, self.catalog.search(query))

    def show_matches(self, query, matches):
        if query.strip() != self.search.text().strip():
            return
        for title in matches:
            item = QListWidgetItem(cover_icon(title.cover, title.title), title.title)
            item.setData(Qt.ItemDataRole.UserRole, title)
            self.results.addItem(item)
        self.results.setCurrentRow(-1)
        self.status.setText("Select the matching title to continue." if matches else
                            "No matching title. Try another search." if query.strip() else
                            "Search and select a title to continue.")

    def show_error(self, query, message):
        if query == self.search.text().strip():
            self.status.setText(message)

    def update_cover(self, manga_id):
        title = self.catalog.get(manga_id)
        for row in range(self.results.count()):
            item = self.results.item(row)
            old = item.data(Qt.ItemDataRole.UserRole)
            if old.id == manga_id and title is not None and old.cover_version == title.cover_version:
                item.setIcon(cover_icon(title.cover, title.title))
                item.setData(Qt.ItemDataRole.UserRole, title)
                if self.selected_title is not None and self.selected_title.id == manga_id:
                    self.selected_title = title

    def stop_search(self):
        self.debounce.stop()
        self.catalog.cancel_search()
        self.catalog.searchFinished.disconnect(self.show_matches)
        self.catalog.searchFailed.disconnect(self.show_error)
        self.catalog.coverReady.disconnect(self.update_cover)

    def select_title(self, item, previous=None):
        self.selected_title = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self.choose.setEnabled(self.selected_title is not None)
        if self.selected_title:
            self.status.setText("Selected: " + self.selected_title.title)

    def accept(self):
        if self.selected_title is not None:
            super().accept()

