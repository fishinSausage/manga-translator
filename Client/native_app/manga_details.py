"""Manga-level cover, personal rating, import, and saved translation batches."""
from datetime import datetime

from PyQt6.QtCore import Qt, QPointF, QSize, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QMenu,
    QListWidgetItem, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from .library_ui import LIBRARY_STYLE, cover_icon
from .manga_header import MangaHeader


def heart_icon():
    """Outlined grey heart when off, filled red heart when on; both share one shape and size."""
    path = QPainterPath(QPointF(12, 21.35))
    path.lineTo(10.55, 20.03)
    path.cubicTo(5.4, 15.36, 2, 12.28, 2, 8.5)
    path.cubicTo(2, 5.42, 4.42, 3, 7.5, 3)
    path.cubicTo(9.24, 3, 10.91, 3.81, 12, 5.09)
    path.cubicTo(13.09, 3.81, 14.76, 3, 16.5, 3)
    path.cubicTo(19.58, 3, 22, 5.42, 22, 8.5)
    path.cubicTo(22, 12.28, 18.6, 15.36, 13.45, 20.04)
    path.closeSubpath()
    icon = QIcon()
    for state, filled in ((QIcon.State.Off, False), (QIcon.State.On, True)):
        pixmap = QPixmap(96, 96)
        pixmap.setDevicePixelRatio(4)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if filled:
            painter.fillPath(path, QColor("#ff4d6d"))
        else:
            painter.strokePath(path, QPen(QColor("#a5b1c6"), 1.8, Qt.PenStyle.SolidLine,
                                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.end()
        icon.addPixmap(pixmap, QIcon.Mode.Normal, state)
    return icon


def batch_heading(entry, number):
    """Detected chapters and the batch's creation time, or Batch N when no chapter was found."""
    when = datetime.fromtimestamp(entry.created_at).strftime("%Y-%m-%d %H:%M") if entry.created_at else ""
    parts = [entry.chapters or f"Batch {number}", when] + ([] if entry.chapters else ["No chapter detected"])
    return " · ".join(part for part in parts if part)


class BatchRow(QFrame):
    activated = pyqtSignal(str)
    readRequested = pyqtSignal(str)
    workspaceRequested = pyqtSignal(str)
    chaptersRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)

    def __init__(self, entry, number, parent=None):
        super().__init__(parent)
        self.setObjectName("batchRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.number = number
        self.entry = None
        self.pressed = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)
        self.cover = QLabel()
        self.cover.setFixedSize(48, 64)
        layout.addWidget(self.cover)
        information = QVBoxLayout()
        information.setSpacing(6)
        self.heading = QLabel()
        self.heading.setStyleSheet("font-weight: 600;")
        information.addWidget(self.heading)
        self.status = QLabel()
        self.status.setObjectName("libraryMuted")
        information.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        information.addWidget(self.progress)
        layout.addLayout(information, 1)
        self.edit_chapters = QPushButton("Edit chapters")
        self.edit_chapters.setFixedWidth(130)
        self.edit_chapters.setToolTip("Correct which page starts each chapter")
        self.edit_chapters.clicked.connect(lambda: self.chaptersRequested.emit(self.entry.id))
        layout.addWidget(self.edit_chapters)
        for widget in (self.cover, self.heading, self.status, self.progress):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.read = QPushButton("Read")
        self.read.setFixedWidth(80)
        self.read.clicked.connect(lambda: self.readRequested.emit(self.entry.id))
        layout.addWidget(self.read)
        self.workspace = QPushButton("Open in workspace")
        self.workspace.setFixedWidth(170)
        self.workspace.clicked.connect(lambda: self.workspaceRequested.emit(self.entry.id))
        layout.addWidget(self.workspace)
        self.set_entry(entry)

    def set_entry(self, entry):
        if self.entry == entry:
            return
        self.entry = entry
        percent = 100 * entry.translated_images // max(1, entry.total_images)
        self.cover.setPixmap(cover_icon(entry.cover, entry.title, QSize(48, 64)).pixmap(48, 64))
        heading = batch_heading(entry, self.number)
        self.heading.setText(heading)
        self.progress.setAccessibleName(f"Translation progress for {heading}")
        self.status.setText(f"{entry.subtitle} · {percent}%")
        self.progress.setRange(0, max(1, entry.total_images))
        self.progress.setValue(entry.translated_images)
        self.read.setEnabled(entry.readable)
        if entry.readable:
            tooltip = ("Open the batch folder. Failed pages use the original image."
                       if entry.failed_images else "Open the batch folder in File Explorer")
        else:
            tooltip = "Available after the first page is processed"
        self.read.setToolTip(tooltip)
        self.setAccessibleName(f"{heading}: {entry.translated_images} of {entry.total_images} images translated")
        self.setToolTip("Open this batch in the workspace")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed = event.position().toPoint()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.pressed is not None:
            distance = (event.position().toPoint() - self.pressed).manhattanLength()
            self.pressed = None
            if self.rect().contains(event.position().toPoint()) and distance < QApplication.startDragDistance():
                self.activated.emit(self.entry.id)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        delete = menu.addAction("Delete")
        delete.setToolTip("Move this batch and its saved workspace to the Recycle Bin")
        if menu.exec(event.globalPos()) == delete:
            self.deleteRequested.emit(self.entry.id)


class MangaDetailsPage(QWidget):
    backRequested = pyqtSignal()
    uploadRequested = pyqtSignal()
    batchRequested = pyqtSignal(str)
    readRequested = pyqtSignal(str)
    chaptersRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)
    ratingChanged = pyqtSignal(str, object)
    activityChanged = pyqtSignal(str, object, bool, int)
    syncRequested = pyqtSignal()
    settingsRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.manga = None
        self.setObjectName("mangaDetails")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(LIBRARY_STYLE.replace("#libraryHome", "#mangaDetails") + """
            QWidget#mangaDetails QComboBox { background: #101722; color: #edf1fa;
                border: 1px solid #3b4860; border-radius: 6px; padding: 9px 12px; min-width: 110px; }
            QWidget#mangaDetails QSpinBox { background: #101722; color: #edf1fa;
                border: 1px solid #3b4860; border-radius: 6px; padding: 9px 12px; min-width: 60px; }
            QWidget#mangaDetails QComboBox QAbstractItemView { background: #101722; color: #edf1fa;
                selection-background-color: #263146; selection-color: #edf1fa; }
            QWidget#mangaDetails QPushButton#favoriteHeart { background: #101722; border: 1px solid #3b4860;
                border-radius: 6px; padding: 0; }
            QWidget#mangaDetails QPushButton#favoriteHeart:hover { background: #1d2432; border-color: #ff4d6d; }
            QWidget#mangaDetails QListWidget::item { padding: 0; border-bottom: 1px solid #303b50; }
            QWidget#mangaDetails QListWidget::item:selected { color: #edf1fa; }
            QWidget#mangaDetails QFrame#batchRow { background: #161b26; }
            QWidget#mangaDetails QFrame#batchRow:hover { background: #1d2432; }
            QWidget#mangaDetails QFrame#batchRow QPushButton { background: #263146; color: #edf1fa;
                border: 1px solid #3b4860; padding: 9px 12px; }
            QWidget#mangaDetails QFrame#batchRow QPushButton:disabled { color: #6e7b91; background: #1d2533; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        self.header = MangaHeader(self)
        self.header.libraryRequested.connect(self.backRequested.emit)
        self.header.settingsRequested.connect(self.settingsRequested.emit)
        self.title = self.header.title
        self.upload = self.header.action
        self.upload.setText("＋ Upload images")
        self.upload.setObjectName("primary")
        self.upload.clicked.connect(self.uploadRequested.emit)
        layout.addWidget(self.header)
        layout.addSpacing(16)
        hero = QHBoxLayout()
        hero.setSpacing(28)
        self.cover = QLabel()
        self.cover.setFixedSize(190, 254)
        self.cover.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero.addWidget(self.cover)
        information = QVBoxLayout()
        information.setSpacing(12)
        rating_row = QHBoxLayout()
        rating_row.setSpacing(12)
        rating_label = QLabel("Your rating")
        self.rating = QComboBox()
        self.rating.setAccessibleName("Your manga rating from 0 to 10")
        self.rating.addItem("Not rated", None)
        for score in range(11):
            self.rating.addItem(f"{score} / 10", score)
        self.rating.currentIndexChanged.connect(self.change_rating)
        rating_label.setBuddy(self.rating)
        rating_row.addWidget(rating_label)
        rating_row.addWidget(self.rating)
        rating_row.addSpacing(16)
        status_label = QLabel('Reading status')
        self.reading_status = QComboBox()
        for label, value in [('Reading','CURRENT'),('Plan to read','PLANNING'),('Completed','COMPLETED'),
                             ('Paused','PAUSED'),('Dropped','DROPPED'),('Rereading','REPEATING')]:
            self.reading_status.addItem(label, value)
        self.reading_status.setAccessibleName('Manga reading status')
        self.reading_status.currentIndexChanged.connect(self.change_activity)
        status_label.setBuddy(self.reading_status)
        rating_row.addWidget(status_label)
        rating_row.addWidget(self.reading_status)
        rating_row.addSpacing(8)
        self.favorite = QPushButton()
        self.favorite.setObjectName('favoriteHeart')
        self.favorite.setCheckable(True)
        self.favorite.setCursor(Qt.CursorShape.PointingHandCursor)
        self.favorite.setIcon(heart_icon())
        self.favorite.setIconSize(QSize(22, 22))
        self.favorite.toggled.connect(self.show_favorite)
        self.favorite.toggled.connect(self.change_activity)
        self.show_favorite(False)
        rating_row.addWidget(self.favorite)
        rating_row.addSpacing(16)
        self.repeat_label = QLabel('Total rereads')
        self.repeat = QSpinBox()
        self.repeat.setRange(0, 999)
        self.repeat.setAccessibleName('Total rereads')
        self.repeat.valueChanged.connect(self.change_activity)
        self.repeat_label.setBuddy(self.repeat)
        rating_row.addWidget(self.repeat_label)
        rating_row.addWidget(self.repeat)
        self.show_repeat()
        rating_row.addStretch()
        information.addLayout(rating_row)
        self.rating_status = QLabel()
        self.rating_status.setObjectName("libraryMuted")
        information.addWidget(self.rating_status)
        self.sync_retry = QPushButton('Retry sync')
        self.sync_retry.clicked.connect(self.syncRequested.emit)
        self.sync_retry.hide()
        information.addWidget(self.sync_retry, 0, Qt.AlignmentFlag.AlignLeft)
        information.addStretch()
        hero.addLayout(information, 1)
        layout.addLayout(hero)
        layout.addSpacing(26)
        results_panel = QFrame()
        results_panel.setObjectName("libraryShelf")
        results_layout = QVBoxLayout(results_panel)
        results_layout.setContentsMargins(18, 16, 18, 16)
        results_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        heading = QLabel("Previous translations and batches")
        heading.setObjectName("shelfHeading")
        results_layout.addWidget(heading)
        self.results = QListWidget()
        self.results.setAccessibleName("Previous translations and batches for this manga")
        self.results.setIconSize(QSize(48, 64))
        self.results.setMinimumHeight(160)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.itemClicked.connect(self.open_batch)
        self.results.itemActivated.connect(self.open_batch)
        results_layout.addWidget(self.results, 1)
        self.empty = QLabel("No previous translations yet. Upload images to start a batch.")
        self.empty.setObjectName("libraryMuted")
        self.empty.setWordWrap(True)
        results_layout.addWidget(self.empty)
        layout.addWidget(results_panel, 1)
        self.batch_rows = {}
        self.batch_entries = {}

    def set_manga(self, manga, rating, entries, cover=""):
        self.manga = manga
        self.header.set_manga(manga.title, manga.cover or cover)
        self.cover.setPixmap(cover_icon(manga.cover or cover, manga.title, QSize(190, 254)).pixmap(190, 254))
        self.cover.setAccessibleName(manga.title + " cover")
        self.set_rating(rating)
        self.set_batches(entries)

    def update_cover(self, manga):
        self.manga = manga
        self.header.set_manga(manga.title, manga.cover)
        self.cover.setPixmap(cover_icon(manga.cover, manga.title, QSize(190, 254)).pixmap(190, 254))

    def set_rating(self, rating):
        self.rating.blockSignals(True)
        self.rating.setCurrentIndex(self.rating.findData(rating))
        self.rating.blockSignals(False)
        self.rating_status.setText("")

    def set_activity(self, values, message='Saved on this computer', enabled=False):
        for widget in (self.reading_status, self.favorite, self.repeat):
            widget.blockSignals(True)
        self.reading_status.setCurrentIndex(max(0, self.reading_status.findData(values.get('status'))))
        self.favorite.setChecked(values.get('favorite') == 1)
        self.repeat.setValue(values.get('repeat') or 0)
        for widget in (self.reading_status, self.favorite, self.repeat):
            widget.blockSignals(False)
        self.show_repeat()
        self.show_favorite(self.favorite.isChecked())
        self.set_sync_status(message, enabled)

    def set_sync_status(self, message, enabled=True):
        # Only a failed sync is shown, as a Retry button; its tooltip explains why.
        self.sync_retry.setToolTip(message)
        self.sync_retry.setVisible(enabled and message.startswith('Saved locally'))

    def showEvent(self, event):
        # Match the heart button to the styled drop-down height, known only after polishing.
        side = self.reading_status.sizeHint().height()
        self.favorite.setFixedSize(side, side)
        super().showEvent(event)

    def show_favorite(self, checked):
        self.favorite.setToolTip('Remove from favorites' if checked else 'Add to favorites')
        self.favorite.setAccessibleName('Favorite: on' if checked else 'Favorite: off')

    def show_repeat(self):
        # The reread count is only shown while Rereading is selected; its value is kept otherwise.
        rereading = self.reading_status.currentData() == 'REPEATING'
        self.repeat_label.setVisible(rereading)
        self.repeat.setVisible(rereading)

    def change_activity(self):
        if self.reading_status.currentData() == 'REPEATING' and self.repeat.value() == 0:
            self.repeat.blockSignals(True)
            self.repeat.setValue(1)  # Choosing Rereading means at least one reread.
            self.repeat.blockSignals(False)
        self.show_repeat()
        if self.manga is not None:
            self.activityChanged.emit(self.manga.id, self.reading_status.currentData(),
                                      self.favorite.isChecked(), self.repeat.value())

    def set_batches(self, entries):
        entries = list(entries)
        self.batch_entries = {entry.id: entry for entry in entries}
        same_order = list(self.batch_rows) == [entry.id for entry in entries]
        scroll = self.results.verticalScrollBar().value()
        if not same_order:
            self.results.clear()
            self.batch_rows = {}
        for index, entry in enumerate(entries, 1):
            if same_order:
                self.batch_rows[entry.id].set_entry(entry)
                self.results.item(index - 1).setText(f"{batch_heading(entry, index)} · {entry.subtitle}")
                continue
            item = QListWidgetItem(f"{batch_heading(entry, index)} · {entry.subtitle}")
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setSizeHint(QSize(0, 106))
            self.results.addItem(item)
            row = BatchRow(entry, index, self.results)
            row.activated.connect(self.activate_batch)
            row.readRequested.connect(self.readRequested.emit)
            row.workspaceRequested.connect(self.batchRequested.emit)
            row.chaptersRequested.connect(self.chaptersRequested.emit)
            row.deleteRequested.connect(self.deleteRequested.emit)
            self.results.setItemWidget(item, row)
            self.batch_rows[entry.id] = row
        self.results.verticalScrollBar().setValue(scroll)
        self.results.setVisible(bool(entries))
        self.empty.setVisible(not entries)

    def change_rating(self):
        if self.manga is not None:
            self.ratingChanged.emit(self.manga.id, self.rating.currentData())

    def open_batch(self, item):
        self.activate_batch(item.data(Qt.ItemDataRole.UserRole))

    def activate_batch(self, batch_id):
        # A click opens the batch in the workspace. Read opens the batch folder.
        if batch_id in self.batch_entries:
            self.batchRequested.emit(batch_id)
