"""Icon navigation and independently scrolling manga galleries."""
from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel,
                            QListWidget, QListWidgetItem, QSplitter, QToolButton,
                            QVBoxLayout, QWidget)


def navigation_icon(kind):
    pixmap = QPixmap(28, 28)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#edf1fa"), 1.8))
    if kind == "translation":
        painter.drawRoundedRect(2, 3, 24, 22, 4, 4)
        font = painter.font()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(4, 5, 12, 17, Qt.AlignmentFlag.AlignCenter, "A")
        painter.drawText(14, 8, 12, 17, Qt.AlignmentFlag.AlignCenter, "文")
    else:
        path = QPainterPath()
        path.moveTo(13, 3)
        for x, y in ((16, 10), (23, 13), (16, 16), (13, 23),
                     (10, 16), (3, 13), (10, 10)):
            path.lineTo(x, y)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(23, 2, 23, 8)
        painter.drawLine(20, 5, 26, 5)
    painter.end()
    return QIcon(pixmap)


class NavigationRail(QFrame):
    pageRequested = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("navigationRail")
        self.setFixedWidth(64)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 18, 10, 12)
        layout.setSpacing(12)
        self.buttons = QButtonGroup(self)
        self.buttons.setExclusive(True)
        for index, title in enumerate(("Translation", "Recommendation")):
            button = QToolButton()
            button.setObjectName("navigationButton")
            button.setIcon(navigation_icon(title.lower()))
            button.setIconSize(QSize(28, 28))
            button.setFixedSize(44, 44)
            button.setToolTip(title)
            button.setAccessibleName(title)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.buttons.addButton(button, index)
            layout.addWidget(button)
        layout.addStretch()
        self.buttons.button(0).setChecked(True)
        self.buttons.idClicked.connect(self.pageRequested.emit)


class GalleryPanel(QFrame):
    entryActivated = pyqtSignal(str)

    def __init__(self, title, empty_text, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMinimumHeight(280)
        layout = QVBoxLayout(self)
        heading = QLabel(title)
        heading.setObjectName("heading")
        layout.addWidget(heading)
        self.gallery = QListWidget()
        self.gallery.setObjectName("mangaGallery")
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setMovement(QListWidget.Movement.Static)
        self.gallery.setFlow(QListWidget.Flow.LeftToRight)
        self.gallery.setWrapping(False)
        self.gallery.setWordWrap(True)
        self.gallery.setIconSize(QSize(140, 174))
        self.gallery.setGridSize(QSize(164, 224))
        self.gallery.setSpacing(10)
        self.gallery.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.gallery.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.gallery.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.gallery.itemClicked.connect(
            lambda item: self.entryActivated.emit(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.gallery, 1)
        self.empty = QLabel(empty_text, self.gallery.viewport())
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        self.empty.setMinimumWidth(280)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        overlay = QVBoxLayout(self.gallery.viewport())
        overlay.setContentsMargins(20, 20, 20, 20)
        overlay.addWidget(self.empty, 0, Qt.AlignmentFlag.AlignCenter)
        self._entries = None

    def set_entries(self, entries):
        entries = tuple(entries)
        if entries == self._entries:
            return
        self._entries = entries
        scroll = self.gallery.horizontalScrollBar().value()
        self.gallery.clear()
        for entry_id, title, path in entries:
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid():
                reader.setScaledSize(size.scaled(self.gallery.iconSize(), Qt.AspectRatioMode.KeepAspectRatio))
            icon = QIcon(QPixmap.fromImage(reader.read()))
            item = QListWidgetItem(icon, title)
            item.setData(Qt.ItemDataRole.UserRole, entry_id)
            item.setToolTip(title)
            self.gallery.addItem(item)
        self.empty.setVisible(not entries)
        self.gallery.horizontalScrollBar().setValue(scroll)


class RecommendationPage(QWidget):
    translationRequested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 16, 18, 16)
        header = QHBoxLayout()
        brand = QLabel("MANGA TRANSLATOR")
        brand.setObjectName("brand")
        header.addWidget(brand)
        header.addStretch()
        title = QLabel("Recommendation")
        title.setObjectName("muted")
        header.addWidget(title)
        layout.addLayout(header)
        layout.addSpacing(12)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.history = GalleryPanel("History", "Your finished translations will appear here.")
        self.recommendations = GalleryPanel("Recommendations", "Recommendations will appear here.")
        self.history.entryActivated.connect(self.translationRequested.emit)
        self.splitter.addWidget(self.history)
        self.splitter.addWidget(self.recommendations)
        self.splitter.setSizes([400, 400])
        layout.addWidget(self.splitter, 1)

    def update_history(self, jobs):
        self.history.set_entries((job.id, job.source.name, str(job.output))
                                 for job in jobs if job.status == "complete" and job.output)
