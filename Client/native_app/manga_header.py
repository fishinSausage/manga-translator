"""Consistent manga identity and navigation on details and batch pages."""
from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .library_ui import cover_icon


class TitleLabel(QLabel):
    """Keep long catalog titles from pushing the actions out of the header."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.full_text = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text):
        self.full_text = text
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.elide()

    def elide(self):
        super().setText(self.fontMetrics().elidedText(self.full_text, Qt.TextElideMode.ElideRight,
                                                     max(1, self.contentsRect().width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.elide()


class MangaHeader(QFrame):
    libraryRequested = pyqtSignal()
    mangaRequested = pyqtSignal()
    settingsRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("mangaHeader")
        self.setFixedHeight(92)
        self.setStyleSheet("""
            QFrame#mangaHeader { background: transparent; border-bottom: 1px solid #303b50; }
            QFrame#mangaHeader QLabel { background: transparent; border: none; }
            QFrame#mangaHeader QLabel#headerTitle { color: #edf1fa; font-size: 24px; font-weight: 600; }
            QFrame#mangaHeader QLabel#headerCrumb { color: #a5b1c6; font-size: 12px; }
            QFrame#mangaHeader QPushButton { background: #263146; color: #edf1fa; border: 1px solid #3b4860;
                border-radius: 6px; padding: 9px 14px; font-size: 13px; font-weight: 400; }
            QFrame#mangaHeader QPushButton:hover { background: #354460; }
            QFrame#mangaHeader QPushButton:disabled { color: #6e7b91; background: #1d2533; border-color: #283246; }
            QFrame#mangaHeader QPushButton#headerLink { color: #b1bed5; background: transparent;
                border: none; padding: 0; font-size: 12px; text-align: left; }
            QFrame#mangaHeader QPushButton#headerLink:hover { color: #edf1fa; }
            QFrame#mangaHeader QPushButton#primary { background: #687dee; color: white; border: none; font-weight: 600; }
            QFrame#mangaHeader QPushButton#primary:hover { background: #7e90ff; }
            QFrame#mangaHeader QPushButton#primary:disabled { background: #303b60; color: #8b96b4; }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 16)
        layout.setSpacing(16)
        self.cover = QLabel()
        self.cover.setFixedSize(48, 64)
        self.cover.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.cover)
        identity = QVBoxLayout()
        identity.setContentsMargins(0, 0, 0, 0)
        identity.setSpacing(4)
        identity.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        breadcrumb = QWidget()
        breadcrumb.setFixedHeight(20)
        crumbs = QHBoxLayout(breadcrumb)
        crumbs.setContentsMargins(0, 0, 0, 0)
        crumbs.setSpacing(9)
        self.library = QPushButton("Library")
        self.library.setObjectName("headerLink")
        self.library.setAccessibleName("Back to library")
        self.library.clicked.connect(self.libraryRequested.emit)
        crumbs.addWidget(self.library)
        separator = QLabel("›")
        separator.setObjectName("headerCrumb")
        crumbs.addWidget(separator)
        self.manga_link = QPushButton("Manga details")
        self.manga_link.setObjectName("headerLink")
        self.manga_link.clicked.connect(self.mangaRequested.emit)
        crumbs.addWidget(self.manga_link)
        self.batch_separator = QLabel("›")
        self.batch_separator.setObjectName("headerCrumb")
        crumbs.addWidget(self.batch_separator)
        self.batch = QLabel()
        self.batch.setObjectName("headerCrumb")
        crumbs.addWidget(self.batch)
        crumbs.addStretch()
        identity.addWidget(breadcrumb)
        self.title = TitleLabel()
        self.title.setObjectName("headerTitle")
        self.title.setFixedHeight(34)
        identity.addWidget(self.title)
        layout.addLayout(identity, 1)
        self.action = QPushButton()
        self.action.setFixedWidth(200)  # Fits "Add images to this manga…".
        self.action.setMinimumHeight(38)
        layout.addWidget(self.action)
        self.settings = QPushButton("Settings")
        self.settings.setFixedWidth(96)
        self.settings.setMinimumHeight(38)
        self.settings.clicked.connect(self.settingsRequested.emit)
        layout.addWidget(self.settings)
        self._identity = None

    def set_manga(self, title, cover="", image_count=None, section="Batch"):
        identity = (title, cover)
        if identity != self._identity:
            self._identity = identity
            self.title.setText(title)
            self.cover.setPixmap(cover_icon(cover, title, QSize(48, 64)).pixmap(48, 64))
            self.cover.setAccessibleName(title + " cover")
        workspace = image_count is not None
        self.manga_link.setEnabled(workspace)
        self.manga_link.setAccessibleName("Open manga details for " + title)
        self.batch_separator.setVisible(workspace)
        self.batch.setVisible(workspace)
        if workspace:
            self.batch.setText(f"{section} · {image_count} {'image' if image_count == 1 else 'images'}")
