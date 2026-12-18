"""Three-pane native batch workspace."""
import copy
from dataclasses import replace
import os
from pathlib import Path
import time

from PyQt6.QtCore import Qt, QEvent, QPointF, QSize, QTimer, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QIcon, QImageReader, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget, QApplication)

from .engine import BatchWorker
from .enlarge import DEFAULT_SCALE, SCALES, TextEnlargeWorker
from .model_download import FLUX_SIZE_TEXT, FluxDownload, flux_installed
from .settings import (DEFAULTS, LANGUAGES, credential_values, enlarge_scale, load_preferences,
                       model_presets, redact, save_preferences)
from .state import BatchState, EXTENSIONS
from .pricing import dollars, PRICING_DATE, PRICING_URL
from .widgets import ImageView, Thumbnail, WindowedScrollArea, ZoomScrollArea, configure_ui_fonts, fitted_size
from .preview_layout import preview_entry
from .navigation import NavigationRail
from .catalog import MangaTitle
from .server_catalog import ServerCatalog
from .library_store import LibraryStore
from .library_ui import LibraryPage, TitleSelectionDialog
from .manga_details import MangaDetailsPage
from .manga_header import MangaHeader
from .reading import reading_pages
from .chapter_jump import ChapterJump

# Image pickers always open in the Client\Data folder.
IMAGE_FOLDER = Path(__file__).resolve().parents[1] / "Data"

STYLE = """
QWidget { background: #161b26; color: #edf1fa; font-family: 'Roboto'; font-size: 13px; }
QMainWindow, QDialog { background: #10141d; }
QFrame#card { background: #1d2432; border: 1px solid #303b50; border-radius: 8px; }
QFrame#card[selected="true"] { border: 2px solid #8b9dff; }
QLabel { background: transparent; }
QLabel#muted { color: #a5b1c6; }
QLabel#heading { font-size: 18px; font-weight: 600; }
QPushButton { background: #263146; border: 1px solid #3b4860; border-radius: 6px; padding: 9px 15px; }
QPushButton:hover { background: #354460; }
QPushButton:disabled { color: #6e7b91; background: #1d2533; border-color: #283246; }
QPushButton#primary { background: #687dee; color: white; font-weight: 600; border: none; }
QPushButton#primary:hover { background: #7e90ff; }
QPushButton#primary:disabled { background: #303b60; color: #8b96b4; }
QLineEdit, QComboBox { background: #101722; border: 1px solid #3b4860; border-radius: 5px; padding: 8px; }
QScrollArea { border: none; background: #10141d; }
QScrollBar:vertical { background: #161b26; width: 10px; }
QScrollBar::handle:vertical { background: #45516b; border-radius: 4px; min-height: 25px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal { background: #161b26; height: 10px; }
QScrollBar::handle:horizontal { background: #45516b; border-radius: 4px; min-width: 25px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QTableWidget { background: #161b26; border: none; gridline-color: #293449; }
QHeaderView::section { background: #20293a; padding: 6px; border: none; color: #b1bed5; }
QProgressBar { background: #252f42; border: none; border-radius: 4px; height: 8px; }
QProgressBar::chunk { background: #8192ff; border-radius: 4px; }
QSplitter::handle { background: #10141d; width: 7px; }
QMenu { border: 1px solid #3b4860; }
QMenu::item { padding: 8px 25px; }
QMenu::item:selected { background: #354460; }
QFrame#navigationRail { background: #10141d; border-right: 1px solid #293449; }
QToolButton#navigationButton { background: transparent; border: none; border-radius: 8px; }
QToolButton#navigationButton:hover { background: #263146; }
QToolButton#navigationButton:checked { background: #5267cc; }
QLabel#statisticsHeading { color: #b1bed5; padding: 8px 0 0 0; }
QToolButton#panelMode { font-size: 18px; font-weight: 600; background: transparent; border: none;
    border-radius: 6px; padding: 2px 26px 2px 4px; }
QToolButton#panelMode:hover { background: #263146; }
QToolButton#panelMode:disabled { color: #edf1fa; }
QMenu#panelModeMenu { font-size: 14px; padding: 4px; }
QMenu#panelModeMenu::item { padding: 9px 22px 9px 10px; border-radius: 4px; }
QMenu#panelModeMenu::icon { padding-left: 10px; }
QToolButton#panelMode::menu-indicator { subcontrol-origin: padding; subcontrol-position: center right;
    right: 8px; width: 10px; height: 10px; }
QListWidget#mangaGallery { background: #1d2432; border: none; outline: none; }
QListWidget#mangaGallery::item { background: #161b26; border: 1px solid #303b50; border-radius: 6px; padding: 6px; }
QListWidget#mangaGallery::item:hover { border-color: #8b9dff; }
QListWidget#mangaGallery::item:selected { background: #263146; border-color: #8b9dff; }
"""


def check_icon(checked, size=18):
    """A drawn checkmark (the UI fonts have no ✓), or an empty icon that keeps items aligned."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    if checked:
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#8b9dff"), size * .14)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPolyline([QPointF(size * .18, size * .52), QPointF(size * .42, size * .76),
                              QPointF(size * .84, size * .26)])
        painter.end()
    return QIcon(pixmap)


def label(text, name=None):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(True)
    return widget


def seconds_text(value):
    if value is None:
        return "—"
    if value < 60:
        return f"{value:.1f}s"
    return f"{int(value // 60)}m {value % 60:04.1f}s"


def whole_seconds_text(value):
    """Round running totals down to whole seconds so the label ticks once per second."""
    if value is None:
        return "—"
    minutes, seconds = divmod(int(value), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s" if minutes else f"{seconds}s"


def fill_model_box(box, values):
    """Show the model presets and select the saved model and reasoning level."""
    saved = (values.get("model", ""), values.get("reasoning_effort", "low"))
    box.blockSignals(True)
    box.clear()
    for text, model, effort in model_presets(*saved):
        box.addItem(text, (model, effort))
    box.setCurrentIndex(next((index for index in range(box.count()) if tuple(box.itemData(index)) == saved), -1))
    # Keep narrow panels narrow; the open list widens to show full labels.
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(12)
    box.view().setMinimumWidth(box.view().sizeHintForColumn(0) + 24)
    box.blockSignals(False)


def selected_model(box):
    model, effort = box.currentData() or ("", "low")
    return dict(model=model, reasoning_effort=effort)


# Titles the open library's History needs before the Recommendations shelf uses the
# profile's model; with fewer it shows popularity (인기순).
RECOMMENDATION_CUTOFF = 1
# One translation runs at a time, also across the normal and the demo library.
BACKGROUND_BUSY = "The other library is still translating. Switch back to it to abort, or wait until it finishes."


class SettingsDialog(QDialog):
    def __init__(self, values, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Translation settings")
        self.setMinimumWidth(450)
        layout = QVBoxLayout(self)
        layout.addWidget(label("Translation settings", "heading"))
        layout.addWidget(label("Use your existing OpenAI API key and a model that supports images.", "muted"))
        form = QFormLayout()
        self.recommender = values.get("recommender", "bipn")  # chosen in demo mode
        # Chosen on the batch panel; kept when these settings are saved.
        self.panel_choice = {key: values.get(key, DEFAULTS[key])
                             for key in ("panel_mode", "enlarge_scale", "enlarge_toned", "enlarge_outside")}
        self.key = QLineEdit(values.get("api_key", ""))
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("OpenAI API key")
        self.admin_key = QLineEdit(values.get("admin_api_key", ""))
        self.admin_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.admin_key.setPlaceholderText("Optional OpenAI Admin API key")
        self.admin_help = label("Optional: read billing before the batch, every 5 translated images and, "
            "since billing runs a few minutes behind, every 2 minutes after the batch until it catches up. "
            "Billed spend is allocated to images using their token-cost weights; "
            "these are allocations, not verified per-image charges. Checks use no model tokens.", "muted")
        self.model = QComboBox()
        self.model.setPlaceholderText("Select a model")
        fill_model_box(self.model, values)
        self.source, self.target = QComboBox(), QComboBox()
        for box, key in ((self.source, "source_language"), (self.target, "target_language")):
            box.addItems(LANGUAGES)
            box.setCurrentText(values[key])
        form.addRow("API key", self.key)
        form.addRow("Admin key", self.admin_key)
        form.addRow("", self.admin_help)
        form.addRow("Model", self.model)
        form.addRow("From", self.source)
        form.addRow("To", self.target)
        self.overlay_without_inpainting = QCheckBox("Overlay translations · no inpainting")
        self.overlay_without_inpainting.setChecked(values.get("overlay_without_inpainting") is True)
        self.overlay_without_inpainting.setToolTip("Draw thick-outlined translations over original outside-bubble text. "
            "Use the existing bubble cleanup masks. The translation request also locates missed outside-bubble text.")
        form.addRow("Text cleanup", self.overlay_without_inpainting)
        form.addRow("", label("Leaves Japanese outside-bubble text underneath the translation. "
            "The same translation call handles missed sound effects; no inpainting models run.", "muted"))
        self.flux_status = label("", "muted")
        self.flux_button = QPushButton()
        self.flux_button.clicked.connect(self.toggle_flux_download)
        self.flux_progress = QProgressBar()
        self.flux_progress.setTextVisible(True)
        self.flux_progress.hide()
        flux_row = QHBoxLayout()
        flux_row.addWidget(self.flux_status, 1)
        flux_row.addWidget(self.flux_button)
        form.addRow("Inpainting model", flux_row)
        form.addRow("", self.flux_progress)
        self.flux = FluxDownload(self)
        self.flux.progress.connect(self.flux_progressed)
        self.flux.finished.connect(self.flux_finished)
        self.overlay_without_inpainting.toggled.connect(self.show_flux_state)
        self.show_flux_state()
        layout.addLayout(form)
        layout.addWidget(label("Your keys are saved securely for your Windows account.", "muted"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def show_flux_state(self, *_ignored, message=""):
        installed = flux_installed()
        self.flux_button.setVisible(not installed)
        self.flux_button.setText("Cancel download" if self.flux.running else f"Download ({FLUX_SIZE_TEXT})")
        if self.flux.running:
            text = "Downloading FLUX.2 Klein 4B…"
        elif installed:
            text = "FLUX.2 Klein 4B is installed."
        else:
            text = message or ("Not installed. Needed only when overlay is off."
                               if self.overlay_without_inpainting.isChecked()
                               else "Not installed. Download it before turning overlay off.")
        self.flux_status.setText(text)
        self.flux_progress.setVisible(self.flux.running)

    def toggle_flux_download(self):
        if self.flux.running:
            self.flux.cancel()
        else:
            self.flux.start()
        self.show_flux_state()

    def flux_progressed(self, done, total):
        gigabytes = done / 1e9
        if total:
            self.flux_progress.setRange(0, 1000)
            self.flux_progress.setValue(min(1000, int(1000 * done / total)))
            self.flux_progress.setFormat(f"{gigabytes:.2f} / {total / 1e9:.2f} GB")
        else:
            self.flux_progress.setRange(0, 0)
            self.flux_progress.setFormat(f"{gigabytes:.2f} GB")

    def flux_finished(self, installed, message):
        self.show_flux_state(message="" if installed else message)

    def reject(self):
        if self.flux.running and QMessageBox.question(self, "Download in progress",
                "Stop the model download? It resumes where it left off next time.")                 != QMessageBox.StandardButton.Yes:
            return
        self.flux.cancel()
        super().reject()

    def values(self):
        return dict(api_key=self.key.text().strip(), admin_api_key=self.admin_key.text().strip(),
                    **selected_model(self.model),
                    source_language=self.source.currentText(), target_language=self.target.currentText(),
                    overlay_without_inpainting=self.overlay_without_inpainting.isChecked(),
                    recommender=self.recommender, **self.panel_choice)

    def save(self):
        values = self.values()
        if not values["api_key"] or not values["model"]:
            QMessageBox.information(self, "Settings needed", "Enter your API key and model name.")
            return
        if not values["overlay_without_inpainting"] and not flux_installed():
            QMessageBox.information(self, "Model needed", "Turning overlay off needs the FLUX inpainting model. "
                                    "Download it first, or keep overlay on.")
            return
        if self.flux.running:
            QMessageBox.information(self, "Download in progress", "Wait for the model download to finish, or cancel it.")
            return
        try:
            save_preferences(values)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save settings", redact(exc, credential_values(values)))
            return
        self.accept()


class ZipWorker(QThread):
    exported = pyqtSignal(str, str)

    def __init__(self, batch, destination, parent=None):
        super().__init__(parent)
        self.batch, self.destination = copy.deepcopy(batch), destination

    def run(self):
        try:
            self.batch.export_zip(self.destination)
            self.exported.emit(self.destination, "")
        except Exception as exc:
            self.exported.emit("", str(exc))


class RecycleWorker(QThread):
    status = pyqtSignal(str)

    def __init__(self, store, manga_id, current_session, batch_id, parent=None):
        super().__init__(parent)
        self.store, self.manga_id = store, manga_id
        self.current_session, self.batch_id = current_session, batch_id
        self.removed, self.error = (), None

    def run(self):
        ole32 = None
        try:
            if os.name == "nt":
                # Qt initializes COM on the window thread; IFileOperation also
                # needs an apartment on this new thread to reach the Recycle Bin.
                import ctypes
                ole = ctypes.OleDLL("ole32")
                ole.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
                ole32 = ole
            self.removed = self.store.recycle_manga(self.manga_id, self.current_session,
                batch_id=self.batch_id, status=self.status.emit)
        except Exception as exc:
            self.error = exc
        finally:
            if ole32 is not None:
                ole32.CoUninitialize()


class RecycleDialog(QDialog):
    """Keep the event loop alive, but prevent edits until staging or rollback ends."""
    def __init__(self, parent=None, *, title="Deleting workspace", message="Checking saved files…"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        self.status = QLabel(message)
        layout.addWidget(self.status)
        progress = QProgressBar()
        progress.setRange(0, 0)
        layout.addWidget(progress)

    def reject(self):
        pass  # Escape cannot interrupt a file move or rollback.

    def closeEvent(self, event):
        event.ignore()


class RestoreWorker(QThread):
    status = pyqtSignal(str)

    def __init__(self, store, allow_legacy, parent=None):
        super().__init__(parent)
        self.store, self.allow_legacy = store, allow_legacy
        self.restored, self.error, self.image_info = None, None, {}

    def run(self):
        try:
            self.restored = self.store.load(allow_legacy=self.allow_legacy)
            if self.restored is None:
                return
            jobs = self.restored[0].jobs
            for index, job in enumerate(jobs):
                path = str(job.output or job.input_source)
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                self.image_info[job.id] = (path, reader.size())
                if index % 50 == 0:
                    self.status.emit(f"Reading page sizes… {index + 1}/{len(jobs)}")
        except Exception as exc:
            self.error = exc


class TitleBarRestart(QPushButton):
    """Owned, non-activating button over the native caption, beside Minimize."""

    def __init__(self, owner):
        super().__init__("\uE72C", owner)
        self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowDoesNotAcceptFocus
                            | Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAccessibleName("Restart app")
        self.setToolTip("Restart app")
        self.setStyleSheet("""
            QPushButton { background: #202020; border: none; border-radius: 0;
                          color: #f0f0f0; padding: 0; font: 14px 'Segoe MDL2 Assets'; }
            QPushButton:hover { background: #383838; }
            QPushButton:pressed { background: #484848; }
        """)
        self.realign = QTimer(self)
        self.realign.setSingleShot(True)
        self.realign.timeout.connect(self.sync_position)
        owner.installEventFilter(self)

    def eventFilter(self, owner, event):
        if event.type() in (QEvent.Type.Show, QEvent.Type.WindowStateChange,
                            QEvent.Type.WindowActivate, QEvent.Type.Resize):
            # Windows can report the previous frame during a maximized launch.
            if self.isVisible():
                self.sync_position()
            self.realign.start(80)
        elif event.type() == QEvent.Type.Move and self.isVisible():
            self.sync_position()
        elif event.type() == QEvent.Type.Hide:
            self.realign.stop()
            self.hide()
        return False

    def sync_position(self):
        owner = self.parentWidget()
        if not owner.isVisible() or owner.isMinimized() or owner.isFullScreen():
            self.hide()
            return
        self.position_button(owner)
        if not self.isVisible():
            self.show()
            self.position_button(owner)

    def position_button(self, owner):
        origin = owner.mapToGlobal(owner.rect().topLeft())
        left = owner.width() - 3 * 46
        height = min(30, max(22, origin.y() - owner.frameGeometry().top() - 2))
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            hwnd = wintypes.HWND(int(owner.winId()))
            buttons, frame = wintypes.RECT(), wintypes.RECT()
            client = wintypes.POINT()
            # DWMWA_CAPTION_BUTTON_BOUNDS uses physical pixels relative to the window.
            if (ctypes.windll.dwmapi.DwmGetWindowAttribute(
                    hwnd, 5, ctypes.byref(buttons), ctypes.sizeof(buttons)) == 0
                    and buttons.right > buttons.left > 0
                    and ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(frame))
                    and ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(client))):
                scale = owner.devicePixelRatioF()
                # Always reserve space for all three native caption buttons.
                left = min(left, round((frame.left + buttons.left - client.x) / scale))
                height = min(height, max(20, round((buttons.bottom - buttons.top) / scale)))
        self.setGeometry(origin.x() + left - 46, origin.y() - height, 46, height)


class MainWindow(QMainWindow):
    def __init__(self, preferences=None, worker_factory=BatchWorker, session_store=None, catalog=None,
                 enlarge_worker_factory=TextEnlargeWorker):
        super().__init__()
        configure_ui_fonts()
        self.setWindowTitle("Manga Translator")
        self.resize(1440, 950)
        self.setMinimumSize(1000, 650)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)
        self.preferences = preferences if preferences is not None else load_preferences()
        self.worker_factory = worker_factory
        self.enlarge_worker_factory = enlarge_worker_factory
        # The right panel either translates the batch or only enlarges its bubble lettering;
        # the last choice is remembered.
        self.enlarge_mode = self.preferences.get("panel_mode") == "enlarge"
        self.session_store = session_store
        self.catalog = catalog if catalog is not None else ServerCatalog(parent=self)
        self.library_store = LibraryStore(session_store.path.parent if session_store is not None else None)
        self.activity_sync = None
        self.activity_error = ''
        if catalog is None and self.catalog.valid_origin:
            from .activity_sync import ActivitySync
            try:
                self.activity_sync = ActivitySync(self.catalog.origin, self.library_store.directory, self)
                self.catalog.token = self.activity_sync.token
                self.library_store.activity_sync = self.activity_sync
                self.activity_sync.seed(self.library_store)
            except (OSError, ValueError, KeyError, TypeError):
                self.library_store.activity_sync = None
                self.activity_sync = None
                self.activity_error = 'Saved locally · App profile could not be loaded for sync'
        self.recycle_recovery_error = ""
        try:
            self.library_store.restore_recycled_workspaces()
        except (OSError, ValueError) as exc:
            self.recycle_recovery_error = str(exc)
        self.restoring_session = False
        self.loading_workspace = False
        self.recycling_workspace = False
        # Covers arrive one by one; the library is rebuilt once per burst.
        self.library_refresh_timer = QTimer(self)
        self.library_refresh_timer.setSingleShot(True)
        self.library_refresh_timer.setInterval(200)
        self.library_refresh_timer.timeout.connect(self.refresh_library)
        self.progress_stale = False     # whether a save must work out reading progress again
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(300)
        self.save_timer.timeout.connect(self.save_scheduled)
        # Redraw at most this often while a fast worker reports many pages per second.
        self.burst_timer = QTimer(self)
        self.burst_timer.setSingleShot(True)
        self.burst_timer.setInterval(150)
        self.burst_timer.timeout.connect(self.refresh_after_burst)
        self.batch = BatchState()
        self.worker = None
        self.billing_context = None
        # A translation left running in the other library (normal or demo) when switching:
        # dict(batch, worker, session, library, selected, view, aborting, notice). It keeps
        # saving there until that library is opened again, which takes it back.
        self.background = None
        self.zip_worker = None
        self.exporting = False
        self.closing = False
        self.aborting = False
        self.selected = None
        self.thumbnails, self.strip_images = {}, {}
        self.preview_jobs = {}
        self.preview_info = {}
        self.starting_preview = None
        # What each page's thumbnail and statistics row last showed. While enlarge threads run,
        # every Qt call waits for the interpreter lock, so refreshing all of a 1,000-page batch's
        # widgets several times a second froze the window; only pages that changed are touched.
        self.thumbnail_keys, self.table_rows = {}, []
        root = QWidget()
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.navigation = NavigationRail()
        shell.addWidget(self.navigation)
        self.navigation.hide()
        self.pages = QStackedWidget()
        shell.addWidget(self.pages, 1)
        self.translation_page = QWidget()
        self.pages.addWidget(self.translation_page)
        layout = QVBoxLayout(self.translation_page)
        layout.setContentsMargins(24, 20, 24, 24)
        self.workspace_header = MangaHeader(self.translation_page)
        self.workspace_header.libraryRequested.connect(lambda: self.show_page(1))
        self.workspace_header.mangaRequested.connect(self.navigate_back)
        self.workspace_header.settingsRequested.connect(self.open_settings)
        self.library_button = self.workspace_header.library
        self.upload = self.workspace_header.action
        self.upload.setText("Add images to this manga…")
        self.upload.clicked.connect(self.choose_more_files)
        self.clear_button = QPushButton("Clear batch")
        self.clear_button.setFixedWidth(110)
        self.clear_button.setMinimumHeight(38)
        self.clear_button.setToolTip("Move this batch to the Recycle Bin and start an empty batch of this manga")
        self.clear_button.clicked.connect(self.clear_current_batch)
        header_layout = self.workspace_header.layout()
        header_layout.insertWidget(header_layout.indexOf(self.upload), self.clear_button)
        self.settings_button = self.workspace_header.settings
        self.workspace_label = self.workspace_header.title
        layout.addWidget(self.workspace_header)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(self.splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.batch_label = label("Batch · 0 images", "heading")
        left_layout.addWidget(self.batch_label)
        self.left_scroll = WindowedScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_content = QWidget()
        self.left_items = QVBoxLayout(self.left_content)
        self.left_items.setContentsMargins(0, 0, 0, 0)
        self.left_items.addStretch()
        self.left_scroll.setWidget(self.left_content)
        left_layout.addWidget(self.left_scroll)
        left_layout.addWidget(label("Drop images or a folder here", "muted"))
        left.setMinimumWidth(250)
        self.splitter.addWidget(left)
        self.chapter_jump = ChapterJump(left, self.left_scroll)
        self.chapter_jump.jumpRequested.connect(self.jump_to_chapter)
        self.chapter_for_page = {}

        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        self.page_title = label("Your manga pages", "heading")
        middle_layout.addWidget(self.page_title)
        self.center_scroll = ZoomScrollArea()
        self.center_scroll.setWidgetResizable(True)
        self.center_content = QWidget()
        self.center_items = QVBoxLayout(self.center_content)
        self.center_items.setContentsMargins(0, 0, 0, 0)
        self.center_scroll.setWidget(self.center_content)
        middle_layout.addWidget(self.center_scroll)
        self.zoom_hint = label("Ctrl + drag up/down to zoom · Ctrl + double-click to fit the pane", "muted")
        middle_layout.addWidget(self.zoom_hint)
        self.splitter.addWidget(middle)

        self.translation_panel = QWidget()
        right = self.translation_panel
        right.setMinimumWidth(300)
        right.setMaximumWidth(340)
        right_layout = QVBoxLayout(right)
        self.panel_mode = QToolButton()
        self.panel_mode.setObjectName("panelMode")
        self.panel_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.panel_mode.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.panel_mode.setToolTip("Choose what this panel does with the batch")
        mode_menu = QMenu(self.panel_mode)
        mode_menu.setObjectName("panelModeMenu")
        self.mode_actions = {}
        for enlarge, text in ((False, "Translate batch"), (True, "Enlarge bubble text")):
            action = mode_menu.addAction(text)
            action.triggered.connect(lambda _checked, enlarge=enlarge: self.set_enlarge_mode(enlarge))
            self.mode_actions[enlarge] = action
        self.panel_mode.setMenu(mode_menu)
        right_layout.addWidget(self.panel_mode, 0, Qt.AlignmentFlag.AlignLeft)
        self.batch_summary = label("No images in this batch", "muted")
        right_layout.addWidget(self.batch_summary)
        self.model_row = QWidget()
        model_row = QHBoxLayout(self.model_row)
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.addWidget(label("Model", "muted"))
        self.model_choice = QComboBox()
        self.model_choice.setPlaceholderText("Select a model")
        self.model_choice.setToolTip("Model used for the next translation; saved with your settings.")
        self.model_choice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.show_model_choice()
        self.model_choice.activated.connect(lambda _index: self.choose_model())
        model_row.addWidget(self.model_choice, 1)
        right_layout.addWidget(self.model_row)
        self.size_row = QWidget()
        size_row = QHBoxLayout(self.size_row)
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.addWidget(label("Text size", "muted"))
        self.size_choice = QComboBox()
        self.size_choice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.size_choice.setToolTip("Bubble lettering grows by this factor. Where a bubble is too small, "
                                    "lines of words spill past its edge on paper. Fill each bubble keeps "
                                    "all text inside its bubble, as large as it fits.")
        for text, scale in SCALES:
            self.size_choice.addItem(text, scale)
        saved_scale = enlarge_scale(self.preferences.get("enlarge_scale")) or DEFAULT_SCALE
        self.size_choice.setCurrentIndex(min(range(len(SCALES)), key=lambda index: abs(SCALES[index][1] - saved_scale)))
        self.size_choice.currentIndexChanged.connect(self.enlarge_size_changed)
        size_row.addWidget(self.size_choice, 1)
        right_layout.addWidget(self.size_row)
        self.toned_choice = QCheckBox("Include text on screentone")
        self.toned_choice.setToolTip("Also enlarges white-edged lettering on screentone, gradients or black: "
                                     "tinted bubbles, caption boxes and narration over the art. Turn it off "
                                     "if it changes art it should not.")
        self.toned_choice.setChecked(self.preferences.get("enlarge_toned", DEFAULTS["enlarge_toned"]) is not False)
        self.toned_choice.toggled.connect(lambda _checked: self.remember_panel_choice())
        right_layout.addWidget(self.toned_choice)
        self.outside_choice = QCheckBox("Include outside-bubble text (experimental)")
        self.outside_choice.setToolTip("Enlarge outlined captions and narration over artwork. "
                                       "The app repairs the artwork under the old lettering. "
                                       "With Fill each bubble, outside text grows up to 1.75×.")
        self.outside_choice.setChecked(self.preferences.get("enlarge_outside") is True)
        self.outside_choice.toggled.connect(self.remember_panel_choice)
        right_layout.addWidget(self.outside_choice)
        self.show_panel_mode()
        self.translate = QPushButton("Translate")
        self.translate.setObjectName("primary")
        self.translate.clicked.connect(self.toggle_translation)
        right_layout.addWidget(self.translate)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        right_layout.addWidget(self.progress)
        self.notice = label("", "muted")
        right_layout.addWidget(self.notice)
        self.download = QPushButton("Download Finished · ZIP")
        self.download.clicked.connect(self.export_finished)
        right_layout.addWidget(self.download)
        right_layout.addWidget(label("Available when the whole batch finishes", "muted"))
        right_layout.addSpacing(12)
        # Always shown: timing, tokens, costs and per-image rows stay in view while translating.
        right_layout.addWidget(label("Statistics & per-image details", "statisticsHeading"))
        self.statistics_scroll = QScrollArea()
        self.statistics_scroll.setWidgetResizable(True)
        self.statistics_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        statistics = QWidget()
        statistics.setMinimumWidth(0)
        statistics.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        statistics_layout = QVBoxLayout(statistics)
        statistics_layout.setContentsMargins(0, 8, 4, 0)
        statistics_layout.setSpacing(12)
        metrics = QGridLayout()
        metrics.setColumnStretch(0, 1)
        self.metric_values = {}
        self.metric_labels = {}
        for row, (key, text) in enumerate((("median_seconds", "Median time / image"),
                                         ("total_seconds", "Total elapsed time"),
                                         ("median_tokens", "Median tokens / image"),
                                         ("total_tokens", "Total tokens"),
                                         ("median_cost", "Median cost / image (USD)"),
                                         ("total_cost", "Total estimated cost (USD)"))):
            self.metric_labels[key] = label(text, "muted")
            metrics.addWidget(self.metric_labels[key], row, 0)
            value = label("—")
            if key.endswith("cost"):
                value.setToolTip(f"Estimated from reported input, cached input and output usage. Includes failed requests. Standard rates verified {PRICING_DATE}: {PRICING_URL}")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.metric_values[key] = value
            metrics.addWidget(value, row, 1)
        statistics_layout.addLayout(metrics)
        self.billing_status = label("", "muted")
        self.billing_status.setToolTip("Allocated billed cost = spend since the pre-batch baseline × this image's "
            "token-cost estimate / the batch's recorded token-cost estimates. Includes failed requests "
            "and reported usage from active pages. Billing may lag; later checks can revise earlier allocations. "
            "Other use of the same translation API key can affect the amount. Estimates remain available.")
        statistics_layout.addWidget(self.billing_status)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Image / status", "Time", "Tokens", "USD"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(48)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setMinimumWidth(0)
        self.table.setMinimumHeight(200)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        # Fit those columns to the rows in view. By default Qt measures up to 1,000 rows after
        # every change, which took most of each refresh during a large batch.
        self.table.horizontalHeader().setResizeContentsPrecision(0)
        self.table.cellClicked.connect(lambda row, _: self.select_job(self.batch.jobs[row].id))
        statistics_layout.addWidget(self.table, 1)
        self.statistics_scroll.setWidget(statistics)
        right_layout.addWidget(self.statistics_scroll, 1)
        right_layout.addStretch()
        self.splitter.addWidget(right)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(2, False)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([250, 860, 320])
        if hasattr(self.catalog, "personalized"):
            self.catalog.personalized = self.recommendations_personalized()
        self.recommendation_page = LibraryPage(self.catalog)
        self.pages.addWidget(self.recommendation_page)
        self.navigation.pageRequested.connect(self.show_page)
        self.recommendation_page.uploadRequested.connect(self.choose_files)
        self.recommendation_page.historyRequested.connect(self.open_history_details)
        self.recommendation_page.deleteRequested.connect(self.delete_history_manga)
        self.recommendation_page.recommendationRequested.connect(self.show_manga_details)
        self.recommendation_page.recommenderChanged.connect(self.choose_recommender)
        self.details_page = MangaDetailsPage()
        self.restart_requested = False
        self.restart_button = TitleBarRestart(self)
        self.restart_button.clicked.connect(self.restart_app)
        self.pages.addWidget(self.details_page)
        self.details_page.backRequested.connect(lambda: self.show_page(1))
        self.details_page.uploadRequested.connect(self.upload_from_details)
        self.details_page.batchRequested.connect(self.open_history_batch)
        self.details_page.readRequested.connect(self.read_history_batch)
        self.details_page.chaptersRequested.connect(self.edit_batch_chapters)
        self.details_page.deleteRequested.connect(lambda batch_id: self.delete_history_manga(batch_id, whole_manga=False))
        self.details_page.ratingChanged.connect(self.save_manga_rating)
        self.details_page.activityChanged.connect(self.save_manga_activity)
        self.details_page.syncRequested.connect(self.retry_activity_sync)
        if self.activity_sync is not None:
            self.connect_activity_sync(self.activity_sync)
            QTimer.singleShot(0, self.activity_sync.start)
        self.details_page.settingsRequested.connect(self.open_settings)
        if isinstance(self.catalog, ServerCatalog):
            self.catalog.coverReady.connect(self.catalog_cover_ready)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(250)
        self.show_empty()
        self.refresh()
        self.restore_session()
        self.splitter.splitterMoved.connect(self.schedule_save)
        self.left_scroll.verticalScrollBar().valueChanged.connect(self.schedule_view_save)
        self.center_scroll.verticalScrollBar().valueChanged.connect(self.schedule_view_save)
        self.center_scroll.verticalScrollBar().valueChanged.connect(self.follow_scroll)
        self.center_scroll.zoomChanged.connect(self.schedule_save)
        self.show_page(1)
        QApplication.instance().installEventFilter(self)
        from .demo_mode import DemoModeController
        self.demo_mode = DemoModeController(self)
        if self.recycle_recovery_error:
            QTimer.singleShot(0, lambda: QMessageBox.warning(self, "Workspace recovery", self.recycle_recovery_error))

    def restart_app(self):
        if self.closing or self.recycling_workspace or self.loading_workspace:
            return
        if self.batch.running or self.background_running() or self.exporting:
            if QMessageBox.question(self, "Restart app",
                    "Restarting will interrupt active processing. "
                    "Completed pages will be kept. Restart now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        page = self.pages.currentIndex()
        self.restart_location = dict(page=page, demo=self.demo_mode.active)
        if page == 2 and self.details_page.manga:
            results = self.details_page.results
            self.restart_location.update(manga=self.details_page.manga.metadata(),
                                         row=results.currentRow(), scroll=results.verticalScrollBar().value())
        elif page == 1:
            for name in ("history", "recommendations"):
                gallery = getattr(self.recommendation_page, name).gallery
                self.restart_location[name] = gallery.horizontalScrollBar().value()
        else:
            self.restart_location.update(batch=self.batch.batch_id,
                                         left=self.left_scroll.verticalScrollBar().value(),
                                         center=self.center_scroll.verticalScrollBar().value())
        self.restart_requested = True
        if not self.close() and not self.closing:
            self.restart_requested = False

    def restore_restart_location(self, location):
        if location.get("demo") and not self.demo_mode.enter():
            return
        page = location.get("page")
        if page == 0 and location.get("batch") == self.batch.batch_id:
            # Apply scroll offsets after the workspace has its visible dimensions.
            self.show_page(0)
            def restore_scroll():
                self.center_scroll.verticalScrollBar().setValue(location["center"])
                self.left_scroll.verticalScrollBar().setValue(location["left"])
            QTimer.singleShot(0, restore_scroll)
        elif page == 2 and location.get("manga"):
            manga = MangaTitle(**location["manga"])
            if isinstance(self.catalog, ServerCatalog):
                self.catalog.restore(manga)
            self.show_manga_details(manga.id)
            results = self.details_page.results
            results.setCurrentRow(location["row"])
            QTimer.singleShot(0, lambda: results.verticalScrollBar().setValue(location["scroll"]))
        elif page == 1:
            for name in ("history", "recommendations"):
                bar = getattr(self.recommendation_page, name).gallery.horizontalScrollBar()
                value = location.get(name, 0)
                if value and not bar.maximum():
                    def restore(low, high, bar=bar, value=value):
                        if high:
                            bar.setValue(value)
                    bar.rangeChanged.connect(restore, Qt.ConnectionType.SingleShotConnection)
                else:
                    bar.setValue(value)

    def navigate_back(self):
        if self.pages.currentIndex() == 2:
            self.show_page(1)
        elif self.pages.currentIndex() == 0:
            if self.batch.manga:
                self.show_manga_details(self.batch.manga["id"])
            else:
                self.show_page(1)

    def eventFilter(self, watched, event):
        # App-level filtering also catches events over child lists and images.
        if (isinstance(watched, QWidget) and watched.window() is self
                and QApplication.activeModalWidget() is None):
            if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                if event.button() == Qt.MouseButton.BackButton:
                    if event.type() == QEvent.Type.MouseButtonRelease:
                        self.navigate_back()
                    return True
            elif event.type() == QEvent.Type.KeyPress:
                # Popups and dialogs are their own windows, so Esc still closes them first.
                if (event.key() == Qt.Key.Key_Back or
                        (event.key() == Qt.Key.Key_Escape and not event.modifiers()) or
                        (event.key() == Qt.Key.Key_Left and event.modifiers() & Qt.KeyboardModifier.AltModifier)):
                    if not event.isAutoRepeat():
                        self.navigate_back()
                    return True
        return super().eventFilter(watched, event)

    def show_page(self, index):
        self.pages.setCurrentIndex(index)
        self.navigation.buttons.button(1 if index == 2 else index).setChecked(True)
        if index == 1:
            self.refresh_library()

    def refresh_library(self):
        if self.recycling_workspace or self.loading_workspace:
            return
        entries = self.history_entries()
        ratings = {manga_id: self.library_store.rating(manga_id) for manga_id in {entry.manga_id for entry in entries}}
        self.recommendation_page.set_history(entries, ratings)
        personalized = len(ratings) >= RECOMMENDATION_CUTOFF
        if getattr(self.catalog, "personalized", personalized) != personalized:
            self.catalog.personalized = personalized
            self.catalog.reload_recommendations()

    def recommendations_personalized(self):
        """Whether History holds enough titles for model picks."""
        return len({entry.manga_id for entry in self.library_store.entries()}) >= RECOMMENDATION_CUTOFF

    def refresh_workspace_header(self):
        metadata = self.batch.manga
        manga = next((title for title in self.catalog.titles if title.id == metadata.get("id")), None)
        if manga is None and metadata:
            manga = MangaTitle(metadata["id"], metadata["title"], source=metadata.get("source", ""),
                               cover_url=metadata.get("cover_url", ""),
                               cover_version=metadata.get("cover_version", 0))
            if isinstance(self.catalog, ServerCatalog) and manga.source == "server":
                manga = self.catalog.restore(manga)
        self.workspace_header.set_manga(metadata.get("title", "Batch workspace"),
                                         manga.cover if manga is not None else "", len(self.batch.jobs))
        self.workspace_header.manga_link.setEnabled(bool(metadata))

    def history_entries(self, manga_id=None):
        entries = self.library_store.entries(manga_id=manga_id)
        if not isinstance(self.catalog, ServerCatalog):
            return entries
        result = []
        for entry in entries:
            if entry.source == "server":
                title = self.catalog.restore(MangaTitle(entry.manga_id, entry.title, source="server",
                    cover_url=entry.cover_url, cover_version=entry.cover_version))
                entry = replace(entry, cover=title.cover)
            result.append(entry)
        return result

    def catalog_cover_ready(self, manga_id):
        self.library_refresh_timer.start()
        if self.batch.manga.get("id") == manga_id:
            self.refresh_workspace_header()
        if self.details_page.manga is not None and self.details_page.manga.id == manga_id:
            self.details_page.update_cover(self.catalog.get(manga_id))

    def open_history_details(self, batch_id):
        entry = next((entry for entry in self.library_store.entries() if entry.id == batch_id), None)
        if entry is not None:
            self.show_manga_details(entry.manga_id)

    def clear_current_batch(self):
        """Clear batch deletes the batch, like Delete on its row, and keeps the title open."""
        batch_id = self.batch.batch_id
        if self.batch.jobs and any(entry.id == batch_id for entry in self.library_store.entries()):
            self.delete_history_manga(batch_id, whole_manga=False, keep_title=True)
        else:
            self.clear_batch(keep_manga=True)

    def delete_history_manga(self, batch_id, whole_manga=True, *, keep_title=False):
        if self.closing or self.restoring_session or self.recycling_workspace or self.loading_workspace:
            return
        entry = next((entry for entry in self.library_store.entries() if entry.id == batch_id), None)
        if entry is None:
            return
        # Other batches can go while one translates or exports; that batch itself waits.
        if not self.can_change_batch() and (batch_id == self.batch.batch_id or (
                whole_manga and self.batch.manga.get("id") == entry.manga_id)):
            QMessageBox.information(self, "Workspace in use",
                "This batch is translating or saving a ZIP. Finish or abort the translation, or wait for "
                "the ZIP, before deleting it." if not whole_manga else
                "A batch of this manga is translating or saving a ZIP. Finish or abort the translation, or "
                "wait for the ZIP, before deleting the manga.")
            return
        self.save_session(progress=False)
        self.save_timer.stop()
        self.recycling_workspace = True
        dialog = None
        try:
            if self.batch.manga.get("id") == entry.manga_id and (whole_manga or self.batch.batch_id == batch_id):
                if self.worker is not None and hasattr(self.worker, "stop_billing"):
                    self.worker.stop_billing()
                self.billing_context = None
            dialog = RecycleDialog(self)
            worker = RecycleWorker(self.library_store, entry.manga_id,
                self.session_store.path if self.session_store is not None else None,
                None if whole_manga else batch_id, dialog)
            worker.status.connect(dialog.status.setText)
            worker.finished.connect(dialog.accept)
            # Start after exec opens the dialog, including for very fast deletes.
            QTimer.singleShot(0, worker.start)
            dialog.exec()
            worker.wait()
            removed = worker.removed
            if worker.error is not None:
                raise worker.error
        except Exception as exc:
            QMessageBox.warning(self, "Could not delete workspace", redact(exc, credential_values(self.preferences)))
            return
        finally:
            self.recycling_workspace = False
            self.schedule_save(progress=False)
            self.library_refresh_timer.start()
            if dialog is not None:
                dialog.deleteLater()
        if self.batch.batch_id in removed:
            self.restoring_session = False
            # An empty active session cannot recreate the deleted batch.
            self.clear_batch(keep_manga=keep_title)
        if not keep_title and not self.library_store.entries(manga_id=entry.manga_id):
            # The title left the library: its rating and activity go too, on the server as well.
            try:
                self.library_store.forget(entry.manga_id)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could not remove activity",
                                    "The manga was deleted, but its rating and reading activity could not be "
                                    "removed: " + redact(exc, credential_values(self.preferences)))
        if not whole_manga:
            remaining = self.history_entries(manga_id=entry.manga_id)
            self.details_page.set_batches(remaining)
            self.refresh_library()
            if remaining or keep_title:
                return  # Clear batch stays in the workspace, ready for new images.
            if (self.pages.currentWidget() is self.details_page and self.details_page.manga is not None
                    and self.details_page.manga.id == entry.manga_id):
                self.refresh_activity_details()
                return
        if self.details_page.manga is not None and self.details_page.manga.id == entry.manga_id:
            self.details_page.set_batches([])
        self.show_page(1)

    def show_manga_details(self, title_id):
        entries = self.history_entries(manga_id=title_id)
        manga = next((title for title in self.catalog.titles if title.id == title_id), None)
        if manga is None and entries:
            manga = MangaTitle(title_id, entries[0].title, cover=entries[0].cover, source=entries[0].source)
        if manga is None:
            return
        self.details_page.set_manga(manga, self.library_store.rating(title_id), entries,
                                    cover=entries[0].cover if entries else "")
        self.refresh_activity_details()
        self.details_page.upload.setEnabled(self.can_change_batch())
        self.show_page(2)

    def upload_from_details(self):
        if self.details_page.manga is not None:
            self.choose_images_for_manga(self.details_page.manga)

    def save_manga_rating(self, title_id, rating):
        try:
            self.library_store.set_rating(title_id, rating)
            self.refresh_library()
        except (OSError, ValueError):
            self.details_page.set_rating(self.library_store.rating(title_id))
            self.details_page.rating_status.setText("Could not save your rating. Please try again.")

    def save_manga_activity(self, title_id, status, favorite, repeat):
        try:
            self.library_store.set_activity(title_id, status, favorite, repeat)
        except (OSError, ValueError):
            self.details_page.rating_status.setText('Could not save your reading activity. Please try again.')
            self.refresh_activity_details()

    def refresh_activity_details(self):
        manga = self.details_page.manga
        if manga is None:
            return
        sync = self.library_store.activity_sync
        if self.library_store.entries(manga.id):
            try:
                self.library_store.mark_reading(manga.id)
            except (OSError, ValueError):
                pass
        self.details_page.set_rating(self.library_store.rating(manga.id))
        self.details_page.set_activity(self.library_store.activity_values(manga.id),
            sync.message if sync else self.activity_error or 'Saved on this computer', enabled=sync is not None)

    def connect_activity_sync(self, sync):
        """Follow a profile's sync only while its library (normal or demo) is open."""
        def current(handler):
            return lambda *args: handler(*args) if self.library_store.activity_sync is sync else None
        sync.statusChanged.connect(current(self.activity_sync_status))
        sync.recordsChanged.connect(current(self.refresh_activity_details))
        sync.recommendationsOutdated.connect(current(self.reload_recommendations))

    def activity_sync_status(self, message):
        if self.library_store.activity_sync is not None:
            self.details_page.set_sync_status(message)

    def reload_recommendations(self):
        if hasattr(self.catalog, "reload_recommendations"):
            self.catalog.reload_recommendations()

    def choose_recommender(self, model):
        """Switch the demo's Recommendations shelf between LightGCN and BIPN and remember the choice."""
        if getattr(self.catalog, "recommender", model) == model:
            return
        self.catalog.recommender = self.preferences["recommender"] = model
        try:
            save_preferences(self.preferences)
        except OSError as exc:
            self.notice.setText("Could not remember the recommendation model: "
                                + redact(exc, credential_values(self.preferences)))
        self.catalog.reload_recommendations()

    def retry_activity_sync(self):
        sync = self.library_store.activity_sync
        if sync is not None:
            sync.timer.stop()
            sync.flush()

    def background_running(self):
        return self.background is not None and self.background["worker"].isRunning()

    def can_change_batch(self):
        return not (self.batch.running or self.exporting or self.closing or self.recycling_workspace or self.loading_workspace
                    or (self.worker is not None and self.worker.isRunning()))

    def open_history_batch(self, batch_id):
        if batch_id == self.batch.batch_id and self.batch.jobs:
            self.refresh()
            self.show_page(0)
            return
        if not self.can_change_batch():
            QMessageBox.information(self, "Batch in progress", "Finish or abort the active batch before opening another manga.")
            return
        self.save_session(progress=False)
        if self.worker is not None and hasattr(self.worker, "stop_billing"):
            self.worker.stop_billing()
        self.billing_context = None
        try:
            restored = self.restore_session(self.library_store.session(batch_id))
        except ValueError:
            restored = False
        if restored:
            self.show_page(0)
        else:
            QMessageBox.warning(self, "Batch unavailable", "This saved batch could not be restored.")

    def edit_batch_chapters(self, batch_id):
        from .chapter_dialog import ChapterDialog
        dialog = ChapterDialog(self.library_store.page_chapters(batch_id), self)
        result = dialog.exec()
        if result == QDialog.DialogCode.Rejected:
            return
        try:
            self.library_store.set_chapter_starts(batch_id, None if result == ChapterDialog.RESET else dialog.starts())
        except (OSError, ValueError):
            self.details_page.rating_status.setText('Could not save the chapter changes. Please try again.')
            return
        if batch_id == self.batch.batch_id:
            self.rebuild_chapter_jump()
        manga = self.details_page.manga
        if manga is not None:
            self.details_page.set_batches(self.history_entries(manga.id))
            try:
                self.library_store.refresh_progress(manga.id)
            except (OSError, ValueError):
                self.details_page.rating_status.setText('Could not queue the chapter progress for sync.')

    def read_history_batch(self, batch_id):
        if self.batch.running and self.batch.batch_id == batch_id:
            batch = self.batch
        else:
            self.save_session()
            try:
                restored = self.library_store.session(batch_id).load(allow_legacy=False)
            except ValueError:
                restored = None
            if restored is None:
                QMessageBox.warning(self, "Batch unavailable", "This saved batch could not be read.")
                return
            batch = restored[0]
        folder = self.library_store.directory / f"reading-{batch_id}"
        try:
            pages = reading_pages(batch, folder)
        except OSError as exc:
            QMessageBox.warning(self, "Could not open pages", redact(exc, credential_values(self.preferences)))
            return
        if not any(pages):
            QMessageBox.warning(self, "Pages unavailable",
                                "These pages are unavailable. Open the batch in the workspace to restore them.")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            QMessageBox.warning(self, "Folder unavailable", "Windows could not open the batch folder in File Explorer.")
            return
        missing = sum(page is None and job.status in {"complete", "failed"} for page, job in zip(pages, batch.jobs))
        if missing:
            self.details_page.rating_status.setText(
                f"{missing} of {len(pages)} pages are unavailable; "
                "open the batch in the workspace to restore them.")

    def open_history_page(self, page_id):
        self.show_page(0)
        self.select_job(page_id)

    def schedule_save(self, *args, progress=True):
        # Reading progress re-reads every batch of the manga and checks each finished page's
        # file (0.6 s for 1,242 pages), so it is worked out again only when pages may have changed.
        self.progress_stale = self.progress_stale or progress
        if self.session_store is not None and not self.restoring_session:
            if self.batch.running:
                # Pages report many times a second during a run; saving a large batch each
                # time starved the window. Save every 2 s instead of waiting for a pause.
                if not self.save_timer.isActive():
                    self.save_timer.start(2000)
            else:
                self.save_timer.start(300)

    def save_scheduled(self):
        self.save_session(progress=self.progress_stale)

    def schedule_view_save(self, *args):
        """Scrolling, resizing or highlighting a page saves where the view is, nothing else."""
        self.schedule_save(progress=False)

    def session_view(self):
        return dict(width=self.width(), height=self.height(), maximized=self.isMaximized(), panes=self.splitter.sizes(),
                    left_scroll=self.left_scroll.verticalScrollBar().value(),
                    center_scroll=self.center_scroll.verticalScrollBar().value(), image_zoom=self.center_scroll.zoom)

    def save_background(self):
        """Saves the background translation to its own library's session and History."""
        run = self.background
        try:
            for store in (run["session"], run["library"]):
                store.save(run["batch"], run["selected"], run["view"], credential_values(self.preferences))
        except OSError:
            run["notice"] = "Workspace could not be saved. Your translated image files are still saved."

    def save_session(self, progress=True):
        if (self.session_store is None or self.restoring_session or self.recycling_workspace
                or self.loading_workspace or getattr(self, "switching_demo", False)):
            return
        self.save_timer.stop()
        view = self.session_view()
        try:
            self.session_store.save(self.batch, self.selected, view, credential_values(self.preferences))
            progress = progress and not self.batch.running
            self.library_store.save(self.batch, self.selected, view, credential_values(self.preferences),
                                    progress=progress)
            if progress:
                self.progress_stale = False
            if self.pages.currentIndex() == 1:
                self.refresh_library()
            elif self.pages.currentIndex() == 2 and self.details_page.manga is not None:
                self.details_page.set_batches(self.history_entries(self.details_page.manga.id))
        except OSError:
            self.notice.setText("Workspace could not be saved. Your translated image files are still saved.")

    def restore_session(self, store=None):
        if self.session_store is None or self.loading_workspace:
            return False
        source = store if store is not None else self.session_store
        image_info = None
        if not source.path.is_file() and not source.runs.is_dir():
            return False
        dialog = RecycleDialog(self, title="Opening batch", message="Loading saved workspace…")
        worker = RestoreWorker(source, store is None, dialog)
        worker.status.connect(dialog.status.setText)
        worker.finished.connect(dialog.accept)
        self.loading_workspace = True
        self.save_timer.stop()
        try:
            QTimer.singleShot(0, worker.start)
            dialog.exec()
            worker.wait()
            if worker.error is not None:
                self.notice.setText("Could not open the saved workspace: "
                                    + redact(worker.error, credential_values(self.preferences)))
                return False
            restored, image_info = worker.restored, worker.image_info
        finally:
            self.loading_workspace = False
            dialog.deleteLater()
        if restored is None:
            return False
        self.restoring_session = True
        self.batch, selected, view, message = restored
        if self.batch.enlarge_scale is None and any(job.enlarged for job in self.batch.jobs):
            # Older batches did not record their size. Use the saved dropdown selection on first open.
            self.batch.enlarge_scale = self.size_choice.currentData()
        zoom = view.get("image_zoom")
        if isinstance(zoom, (int, float)) and .25 <= zoom <= 4:
            self.center_scroll.set_zoom(zoom)
        if self.batch.jobs:
            self.clear_layout(self.center_items)
            self.rebuild_left(image_info)
            self.selected = None
            self.select_job(selected)
        width, height = view.get("width"), view.get("height")
        if isinstance(width, int) and isinstance(height, int):
            self.resize(max(1000, min(10000, width)), max(650, min(10000, height)))
        if view.get("maximized") is True:
            self.setWindowState(Qt.WindowState.WindowMaximized)
        panes = view.get("panes")
        if isinstance(panes, list) and len(panes) == 3 and all(isinstance(size, int) and size >= 0 for size in panes):
            # Transfer space from old wide statistics panes to the page preview.
            right_width = min(self.translation_panel.maximumWidth(),
                              max(self.translation_panel.minimumWidth(), panes[2]))
            self.splitter.setSizes([panes[0], max(0, panes[1] + panes[2] - right_width), right_width])
        self.notice.setText("" if message in {"Workspace and statistics restored.",
                                             "Workspace and statistics recovered from the saved run."} else message)
        self.refresh()

        def finish_restore():
            for name, scroll in (("left_scroll", self.left_scroll), ("center_scroll", self.center_scroll)):
                value = view.get(name)
                if isinstance(value, int) and value >= 0:
                    scroll.verticalScrollBar().setValue(value)
            self.restoring_session = False
            self.save_session(progress=False)
            self.center_scroll.viewport().update()
        QTimer.singleShot(0, finish_restore)
        return True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "save_timer"):
            self.schedule_view_save()

    def show_empty(self):
        self.center_items.addWidget(label("Upload a batch to get started", "heading"))
        self.center_items.addWidget(label("Pages appear here as one continuous scroll. Click a thumbnail on the left to jump to that page.", "muted"))
        self.center_items.addStretch()

    def select_manga(self, query="", *, image_import=False):
        dialog = TitleSelectionDialog(self.catalog, self, query=query, image_import=image_import)
        return dialog.selected_title if dialog.exec() == QDialog.DialogCode.Accepted else None

    def choose_files(self, checked=False, *, query=""):
        if not self.can_change_batch():
            return
        manga = self.select_manga(query)
        if manga is None:
            return
        self.show_manga_details(manga.id)

    def ask_for_pages(self, caption):
        """Open the native Windows image picker directly."""
        return QFileDialog.getOpenFileNames(self, caption, str(IMAGE_FOLDER), "Images (*.png *.jpg *.jpeg *.webp)")[0]

    def choose_images_for_manga(self, manga):
        if not self.can_change_batch():
            return
        paths = self.ask_for_pages(f"Choose images for {manga.title}")
        if paths:
            self.start_manga_batch(manga, paths)

    def choose_more_files(self):
        if not self.can_change_batch():
            return
        if not self.batch.manga:
            self.choose_files()
            return
        paths = self.ask_for_pages(f"Add images to {self.batch.manga['title']}")
        if paths:
            self.add_paths(paths)

    def start_manga_batch(self, manga, paths):
        if not self.can_change_batch():
            return False
        batch = BatchState(manga=manga.metadata())
        batch.add(self.expand_paths(paths))
        if not batch.jobs:
            QMessageBox.information(self, "No images", "Choose PNG, JPG, JPEG or WebP images.")
            return False
        self.save_session()
        self.clear_batch()
        self.batch = batch
        self.rebuild_left()
        self.select_job(batch.jobs[0].id)
        self.show_page(0)
        self.notice.clear()
        self.refresh()
        self.save_session()
        return True

    @staticmethod
    def expand_paths(paths):
        expanded = []
        for raw in paths:
            path = Path(raw)
            if path.is_dir():
                expanded.extend(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in EXTENSIONS)
            else:
                expanded.append(path)
        return expanded

    def add_paths(self, paths):
        if not paths or not self.can_change_batch():
            return
        if self.pages.currentIndex() == 2 and self.details_page.manga is not None:
            self.start_manga_batch(self.details_page.manga, paths)
            return
        if not self.batch.manga or self.pages.currentIndex() == 1:
            manga = self.select_manga(image_import=True)
            if manga is not None:
                self.start_manga_batch(manga, paths)
            return
        added = self.batch.add(self.expand_paths(paths))
        if not added:
            return
        self.rebuild_left()
        if self.selected is None:
            self.select_job(self.batch.jobs[0].id)
        self.notice.clear()
        self.refresh()
        self.save_session()

    def clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()

    def clear_windowed_previews(self):
        self.center_scroll.clear_rows()
        self.left_scroll.clear_rows()
        self.preview_jobs.clear()
        self.preview_info.clear()

    def clear_batch(self, *, keep_manga=False):
        """Empty the workspace. keep_manga starts a new empty batch of the same title,
        so images can be added without choosing it again."""
        if self.batch.running or self.exporting:
            return
        if self.worker is not None and hasattr(self.worker, "stop_billing"):
            self.worker.stop_billing()
        self.billing_context = None
        self.batch = BatchState(manga=dict(self.batch.manga)) if keep_manga and self.batch.manga else BatchState()
        self.selected = None
        self.clear_windowed_previews()
        self.thumbnails.clear()
        self.strip_images.clear()
        self.chapter_for_page.clear()
        self.chapter_jump.set_chapters([])
        self.center_scroll.set_zoom(1.)
        self.clear_layout(self.left_items)
        self.left_items.addStretch()
        self.clear_layout(self.center_items)
        self.show_empty()
        self.page_title.setText("Your manga pages")
        self.notice.clear()
        self.refresh()
        self.save_session()

    def rebuild_left(self, image_info=None):
        previous_info = self.preview_info.copy()
        self.clear_windowed_previews()
        self.clear_layout(self.left_items)
        self.thumbnails.clear()
        self.thumbnail_keys.clear()
        # On Windows, multi-million-pixel child widgets can paint stale strips
        # after a scroll jump. Keep those batches in scrollbar coordinates.
        if len(self.batch.jobs) >= 512 or (image_info and sum(
                fitted_size(size, self.center_scroll.zoom, self.center_scroll.fit_width).height()
                for _, size in image_info.values()) >= 500_000):
            self.rebuild_windowed_previews(image_info or previous_info)
            self.rebuild_chapter_jump()
            return
        for job in self.batch.jobs:
            path, size = image_info[job.id] if image_info is not None else (job.output or job.input_source, None)
            card = self.make_thumbnail(job, path, size)
            self.left_items.addWidget(card)
            self.thumbnails[job.id] = (card, *card.preview_parts)
        self.left_items.addStretch()
        if self.thumbnails:
            # A mouse-wheel notch (three lines in Windows by default) moves one page card.
            card = next(iter(self.thumbnails.values()))[0]
            self.left_scroll.verticalScrollBar().setSingleStep(
                max(1, round((card.sizeHint().height() + max(0, self.left_items.spacing())) / 3)))
        self.rebuild_strip(image_info)
        self.rebuild_chapter_jump()
        self.update_thumbnail_states()

    def make_thumbnail(self, job, path, size, parent=None):
        card = QFrame(parent)
        card.setObjectName("card")
        stack = QVBoxLayout(card)
        image = Thumbnail(path, lambda page_id=job.id: self.select_job(page_id), source_size=size)
        stack.addWidget(image)
        stack.addWidget(label(job.source.name))
        status = label(job.status.title(), "muted")
        stack.addWidget(status)
        card.preview_parts = (image, status)
        return card

    def rebuild_windowed_previews(self, image_info):
        self.clear_layout(self.center_items)
        self.strip_images.clear()
        self.preview_jobs = {job.id: job for job in self.batch.jobs}
        for page_id, job in self.preview_jobs.items():
            path = str(job.output or job.input_source)
            known = image_info.get(page_id)
            if known is not None and known[0] == path:
                self.preview_info[page_id] = known
            else:
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                self.preview_info[page_id] = (path, reader.size())
            self.thumbnail_keys[page_id] = (job.output, job.source_backup)
        self.left_scroll.set_rows(self.preview_jobs, lambda _, width: QSize(width, 244),
                                  self.mount_thumbnail, gap=6)
        self.left_scroll.verticalScrollBar().setSingleStep(83)
        self.center_scroll.set_rows(self.preview_jobs, self.windowed_page_size, self.mount_page, horizontal=True)
        self.update_thumbnail_states()

    def windowed_page_size(self, page_id, width):
        return fitted_size(self.preview_info[page_id][1], self.center_scroll.zoom, width)

    def mount_thumbnail(self, page_id, parent):
        job = self.preview_jobs[page_id]
        path, size = self.preview_info[page_id]
        card = self.make_thumbnail(job, path, size, parent)
        self.update_thumbnail_card(job, card, *card.preview_parts, self.preview_active(job))
        return card

    def mount_page(self, page_id, parent):
        job = self.preview_jobs[page_id]
        path, size = self.preview_info[page_id]
        image = ImageView(path, parent=parent, source_size=size)
        self.center_scroll.watch(image)
        image.set_active(self.preview_active(job))
        return image

    def rebuild_chapter_jump(self):
        labels = self.library_store.navigation_chapters(self.batch.batch_id, (job.source for job in self.batch.jobs))
        entries, self.chapter_for_page = [], {}
        previous, target = None, None
        for job, chapter in zip(self.batch.jobs, labels):
            if chapter is not None and chapter != previous:
                entries.append((chapter, job.id))
                target = job.id
            self.chapter_for_page[job.id] = target
            previous = chapter
        self.chapter_jump.set_chapters(entries)
        self.chapter_jump.set_current(self.chapter_for_page.get(self.selected))

    def jump_to_chapter(self, page_id):
        self.select_job(page_id)
        if page_id in self.preview_jobs:
            self.left_scroll.scroll_to_row(page_id, align_top=True)
        if page_id in self.thumbnails:
            self.left_content.layout().activate()
            self.left_scroll.verticalScrollBar().setValue(self.thumbnails[page_id][0].y())

    def rebuild_strip(self, image_info=None):
        """One continuous scroll of every page, each at its source size or fitted to the pane width."""
        self.clear_layout(self.center_items)
        self.strip_images.clear()
        self.center_items.setSpacing(0)
        for job in self.batch.jobs:
            path, size = image_info[job.id] if image_info is not None else (job.output or job.input_source, None)
            image = ImageView(path, source_size=size)
            self.center_scroll.watch(image)
            self.center_items.addWidget(image, 0, Qt.AlignmentFlag.AlignHCenter)
            self.strip_images[job.id] = image
        self.center_items.addStretch()

    def update_thumbnail_states(self):
        # The worker reports a page only after it has spawned and loaded its models, so the next
        # queued page shows "Translating…" from the moment the batch starts until then.
        self.starting_preview = None
        if self.batch.running and not any(job.status == "translating" for job in self.batch.jobs):
            self.starting_preview = next((job.id for job in self.batch.jobs if job.status == "queued"), None)
        if self.preview_jobs:
            self.update_windowed_previews()
            return
        for job in self.batch.jobs:
            active = self.preview_active(job)
            selected = job.id == self.selected
            key = (job.output, job.source_backup, active, job.status_text, bool(job.warnings), job.notice_text, selected)
            if self.thumbnail_keys.get(job.id) == key:
                continue
            self.thumbnail_keys[job.id] = key
            card, image, status = self.thumbnails[job.id]
            path = str(job.output or job.input_source)
            if image.path != path:
                image.set_path(path)
            self.update_thumbnail_card(job, card, image, status, active)
            page = self.strip_images.get(job.id)
            if page is not None:
                if page.path != path:
                    page.set_path(path)
                page.set_active(active)

    def preview_active(self, job):
        return (job.status == "translating" or job.id == self.starting_preview) and not self.aborting

    def update_thumbnail_card(self, job, card, image, status, active):
        image.set_active(active)
        status.setText(job.status_text)
        status.setStyleSheet("color: #f0bd64;" if job.warnings else "")
        card.setToolTip(job.notice_text or str(job.source))
        selected = job.id == self.selected
        if card.property("selected") != selected:
            card.setProperty("selected", selected)
            card.style().unpolish(card)
            card.style().polish(card)

    def update_windowed_previews(self):
        resized = False
        for page_id, job in self.preview_jobs.items():
            key = (job.output, job.source_backup)
            if key == self.thumbnail_keys.get(page_id):
                continue
            self.thumbnail_keys[page_id] = key
            path = str(job.output or job.input_source)
            old_path, old_size = self.preview_info[page_id]
            if path != old_path:
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                size = reader.size()
                self.preview_info[page_id] = (path, size)
                resized = resized or size != old_size
        for page_id in self.left_scroll.rows.keys() | self.center_scroll.rows.keys():
            self.update_windowed_row(page_id)
        if resized:
            self.center_scroll.update_row_sizes()

    def update_windowed_row(self, page_id):
        job = self.preview_jobs[page_id]
        path, size = self.preview_info[page_id]
        active = self.preview_active(job)
        card = self.left_scroll.rows.get(page_id)
        if card is not None:
            image, status = card.preview_parts
            if image.path != path:
                image.set_path(path, size)
            self.update_thumbnail_card(job, card, image, status, active)
        image = self.center_scroll.rows.get(page_id)
        if image is not None:
            if image.path != path:
                image.set_path(path, size)
            image.set_active(active)

    def selected_job(self):
        if self.preview_jobs:
            return self.preview_jobs.get(self.selected)
        return next((job for job in self.batch.jobs if job.id == self.selected), None)

    def mark_selected(self, page_id):
        previous = self.selected
        self.selected = page_id
        job = self.selected_job()
        if job is None:
            return
        self.page_title.setText(job.source.name)
        self.chapter_jump.set_current(self.chapter_for_page.get(page_id))
        if self.preview_jobs:
            for key in {previous, page_id} & self.preview_jobs.keys():
                self.update_windowed_row(key)
            self.left_scroll.scroll_to_row(page_id)
        else:
            self.update_thumbnail_states()
            if page_id in self.thumbnails:
                self.left_scroll.ensureWidgetVisible(self.thumbnails[page_id][0], 0, 0)
        self.schedule_view_save()

    def select_job(self, page_id):
        """Scroll the page strip to this page's top."""
        if page_id not in self.strip_images and page_id not in self.preview_jobs:
            return
        self.mark_selected(page_id)
        self.scrolling_to_page = True
        try:
            if self.preview_jobs:
                self.center_scroll.scroll_to_row(page_id, align_top=True)
            else:
                self.center_content.layout().activate()
                self.center_scroll.verticalScrollBar().setValue(self.strip_images[page_id].y())
        finally:
            self.scrolling_to_page = False

    def follow_scroll(self, value):
        """Highlight the thumbnail of the page at the middle of the view."""
        if getattr(self, "scrolling_to_page", False):
            return
        middle = value + self.center_scroll.viewport().height() // 2
        if self.preview_jobs:
            if self.center_scroll.layout_rows:
                return
            current = self.center_scroll.row_at(middle)
            if current is not None and current != self.selected:
                self.mark_selected(current)
            return
        if not self.strip_images:
            return
        # Pages are stacked top to bottom: halve the range instead of asking every page its position.
        pages = list(self.strip_images.items())
        low, high = 0, len(pages)
        while low < high:
            half = (low + high) // 2
            if pages[half][1].y() > middle:
                high = half
            else:
                low = half + 1
        current = pages[max(0, low - 1)][0]
        if current != self.selected:
            self.mark_selected(current)

    def open_settings(self):
        if self.batch.running or self.exporting:
            return
        dialog = SettingsDialog(self.preferences, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.preferences = dialog.values()
            self.show_model_choice()
            self.notice.clear()

    def show_model_choice(self):
        fill_model_box(self.model_choice, self.preferences)

    def choose_model(self):
        choice = selected_model(self.model_choice)
        current = {key: self.preferences.get(key) for key in choice}
        if not choice["model"] or choice == current or self.batch.running:
            self.show_model_choice()
            return
        self.preferences.update(choice)
        try:
            save_preferences(self.preferences)
        except OSError as exc:
            self.preferences.update(current)
            self.show_model_choice()
            self.notice.setText("Could not save the model: " + redact(exc, credential_values(self.preferences)))

    def show_panel_mode(self):
        for enlarge, action in self.mode_actions.items():
            action.setIcon(check_icon(enlarge == self.enlarge_mode))
        self.model_row.setVisible(not self.enlarge_mode)
        self.size_row.setVisible(self.enlarge_mode)
        self.toned_choice.setVisible(self.enlarge_mode)
        self.outside_choice.setVisible(self.enlarge_mode)

    def set_enlarge_mode(self, enlarge):
        if self.batch.running or enlarge == self.enlarge_mode:
            return
        self.enlarge_mode = enlarge
        self.show_panel_mode()
        self.notice.clear()
        self.remember_panel_choice()
        self.refresh()

    def remember_panel_choice(self):
        choice = dict(panel_mode="enlarge" if self.enlarge_mode else "translate",
                      enlarge_scale=self.size_choice.currentData(), enlarge_toned=self.toned_choice.isChecked(),
                      enlarge_outside=self.outside_choice.isChecked())
        previous = {key: self.preferences.get(key) for key in choice}
        if choice == previous:
            return
        self.preferences.update(choice)
        try:
            save_preferences(self.preferences)
        except OSError as exc:
            self.notice.setText("Could not remember this choice: " + redact(exc, credential_values(self.preferences)))

    def enlarge_size_changed(self):
        self.remember_panel_choice()
        self.refresh_batch_action()

    def enlargement_needs_restart(self):
        return (self.enlarge_mode and self.batch.enlarge_scale is not None
                and self.size_choice.currentData() != self.batch.enlarge_scale)

    def toggle_translation(self):
        if self.batch.running:
            self.abort_batch()
        else:
            self.start_batch()

    def abort_batch(self):
        if not self.batch.running or self.aborting or self.worker is None:
            return
        self.aborting = True
        self.worker.cancel()
        self.notice.setText("Aborting translation…")
        for card, image, _ in self.thumbnails.values():
            image.set_active(False)
        for image in self.strip_images.values():
            image.set_active(False)
        if self.preview_jobs:
            for page_id in self.left_scroll.rows.keys() | self.center_scroll.rows.keys():
                self.update_windowed_row(page_id)
        self.refresh()

    def start_batch(self):
        if not self.batch.jobs or self.batch.running or self.exporting:
            return
        restart = self.enlargement_needs_restart()
        pending = self.batch.jobs if restart else self.batch.pending_jobs
        if not pending:
            return
        enlarge = self.enlarge_mode
        if not enlarge and (not self.preferences.get("api_key") or not self.preferences.get("model")):
            self.open_settings()
            if not self.preferences.get("api_key") or not self.preferences.get("model"):
                return
        if self.worker is not None and self.worker.isRunning():
            return
        if self.background_running():
            self.notice.setText(BACKGROUND_BUSY)
            return
        if self.worker is not None and hasattr(self.worker, "stop_billing"):
            self.worker.stop_billing()
        resume = not restart and (any(job.status != "queued" for job in self.batch.jobs)
                                  or self.batch.elapsed > 0 or self.batch.elapsed_incomplete)
        self.batch.start(resume=resume)
        if restart:
            self.batch.restarted_at = time.time()
        if enlarge:
            self.batch.enlarge_scale = self.size_choice.currentData()
        jobs = pending if resume else self.batch.jobs
        # Rebuilding thousands of page widgets as the worker starts kept the window busy for
        # seconds; the pages already have theirs.
        if (self.preview_jobs or self.thumbnails).keys() == {job.id for job in self.batch.jobs}:
            self.update_thumbnail_states()
        else:
            self.rebuild_left()
        selected = self.selected
        self.selected = None
        self.select_job(selected or self.batch.jobs[0].id)
        if enlarge:
            self.worker = self.enlarge_worker_factory(jobs, self.size_choice.currentData(), self,
                                                      toned=self.toned_choice.isChecked(),
                                                      outside=self.outside_choice.isChecked())
        else:
            self.worker = self.worker_factory(jobs, self.preferences, self)
        if getattr(self, "demo_mode", None) is not None and self.demo_mode.active and hasattr(self.worker, "directory"):
            self.worker.directory = self.session_store.runs / Path(self.worker.directory).name
        self.billing_context = self.worker
        self.worker.workspace_jobs = self.batch.jobs
        self.worker.batch_id = self.batch.batch_id
        self.worker.manga = copy.deepcopy(self.batch.manga)
        try:
            self.worker.glossary_path = str(self.library_store.glossary_path((self.batch.manga or {}).get("id")))
        except ValueError:
            # Only catalog (AniList) IDs have a glossary; development fixtures do not.
            self.worker.glossary_path = None
        self.worker.requested_at = self.batch.started
        self.worker.elapsed_base = self.batch.elapsed_base
        self.worker.elapsed_incomplete = self.batch.elapsed_incomplete
        self.worker.event.connect(self.on_event)
        self.worker.completed.connect(self.on_completed)
        self.worker.finished.connect(self.worker_stopped)
        self.notice.setText("Enlarging bubble text…" if enlarge else "Starting translation…")
        self.refresh()
        self.save_session()
        self.worker.start()

    def background_sender(self):
        run = self.background
        sender = self.sender()
        return run if run is not None and sender is not None and sender is run["worker"] else None

    @staticmethod
    def apply_job_event(batch, event, stopping):
        """Applies a worker's page event to batch; returns the job, or None if it names none."""
        job = next((job for job in batch.jobs if job.id == event.get("page_id")), None)
        if job is None:
            return None
        kind = event["kind"]
        if kind == "started":
            job.status, job.started = "translating", event["started"]
        elif kind == "staged":
            job.source_backup = event["source_backup"]
        elif kind == "finished":
            job.status, job.seconds, job.output, job.error = event["status"], event["seconds"], event["output"], event["error"]
            job.enlarged = event.get("enlarged") is True
        elif kind == "batch_error":
            if job.status != "complete":
                job.status, job.error = "cancelled" if stopping else "failed", event["error"]
        elif kind == "usage":
            job.apply_usage(event["payload"])
        elif kind == "warning":
            job.add_warning(event.get("message"))
        elif kind == "stage":
            entry = preview_entry(event["key"], event["entry"])
            if entry is None:
                return None
            job.stages[event["key"]] = entry
        return job

    @staticmethod
    def finish_run(batch, result):
        """Ends batch with the worker's result; returns the summary notice."""
        stopped = result.get("stopped", time.perf_counter())
        for job in batch.jobs:
            if job.status in {"queued", "translating"}:
                if result.get("cancelled"):
                    job.interrupt(stopped, result.get("error"))
                else:
                    job.status = "failed"
                    job.error = result.get("error") or "Processing stopped before this page finished."
        batch.finish(result.get("cancelled", False), stopped=stopped)
        if result.get("error"):
            return result["error"]
        stats = batch.stats()
        warnings = sum(bool(job.warnings) for job in batch.jobs)
        done = result.get("done_label", "translated")
        return (f"{'Aborted' if result.get('cancelled') else 'Batch finished'} · {stats['finished']} {done} · {stats['failed']} failed"
                + (f" · {warnings} with warnings" if warnings else ""))

    def background_event(self, run, event):
        kind = event["kind"]
        if kind == "billing":
            if not self.closing:
                run["batch"].apply_billing(event)
                self.save_background()
            return
        if kind == "notice" or (run["aborting"] and kind == "stage"):
            return
        job = self.apply_job_event(run["batch"], event, self.closing or run["aborting"])
        if job is not None and kind in {"started", "finished", "usage", "warning", "staged", "batch_error"}:
            self.save_background()
        if getattr(self, "demo_mode", None) is not None:
            self.demo_mode.sync()

    def on_event(self, event):
        run = self.background_sender()
        if run is not None:
            self.background_event(run, event)
            return
        if event["kind"] == "billing":
            if self.closing or (self.sender() is not None and self.sender() is not self.billing_context):
                return
            self.batch.apply_billing(event)
            self.refresh()
            self.save_session()
            return
        if self.aborting and event["kind"] in {"notice", "stage"}:
            return
        if event["kind"] == "notice":
            self.notice.setText(event["message"])
            return
        kind = event["kind"]
        if self.apply_job_event(self.batch, event, self.closing or self.aborting) is None:
            return
        if getattr(self.sender(), "coalesce_events", False):
            if not self.burst_timer.isActive():
                self.burst_timer.start()
            self.schedule_save()
            return
        self.update_thumbnail_states()
        self.refresh()
        if kind in {"finished", "usage", "warning", "staged", "batch_error"}:
            self.save_session()
        else:
            self.schedule_save()

    def refresh_after_burst(self):
        self.update_thumbnail_states()
        self.refresh()

    def on_completed(self, result):
        run = self.background_sender()
        if run is not None:
            run["aborting"] = False
            run["notice"] = self.finish_run(run["batch"], result)
            self.save_background()
            return
        self.aborting = False
        self.burst_timer.stop()
        self.notice.setText(self.finish_run(self.batch, result))
        self.update_thumbnail_states()
        self.refresh()
        self.save_session()

    def worker_stopped(self):
        self.refresh()
        self.demo_mode.sync()   # a background translation may have ended
        if self.closing and not self.exporting:
            self.close()

    def refresh_batch_action(self, pending_count=None):
        running = self.batch.running
        enlarge = self.enlarge_mode
        restart = self.enlargement_needs_restart()
        if pending_count is None:
            pending_count = 0 if running or restart else len(self.batch.pending_jobs)
        worker_active = self.worker is not None and self.worker.isRunning()
        background_active = self.background_running()
        self.translate.setEnabled(bool(pending_count or running or (restart and self.batch.jobs))
                                  and not self.exporting and not self.closing and not self.aborting
                                  and (running or not (worker_active or background_active)))
        complete = bool(self.batch.jobs) and not pending_count and not restart
        if self.aborting:
            text = "Aborting…"
        elif running:
            text = "Abort" if enlarge else "Abort translation"
        elif restart:
            text = "Restart enlargement"
        elif complete:
            text = "All pages finished" if enlarge else "Translation finished"
        else:
            remaining = (any(job.status != "queued" for job in self.batch.jobs)
                         or self.batch.elapsed > 0 or self.batch.elapsed_incomplete)
            if enlarge:
                text = "Enlarge remaining" if remaining else "Enlarge text"
            else:
                text = "Translate remaining" if remaining else "Translate"
        self.translate.setText(text)
        if running:
            tooltip = ("Stop now. Finished images are kept." if enlarge else
                       "Stop active translation without finishing the current images.")
        elif complete:
            tooltip = ("All pages are finished. Change Text size to restart enlargement." if enlarge else
                       "All images already have translated outputs.")
        elif background_active:
            tooltip = BACKGROUND_BUSY
        elif restart:
            tooltip = "Enlarge every page again from its original image using the selected text size."
        elif enlarge:
            tooltip = f"Enlarge the bubble text of {pending_count} unfinished image(s) on this PC."
        else:
            tooltip = f"Translate {pending_count} unfinished image(s). Finished images are kept."
        self.translate.setToolTip(tooltip)

    def refresh(self):
        stats = self.batch.stats()
        image_count_text = f"{len(self.batch.jobs)} {'image' if len(self.batch.jobs) == 1 else 'images'}"
        self.batch_label.setText("Batch · " + image_count_text)
        busy = self.batch.running or self.exporting or self.closing
        # Without a manga (after Clear batch) the button asks for the title first.
        self.upload.setText("Add images to this manga…" if self.batch.manga else "＋ Upload images")
        self.upload.setEnabled(not busy)
        self.clear_button.setEnabled(not busy)
        self.recommendation_page.upload.setEnabled(self.can_change_batch())
        self.details_page.upload.setEnabled(self.can_change_batch())
        self.refresh_workspace_header()
        self.settings_button.setEnabled(not busy)
        self.details_page.header.settings.setEnabled(not busy)
        # Checks every page's output file; a run shows Abort and its progress instead, and while
        # enlarge threads run, each of a large batch's file checks waits for the interpreter lock.
        pending = [] if self.batch.running else self.batch.pending_jobs
        count = len(self.batch.jobs)
        enlarge = self.enlarge_mode
        done_word = "enlarged" if enlarge else "translated"
        self.panel_mode.setText("Enlarge bubble text" if enlarge else "Translate batch")
        self.panel_mode.setEnabled(not self.batch.running and not self.exporting and not self.closing)
        if not count:
            summary = "No images in this batch"
        elif self.exporting:
            summary = image_count_text + " · Saving ZIP"
        elif self.aborting:
            summary = f"{stats['finished']}/{count} {done_word} · Stopping"
        elif self.batch.running:
            summary = f"{stats['finished']}/{count} {done_word} · In progress"
        elif stats["failed"]:
            summary = f"{stats['finished']}/{count} {done_word} · {stats['failed']} failed"
        elif not pending:
            summary = image_count_text + (" · All pages finished" if enlarge else " · Translation complete")
        elif any(job.status != "queued" for job in self.batch.jobs):
            summary = f"{stats['finished']}/{count} {done_word} · Ready to continue"
        else:
            summary = image_count_text + (" · Ready to enlarge" if enlarge else " · Ready to translate")
        self.batch_summary.setText(summary)
        self.model_choice.setEnabled(not self.batch.running and not self.exporting)
        self.size_choice.setEnabled(not self.batch.running and not self.exporting)
        self.toned_choice.setEnabled(not self.batch.running and not self.exporting)
        self.outside_choice.setEnabled(not self.batch.running and not self.exporting)
        self.refresh_batch_action(len(pending))
        self.download.setEnabled(self.batch.export_ready and not self.exporting)
        done = sum(job.status in {"complete", "failed", "cancelled"} for job in self.batch.jobs)
        self.progress.setMaximum(max(1, len(self.batch.jobs)))
        self.progress.setValue(done)
        self.progress.setVisible(bool(count))
        self.metric_values["median_seconds"].setText(seconds_text(stats["median_seconds"]))
        self.metric_values["total_seconds"].setText(whole_seconds_text(stats["total_seconds"]) +
            ("+ (incomplete)" if stats["elapsed_incomplete"] and stats["total_seconds"] is not None else ""))
        self.metric_values["median_tokens"].setText(f"{stats['median_tokens']:,.0f}" if stats["median_tokens"] is not None else "—")
        self.metric_values["total_tokens"].setText(f"{stats['total_tokens']:,}" + ("+ (incomplete)" if stats["usage_incomplete"] else ""))
        self.metric_values["median_cost"].setText(dollars(stats["median_cost"]))
        self.metric_values["total_cost"].setText(dollars(stats["total_cost"]) + ("+ (incomplete)" if stats["cost_incomplete"] else ""))
        self.metric_labels["total_cost"].setText("Total cost (USD)" if stats["has_allocations"] else "Total estimated cost (USD)")
        self.billing_status.setText(self.batch.billing_note or
            ("Per-image estimates · billing checks every 5 translations." if self.preferences.get("admin_api_key") else ""))
        self.billing_status.setVisible(bool(self.billing_status.text()))
        for key in ("median_cost", "total_cost"):
            self.metric_values[key].setToolTip(self.billing_status.toolTip() if stats["has_allocations"] else
                f"Estimated from reported input, cached input and output usage. Includes failed requests. Standard rates verified {PRICING_DATE}: {PRICING_URL}")
        if self.table.rowCount() != count:
            self.table.setRowCount(count)
        del self.table_rows[count:]
        billing_tip = self.billing_status.toolTip()
        for row, job in enumerate(self.batch.jobs):
            elapsed = time.perf_counter() - job.started if job.status == "translating" and job.started else job.seconds
            cost_text = job.displayed_cost_text if job.status != "queued" or job.tokens or job.cost_missing else "—"
            if cost_text not in {"—", "N/A"} and job.cost_source in {"estimated", "mixed"}:
                cost_text += " (est)"
            values = (f"{job.source.name}\n{job.status_text}",
                      seconds_text(elapsed), job.token_text if job.status != "queued" or job.tokens or job.usage_missing else "—",
                      cost_text)
            detail = (f"Estimated USD: {job.cost_text}\nReported input: {job.input_tokens:,} (cached: {job.cached_tokens:,})\n"
                      f"Reported output: {job.output_tokens:,} (includes reasoning)\n"
                      "Missing usage or unlisted pricing is marked incomplete."
                      if job.tokens or job.cost_missing else "No reported API usage yet.")
            if job.billing_updated_at is not None:
                detail += (f"\nAllocated billed USD: {dollars(job.allocated_cost_usd)}\n"
                           f"Allocation covers {dollars(job.allocated_estimate_usd)} of the original estimate.\n"
                           "Any remaining usage is estimated. " + billing_tip)
            tips = tuple(job.notice_text or value for value in values[:3]) + (detail,)
            shown = (values, tips, bool(job.warnings))
            if row < len(self.table_rows) and self.table_rows[row] == shown:
                continue
            for column, (value, tip) in enumerate(zip(values, tips)):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, column, item)
                if item.text() != value:
                    item.setText(value)
                if column == 0:
                    item.setForeground(QColor("#f0bd64" if job.warnings else "#ecf1fa"))
                item.setToolTip(tip)
            if row < len(self.table_rows):
                self.table_rows[row] = shown
            else:
                self.table_rows.append(shown)
        if self.batch.running and not self.closing and not self.aborting:
            active = [job.source.name for job in self.batch.jobs if job.status == "translating"]
            if active:
                self.notice.setText(("Enlarging: " if enlarge else "Translating: ") + ", ".join(active))

    def tick(self):
        if getattr(self, "demo_mode", None) is not None:
            self.demo_mode.sync()
        if self.batch.running:
            self.refresh()
            if not self.save_timer.isActive():
                self.schedule_save()
        for _, image, _ in list(self.thumbnails.values()) + [(None, page, None) for page in self.strip_images.values()]:
            if image.pixmap is not None and image.visibleRegion().isEmpty():
                image.release()

    def export_finished(self):
        if not self.batch.export_ready or self.exporting:
            return
        destination, _ = QFileDialog.getSaveFileName(self, "Download translated images", "translated-images.zip", "ZIP archive (*.zip)")
        if not destination:
            return
        if not destination.lower().endswith(".zip"):
            destination += ".zip"
        self.exporting = True
        self.zip_worker = ZipWorker(self.batch, destination, self)
        self.zip_worker.exported.connect(self.export_done)
        self.zip_worker.finished.connect(self.worker_stopped)
        self.notice.setText("Saving translated images…")
        self.refresh()
        self.zip_worker.start()

    def export_done(self, path, error):
        self.exporting = False
        self.notice.setText(f"ZIP saved: {path}" if not error else f"Could not save ZIP: {error}")
        self.refresh()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.batch.running and not self.exporting:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()

    def closeEvent(self, event):
        if self.recycling_workspace or self.loading_workspace:
            event.ignore()
            return
        self.restoring_session = False
        if self.worker is not None and hasattr(self.worker, "stop_billing"):
            self.worker.stop_billing()
        self.save_session()
        active_worker = self.worker is not None and self.worker.isRunning()
        active_export = self.zip_worker is not None and self.zip_worker.isRunning()
        background = self.background_running()
        if active_worker or active_export or background:
            self.closing = True
            if active_worker:
                self.aborting = True
                self.worker.cancel()
            if background:
                self.background["aborting"] = True
                self.background["worker"].cancel()
            self.notice.setText("Stopping translation and closing; completed images are saved.")
            self.refresh()
            event.ignore()
        else:
            event.accept()
