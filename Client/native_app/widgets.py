"""Native image widgets that decode only near the viewport."""
import weakref
import threading
from bisect import bisect_right
from PyQt6 import sip
from PyQt6.QtCore import Qt, QSize, QRectF, QEvent, QTimer, QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QImage, QImageReader, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QScrollArea, QWidget

from .settings import APP


def configure_ui_fonts():
    """Use portable fonts even when Qt cannot discover system fonts."""
    if "Roboto" not in QFontDatabase.families():
        for relative in ("Roboto/Roboto-Regular.ttf", "Roboto/Roboto-Bold.ttf",
                         "Noto Sans KR/NotoSansKR-Regular.ttf", "Noto Sans JP/NotoSansJP-Regular.ttf"):
            QFontDatabase.addApplicationFont(str(APP / "fonts" / relative))
    application = QApplication.instance()
    if application is not None:
        application.setFont(QFont("Roboto", 10))


_image_pool = None


def fitted_size(source, zoom, fit_width):
    if not source.isValid():
        return QSize(400, 120)
    scale = zoom
    if fit_width and source.width() > fit_width:
        scale *= fit_width / source.width()
    return QSize(max(1, round(source.width() * scale)), max(1, round(source.height() * scale)))


class ImageDecodeSignals(QObject):
    ready = pyqtSignal(object, QImage)


class ImageDecode(QRunnable):
    """Decode QImages off the UI thread; QPixmaps are created by the receiver."""
    def __init__(self, path, bounds):
        super().__init__()
        self.path, self.bounds = path, bounds
        self.cancelled = threading.Event()
        self.signals = ImageDecodeSignals()

    def run(self):
        if self.cancelled.is_set():
            return
        reader = QImageReader(self.path)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            target = size.scaled(self.bounds, Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(size if target.width() > size.width() else target)
        image = reader.read().copy()  # Own the pixels independently of the worker's reader.
        if not self.cancelled.is_set():
            self.signals.ready.emit(self, image)


class ImageView(QWidget):
    """Thumbnail scaled to its card, or a page drawn at its fitted size times zoom.

    A page wider than fit_width is first scaled down to that width; narrower pages
    keep their source pixels."""

    def __init__(self, path, *, thumbnail=False, parent=None, source_size=None):
        super().__init__(parent)
        self.thumbnail = thumbnail
        self.zoom = 1.
        self.fit_width = None
        self.active = False
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.path = ""
        self.pixmap = None
        self.decode = None
        self.load_timer = QTimer(self)
        self.load_timer.setSingleShot(True)
        self.load_timer.setInterval(40)
        self.load_timer.timeout.connect(self.load_visible_image)
        self.set_path(path, source_size)

    def set_path(self, path, source_size=None):
        self.path = str(path or "")
        self.release()
        if source_size is None:
            reader = QImageReader(self.path)
            reader.setAutoTransform(True)
            source_size = reader.size()
        self.source_size = QSize(source_size)
        self.update_size()
        self.update()

    def set_active(self, active):
        if active != self.active:
            self.active = active
            self.update()

    def set_zoom(self, zoom, fit_width=None):
        self.zoom = zoom
        self.fit_width = fit_width
        self.release()
        self.update_size()
        self.update()

    def update_size(self):
        if self.thumbnail:
            self.setFixedHeight(180)
        else:
            self.setFixedSize(fitted_size(self.source_size, self.zoom, self.fit_width))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11151e"))
        if self.pixmap is None and self.decode is None and not self.load_timer.isActive():
            # Do not decode pages merely passed over during a fast scrollbar drag.
            self.load_timer.start()
        if self.pixmap and not self.pixmap.isNull():
            size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            if self.thumbnail:
                size = self.pixmap.size().scaled(QSize(self.width(), 180), Qt.AspectRatioMode.KeepAspectRatio)
            rect = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2,
                          size.width(), size.height())
            if size != self.pixmap.size():
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(rect.toRect(), self.pixmap)
        else:
            painter.setPen(QColor("#9ca9bd"))
            painter.drawText(self.visibleRegion().boundingRect(), Qt.AlignmentFlag.AlignCenter,
                             "Loading preview…" if self.pixmap is None else "Preview unavailable")
        if self.active:
            painter.fillRect(self.rect(), QColor(0, 0, 0, 165))
            painter.setPen(QColor("#ffffff"))
            font = painter.font()
            font.setPointSize(12 if self.thumbnail else 20)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(self.visibleRegion().boundingRect(), Qt.AlignmentFlag.AlignCenter, "Translating…")

    def resizeEvent(self, event):
        if self.thumbnail:
            self.release()
        super().resizeEvent(event)

    def load_visible_image(self):
        if self.visibleRegion().isEmpty() or self.pixmap is not None or self.decode is not None:
            return
        global _image_pool
        if _image_pool is None:
            _image_pool = QThreadPool(QApplication.instance())
            _image_pool.setMaxThreadCount(2)
        bounds = QSize(max(1, self.width()), 180) if self.thumbnail else self.size()
        self.decode = ImageDecode(self.path, bounds)
        self.decode.signals.ready.connect(self.image_loaded)
        _image_pool.start(self.decode)

    def image_loaded(self, decode, image):
        if decode is not self.decode:
            return  # A translated output or a zoom superseded this request.
        self.decode = None
        if self.visibleRegion().isEmpty():
            return
        self.pixmap = QPixmap.fromImage(image)
        self.update()

    def release(self):
        self.load_timer.stop()
        if self.decode is not None:
            self.decode.cancelled.set()
            self.decode = None
        self.pixmap = None


class WindowedScrollArea(QScrollArea):
    """Keep large lists in scrollbar coordinates and only mount rows in the viewport."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = {}
        self.row_sizes = []
        self.row_tops = [0]
        self.row_ids = []
        self.row_indices = {}
        self.row_factory = None
        self.original_content = None
        self.layout_rows = False

    def set_rows(self, ids, size_for, create, *, gap=0, horizontal=False):
        self.clear_rows()
        self.original_content = self.takeWidget()
        self.original_content.setParent(self)
        self.original_content.hide()
        self.row_ids = list(ids)
        self.row_indices = {key: index for index, key in enumerate(self.row_ids)}
        self.size_for, self.row_factory = size_for, create
        self.row_gap, self.horizontal_rows = gap, horizontal
        self.update_row_sizes()

    def clear_rows(self):
        if self.row_factory is None:
            return
        self.row_factory = None
        for row in self.rows.values():
            self.discard_row(row)
        self.rows.clear()
        self.row_ids.clear()
        self.row_indices.clear()
        self.row_sizes.clear()
        self.row_tops = [0]
        self.setWidget(self.original_content)
        self.original_content = None

    def update_row_sizes(self, offset=None):
        if self.row_factory is None or self.layout_rows:
            return
        self.layout_rows = True
        try:
            vertical = self.verticalScrollBar()
            if offset is None:
                offset = vertical.value()
            width = max(1, self.width() - 2 * self.frameWidth() - vertical.sizeHint().width())
            height = self.maximumViewportSize().height()
            self.row_sizes = [self.size_for(key, width) for key in self.row_ids]
            self.row_tops = [0]
            for size in self.row_sizes:
                self.row_tops.append(self.row_tops[-1] + size.height() + self.row_gap)
            longest = max((size.width() for size in self.row_sizes), default=0)
            horizontal = self.horizontalScrollBar()
            scroll_width = max(0, longest - width) if self.horizontal_rows else 0
            if scroll_width:
                height -= horizontal.sizeHint().height()
            horizontal.setPageStep(width)
            horizontal.setRange(0, scroll_width)
            vertical.setPageStep(max(1, height))
            vertical.setRange(0, max(0, self.row_tops[-1] - self.row_gap - height))
            vertical.setValue(offset)
        finally:
            self.layout_rows = False
        self.show_rows()

    def row_at(self, offset):
        index = min(len(self.row_ids) - 1, bisect_right(self.row_tops, offset) - 1)
        return self.row_ids[max(0, index)] if self.row_ids else None

    def scroll_to_row(self, key, *, align_top=False):
        index = self.row_indices[key]
        top = self.row_tops[index]
        bar = self.verticalScrollBar()
        if align_top or top < bar.value():
            bar.setValue(top)
        else:
            bottom = top + self.row_sizes[index].height()
            if bottom > bar.value() + bar.pageStep():
                bar.setValue(bottom - bar.pageStep())

    def show_rows(self):
        if self.row_factory is None or self.layout_rows or not self.row_ids:
            return
        top = self.verticalScrollBar().value()
        view = self.viewport()
        first = max(0, bisect_right(self.row_tops, top) - 1)
        end = bisect_right(self.row_tops, top + view.height() - 1)
        horizontal = self.horizontalScrollBar()
        canvas_width = max(horizontal.maximum() + horizontal.pageStep(), view.width())
        for key in tuple(self.rows):
            if not first <= self.row_indices[key] < end:
                self.discard_row(self.rows.pop(key))
        for index in range(first, min(end, len(self.row_ids))):
            key = self.row_ids[index]
            row = self.rows.get(key)
            if row is None:
                row = self.row_factory(key, view)
                self.rows[key] = row
            size = self.row_sizes[index]
            x = (canvas_width - size.width()) // 2 - horizontal.value() if self.horizontal_rows else 0
            row.setGeometry(x, self.row_tops[index] - top, size.width(), size.height())
            row.show()

    @staticmethod
    def discard_row(row):
        row.hide()
        for image in [row] if isinstance(row, ImageView) else row.findChildren(ImageView):
            image.release()
        row.deleteLater()

    def scrollContentsBy(self, dx, dy):
        if self.row_factory is None:
            super().scrollContentsBy(dx, dy)
        else:
            self.show_rows()
            self.viewport().update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_row_sizes()


class ZoomScrollArea(WindowedScrollArea):
    """Shared page zoom with native scrolling. Zoom 1 fits wide pages to the pane
    width and shows narrower pages at source pixels."""
    zoomChanged = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.zoom = 1.
        self.fit_width = None
        self.images = weakref.WeakSet()
        self.drag = None
        self.viewport().installEventFilter(self)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        # A long strip can retain stale backing-store pixels after large jumps
        # or a stalled window. Repaint the visible area instead of trusting a blit.
        if self.row_factory is None:
            self.viewport().update()

    def watch(self, image):
        self.images.add(image)
        image.set_zoom(self.zoom, self.fit_width)
        image.setToolTip("Ctrl + drag up/down to zoom · Ctrl + double-click to fit the pane")
        image.installEventFilter(self)

    def apply_zoom(self):
        for image in tuple(self.images):
            if not sip.isdeleted(image):
                image.set_zoom(self.zoom, self.fit_width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # A mouse-wheel notch (three lines in Windows by default) moves a third of the view.
        self.verticalScrollBar().setSingleStep(max(20, self.viewport().height() // 9))
        # Measured from the whole area minus a vertical scrollbar, so a scrollbar
        # appearing or disappearing never changes the fit and loops.
        width = max(1, self.width() - 2 * self.frameWidth() - self.verticalScrollBar().sizeHint().width())
        if width == self.fit_width:
            return
        bar = self.verticalScrollBar()
        position = bar.value() / bar.maximum() if bar.maximum() else 0.
        self.fit_width = width
        self.apply_zoom()
        if self.row_factory is not None:
            self.update_row_sizes()
            return
        reference = weakref.ref(self)
        def keep_place():
            area = reference()
            if area is not None and not sip.isdeleted(area):
                area.verticalScrollBar().setValue(round(position * area.verticalScrollBar().maximum()))
        QTimer.singleShot(0, keep_place)

    def set_zoom(self, zoom, anchor=None):
        zoom = max(.25, min(4., float(zoom)))
        if abs(zoom - self.zoom) < .001:
            return
        ratio = zoom / self.zoom
        anchor = anchor or self.viewport().rect().center()
        vertical = (self.verticalScrollBar().value() + anchor.y()) * ratio - anchor.y()
        horizontal = (self.horizontalScrollBar().value() + anchor.x()) * ratio - anchor.x()
        self.zoom = zoom
        self.apply_zoom()
        if self.row_factory is not None:
            self.update_row_sizes(round(vertical))
            self.horizontalScrollBar().setValue(round(horizontal))
            self.zoomChanged.emit(zoom)
            return
        reference = weakref.ref(self)
        def position():
            area = reference()
            if area is not None and not sip.isdeleted(area):
                area.verticalScrollBar().setValue(round(vertical))
                area.horizontalScrollBar().setValue(round(horizontal))
        QTimer.singleShot(0, position)
        self.zoomChanged.emit(zoom)

    def eventFilter(self, watched, event):
        kind = event.type()
        ctrl = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)() & Qt.KeyboardModifier.ControlModifier
        if kind == QEvent.Type.MouseButtonDblClick and ctrl and event.button() == Qt.MouseButton.LeftButton:
            self.drag = None
            watched.unsetCursor()
            self.set_zoom(1.)
            return True
        if kind == QEvent.Type.MouseButtonPress and ctrl and event.button() == Qt.MouseButton.LeftButton:
            position = event.globalPosition().toPoint()
            self.drag = (position.y(), self.zoom, self.viewport().mapFromGlobal(position))
            watched.setCursor(Qt.CursorShape.SizeVerCursor)
            return True
        if kind == QEvent.Type.MouseMove and self.drag:
            start_y, start_zoom, anchor = self.drag
            self.set_zoom(start_zoom * 2 ** ((start_y - event.globalPosition().y()) / 160), anchor)
            return True
        if kind == QEvent.Type.MouseButtonRelease and self.drag:
            self.drag = None
            watched.unsetCursor()
            return True
        if kind == QEvent.Type.Wheel and ctrl:
            self.set_zoom(self.zoom * 1.15 ** (event.angleDelta().y() / 120),
                          self.viewport().mapFromGlobal(event.globalPosition().toPoint()))
            return True
        return super().eventFilter(watched, event)


class Thumbnail(ImageView):
    def __init__(self, path, clicked, parent=None, source_size=None):
        super().__init__(path, thumbnail=True, parent=parent, source_size=source_size)
        self.clicked = clicked
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked()
        super().mousePressEvent(event)
