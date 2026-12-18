"""A narrow hover target opens chapter buttons over the thumbnail pane."""
from PyQt6.QtCore import QEvent, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QLabel, QScrollArea, QPushButton, QVBoxLayout, QWidget


class ChapterJump(QWidget):
    jumpRequested = pyqtSignal(str)
    RAIL = 14

    def __init__(self, parent, anchor):
        super().__init__(parent)
        self.anchor = anchor
        self.buttons = {}
        self.current = None
        self.expanded = False
        self.setObjectName('chapterJump')
        self.setStyleSheet('''
            QWidget#chapterJump { background: #20293a; border: 1px solid #45516b; border-radius: 5px; }
            QPushButton { padding: 7px 10px; text-align: left; }
            QPushButton:checked { background: #5267cc; border-color: #8b9dff; }
        ''')
        self.rail = QLabel('›', self)
        self.rail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rail.setToolTip('Hover here to jump to a chapter')
        self.panel = QWidget(self)
        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(QLabel('Chapters'))
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.items = QVBoxLayout(self.content)
        self.items.setContentsMargins(0, 0, 0, 0)
        self.items.setSpacing(4)
        self.scroll.setWidget(self.content)
        layout.addWidget(self.scroll)
        self.panel.hide()
        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.setInterval(120)
        self.hide_timer.timeout.connect(self.hide_if_outside)
        parent.installEventFilter(self)
        anchor.installEventFilter(self)
        self.hide()

    def set_chapters(self, entries):
        self.collapse()
        while self.items.count():
            item = self.items.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.buttons.clear()
        self.current = None
        for chapter, page_id in entries:
            button = QPushButton(f'Chapter {chapter}')
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, target=page_id: self.jumpRequested.emit(target))
            self.items.addWidget(button)
            self.buttons[page_id] = button
        self.items.addStretch()
        self.setVisible(bool(self.buttons))
        self.place()

    def set_current(self, page_id):
        if self.current in self.buttons:
            self.buttons[self.current].setChecked(False)
        self.current = page_id
        if page_id in self.buttons:
            self.buttons[page_id].setChecked(True)

    def place(self):
        width = min(185, self.parentWidget().width()) if self.expanded else self.RAIL
        self.setGeometry(0, self.anchor.y(), width, self.anchor.height())
        self.rail.setGeometry(0, 0, self.RAIL, self.height())
        self.panel.setGeometry(self.rect())
        self.raise_()

    def enterEvent(self, event):
        self.hide_timer.stop()
        if self.buttons:
            self.expanded = True
            self.rail.hide()
            self.panel.show()
            self.place()
            if self.current in self.buttons:
                self.scroll.ensureWidgetVisible(self.buttons[self.current])
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hide_timer.start()
        super().leaveEvent(event)

    def hide_if_outside(self):
        if not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
            self.collapse()

    def collapse(self):
        self.hide_timer.stop()
        self.expanded = False
        self.panel.hide()
        self.rail.show()
        self.place()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
            self.place()
        elif event.type() == QEvent.Type.Hide:
            self.collapse()
        return super().eventFilter(watched, event)
