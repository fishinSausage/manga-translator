"""Correct which page starts each chapter in one batch."""
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                             QTableWidget, QVBoxLayout)

from .chapters import chapter_starts


class ChapterDialog(QDialog):
    RESET = 2  # Result code for "Use detected chapters".

    def __init__(self, chapters, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit chapters")
        self.pages = max(1, len(chapters))
        layout = QVBoxLayout(self)
        hint = QLabel("Each row marks the first page of a chapter. Pages before the first row have no chapter.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["First page", "Chapter"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table)
        for index, chapter in chapter_starts(chapters).items():
            self.add_row(index + 1, chapter)
        if not self.table.rowCount():
            self.add_row(1, 1)
        row_buttons = QHBoxLayout()
        add = QPushButton("Add chapter")
        add.clicked.connect(lambda: self.add_row(self.pages, self.last_chapter() + 1))
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_row)
        row_buttons.addWidget(add)
        row_buttons.addWidget(remove)
        row_buttons.addStretch()
        layout.addLayout(row_buttons)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        reset = buttons.addButton("Use detected chapters", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(lambda: self.done(self.RESET))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(380, 360)

    def spin(self, minimum, maximum, value):
        box = QSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        return box

    def add_row(self, page, chapter):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setCellWidget(row, 0, self.spin(1, self.pages, page))
        self.table.setCellWidget(row, 1, self.spin(1, 99999, chapter))

    def remove_row(self):
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)

    def last_chapter(self):
        return max((self.table.cellWidget(row, 1).value() for row in range(self.table.rowCount())), default=0)

    def starts(self):
        """{zero-based page index: chapter}; a later row for the same page wins."""
        return {self.table.cellWidget(row, 0).value() - 1: self.table.cellWidget(row, 1).value()
                for row in range(self.table.rowCount())}
