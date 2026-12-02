# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Base delle schede di proposte sui tag (tag incerti, caption ↔ tag): una riga per proposta con spunta e
miniatura, filtro per tag, anteprima grande della riga scelta e pulsante Applica. Le sottoclassi dicono cosa
mostrare di ogni riga; la riga i della tabella è sempre self.rows[i] (la tabella non si ordina)."""
import html
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget
)

from ..i18n import tr
from ..project.omit_filter import normalize_tag
from .analysis_view import make_table
from .image_preview import ImagePreviewPane
from .review_view import THUMB_SIZE
from .widgets import ThumbnailLoader

FILE_COLUMN_EXTRA = 110   # spunta + nome del file (es. "0123.jpeg") accanto alla miniatura


def tags_html(text: str, highlight: Sequence[str]) -> str:
    """I tag di un .txt con quelli in `highlight` in grassetto (in qualunque grafia)."""
    keys = {normalize_tag(t) for t in highlight}
    lines = []
    for line in text.replace("﻿", "").split("\n"):
        tags = [t.strip() for t in line.split(",") if t.strip()]
        lines.append(", ".join(f"<b>{html.escape(t)}</b>" if normalize_tag(t) in keys else html.escape(t)
                               for t in tags))
    return "<br>".join(line for line in lines if line)


def read_text(path: str) -> str:
    """Il .txt per l'anteprima: un file mancante o illeggibile dà un testo vuoto (è solo da mostrare)."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


class ProposalPage(QWidget):
    """La pagina; `install` la aggiunge a un QTabWidget esistente."""
    edits_accepted = Signal(object)   # tuple delle righe spuntate

    def __init__(self, headers: List[str], tab_title: str, parent=None):
        super().__init__(parent)
        self.tab_title = tab_title
        self.page = QWidget()
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(0, 4, 0, 0)
        self.lbl = QLabel(self.empty_text())
        self.lbl.setWordWrap(True)
        layout.addWidget(self.lbl)
        bar = QHBoxLayout()
        self.lbl_filter = QLabel(tr("proposals.filter"))
        bar.addWidget(self.lbl_filter)
        self.combo_filter = QComboBox()
        self.combo_filter.setToolTip(tr("proposals.filter_tip"))
        self.combo_filter.currentIndexChanged.connect(lambda _i: self._apply_filter())
        bar.addWidget(self.combo_filter, 1)
        self.btn_check = QPushButton(tr("proposals.check_visible"))
        self.btn_check.clicked.connect(lambda: self._set_visible_checks(Qt.CheckState.Checked))
        bar.addWidget(self.btn_check)
        self.btn_uncheck = QPushButton(tr("proposals.uncheck_visible"))
        self.btn_uncheck.clicked.connect(lambda: self._set_visible_checks(Qt.CheckState.Unchecked))
        bar.addWidget(self.btn_uncheck)
        layout.addLayout(bar)
        self.table = make_table([tr("project.col_file"), *headers], len(headers))
        self.table.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.table.verticalHeader().setDefaultSectionSize(THUMB_SIZE + 4)
        self.table.currentCellChanged.connect(lambda row, _c, _pr, _pc: self._show_preview(row))
        self.preview = ImagePreviewPane()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.table)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)
        self.btn_apply = QPushButton(tr("proposals.apply"))
        self.btn_apply.setToolTip(tr("proposals.apply_tip"))
        self.btn_apply.clicked.connect(self._accept)
        layout.addWidget(self.btn_apply)
        self.rows: List[Any] = []
        self.rows_by_image: Dict[str, List[int]] = {}
        self._apply_allowed = True
        self.thumbs = ThumbnailLoader(THUMB_SIZE, self)
        self.thumbs.loaded.connect(self._on_thumbnail)
        self.table.itemChanged.connect(lambda _item: self._update_button())
        self._update_button()

    def hide_actions(self) -> None:
        """Per le pagine senza modifiche da applicare (ricerca): niente filtro, spunte né Applica."""
        for widget in (self.lbl_filter, self.combo_filter, self.btn_check, self.btn_uncheck, self.btn_apply):
            widget.hide()

    # --- da ridefinire -------------------------------------------------------------------------------------
    def empty_text(self) -> str:
        raise NotImplementedError

    def row_values(self, row: Any) -> Tuple[str, ...]:
        """I testi delle colonne dopo quella del file."""
        raise NotImplementedError

    def row_image(self, row: Any) -> str:
        raise NotImplementedError

    def row_tag(self, row: Any) -> str:
        """Il tag della riga, per il filtro."""
        raise NotImplementedError

    def row_checkable(self, row: Any) -> bool:
        return True

    def row_preselected(self, row: Any) -> bool:
        return False

    def preview_html(self, row: Any) -> str:
        return ""

    # --- tabella -------------------------------------------------------------------------------------------
    def install(self, tabs: QTabWidget) -> None:
        tabs.addTab(self.page, self.tab_title)

    def set_rows(self, rows: Sequence[Any], summary: Optional[str],
                 states: Optional[Dict[Any, Qt.CheckState]] = None) -> None:
        """Mostra le righe; `states` rimette le spunte scelte prima (righe uguali)."""
        self.rows = list(rows)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        self.rows_by_image = {}
        for index, row in enumerate(self.rows):
            self._fill_row(index, row, (states or {}).get(row))
            self.rows_by_image.setdefault(self.row_image(row), []).append(index)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        # Le miniature arrivano dopo: senza spazio per loro e per la spunta il nome del file diventava "…"
        self.table.setColumnWidth(0, max(self.table.columnWidth(0), THUMB_SIZE + FILE_COLUMN_EXTRA))
        self.thumbs.load((path, path) for path in self.rows_by_image)
        self.lbl.setText(summary if summary is not None else self.empty_text())
        self.preview.clear()
        self._rebuild_filter()
        self._update_button()

    def _fill_row(self, index: int, row: Any, state: Optional[Qt.CheckState]) -> None:
        name = QTableWidgetItem(os.path.basename(self.row_image(row)))
        flags = name.flags() & ~Qt.ItemFlag.ItemIsEditable
        if self.row_checkable(row):
            name.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable)
            default = Qt.CheckState.Checked if self.row_preselected(row) else Qt.CheckState.Unchecked
            name.setCheckState(state if state is not None else default)
        else:
            name.setFlags(flags & ~Qt.ItemFlag.ItemIsUserCheckable)
        name.setToolTip(self.row_image(row))
        self.table.setItem(index, 0, name)
        for col, text in enumerate(self.row_values(row), start=1):
            cell = QTableWidgetItem(text)
            cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(index, col, cell)

    def states(self) -> Dict[Any, Qt.CheckState]:
        result = {}
        for index, row in enumerate(self.rows):
            cell = self.table.item(index, 0)
            if cell is not None and self.row_checkable(row):
                result[row] = cell.checkState()
        return result

    def checked(self) -> Tuple[Any, ...]:
        # Anche le righe nascoste dal filtro: si decide un tag alla volta e si applica tutto insieme
        # (la conferma dice quante modifiche sono)
        return tuple(row for row, state in self.states().items() if state == Qt.CheckState.Checked)

    # --- filtro per tag ------------------------------------------------------------------------------------
    def _rebuild_filter(self) -> None:
        previous = self.combo_filter.currentData()
        counts = Counter(self.row_tag(row) for row in self.rows)
        self.combo_filter.blockSignals(True)
        self.combo_filter.clear()
        self.combo_filter.addItem(tr("proposals.filter_all", count=len(self.rows)), "")
        for tag, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            self.combo_filter.addItem(tr("proposals.filter_tag", tag=tag.replace("_", " "), count=count), tag)
        index = self.combo_filter.findData(previous) if previous else 0
        self.combo_filter.setCurrentIndex(max(index, 0))
        self.combo_filter.blockSignals(False)
        self._apply_filter()

    def _apply_filter(self) -> None:
        tag = self.combo_filter.currentData() or ""
        for index, row in enumerate(self.rows):
            self.table.setRowHidden(index, bool(tag) and self.row_tag(row) != tag)

    def _set_visible_checks(self, state: Qt.CheckState) -> None:
        self.table.blockSignals(True)
        for index, row in enumerate(self.rows):
            cell = self.table.item(index, 0)
            if cell is not None and self.row_checkable(row) and not self.table.isRowHidden(index):
                cell.setCheckState(state)
        self.table.blockSignals(False)
        self._update_button()

    # --- anteprima, pulsanti, miniature --------------------------------------------------------------------
    def _show_preview(self, index: int) -> None:
        if 0 <= index < len(self.rows):
            row = self.rows[index]
            self.preview.show_image(self.row_image(row), self.preview_html(row))

    def set_apply_allowed(self, allowed: bool) -> None:
        self._apply_allowed = allowed
        self._update_button()

    def _update_button(self) -> None:
        has_rows = bool(self.rows)
        for button in (self.btn_check, self.btn_uncheck):
            button.setEnabled(has_rows)
        self.btn_apply.setEnabled(self._apply_allowed and bool(self.checked()))

    def _accept(self) -> None:
        chosen = self.checked()
        if chosen:
            self.edits_accepted.emit(chosen)

    def _on_thumbnail(self, key: str, image: QImage) -> None:
        icon = QIcon(QPixmap.fromImage(image))
        # setIcon emette itemChanged: senza blocco ogni miniatura ricontrollerebbe tutte le spunte
        self.table.blockSignals(True)
        for index in self.rows_by_image.get(key, []):
            cell = self.table.item(index, 0)
            if cell is not None:
                cell.setIcon(icon)
        self.table.blockSignals(False)
