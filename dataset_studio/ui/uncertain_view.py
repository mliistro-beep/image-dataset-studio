# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vista dei tag incerti (scheda Progetto, fase 4c): una riga per ogni modifica proposta, con miniatura e spunta.

Le proposte nette (JoyCaption sicuro) arrivano spuntate, i dubbi no. Le righe senza modifica (tag scritto e
confermato, o non scritto e scartato) non si mostrano: le conta il riepilogo.
"""
import os
from typing import Dict, List, Mapping, Optional, Tuple

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QLabel, QPushButton, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget

from ..i18n import tr
from ..project.uncertain_tags import TagCheck, UncertainResult
from .analysis_view import make_table
from .review_view import THUMB_SIZE
from .widgets import ThumbnailLoader


def proposal_rows(checks: Tuple[TagCheck, ...]) -> List[TagCheck]:
    """Prima le proposte nette, poi i dubbi; dentro ogni gruppo per file."""
    shown = [c for c in checks if c.action is not None]
    return sorted(shown, key=lambda c: (not c.preselected, c.item.txt, c.item.tag))


def summary_text(result: UncertainResult) -> str:
    rows = proposal_rows(result.checks)
    return tr("uncertain.summary", count=len(result.checks), images=result.images,
              add=sum(1 for c in rows if c.action == "add"), remove=sum(1 for c in rows if c.action == "remove"),
              doubt=sum(1 for c in rows if not c.preselected), unchanged=len(result.checks) - len(rows))


class UncertainTabs(QWidget):
    """La pagina «Tag incerti»; `install` la aggiunge a un QTabWidget esistente."""
    edits_accepted = Signal(object)   # tuple di TagCheck spuntate

    def __init__(self, parent=None):
        super().__init__(parent)
        self.page = QWidget()
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(0, 4, 0, 0)
        self.lbl = QLabel(tr("uncertain.none"))
        self.lbl.setWordWrap(True)
        layout.addWidget(self.lbl)
        self.table = make_table([tr("project.col_file"), tr("project.col_tag"), tr("uncertain.col_wd14"),
                                 tr("uncertain.col_verdict"), tr("uncertain.col_action")], 4)
        self.table.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.table.verticalHeader().setDefaultSectionSize(THUMB_SIZE + 4)
        layout.addWidget(self.table)
        self.btn_apply = QPushButton(tr("uncertain.apply"))
        self.btn_apply.setToolTip(tr("uncertain.apply_tip"))
        self.btn_apply.clicked.connect(self._accept)
        layout.addWidget(self.btn_apply)
        self.result: Optional[UncertainResult] = None
        self.rows: List[TagCheck] = []
        self.rows_by_image: Dict[str, List[int]] = {}
        self._apply_allowed = True
        self.thumbs = ThumbnailLoader(THUMB_SIZE, self)
        self.thumbs.loaded.connect(self._on_thumbnail)
        self.table.itemChanged.connect(lambda _item: self._update_button())
        self._update_button()

    def install(self, tabs: QTabWidget) -> None:
        tabs.addTab(self.page, tr("uncertain.tab"))

    def clear(self) -> None:
        self.show_result(None)

    def show_result(self, result: Optional[UncertainResult]) -> None:
        self.result = result
        self.rows = proposal_rows(result.checks) if result else []
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        self.rows_by_image = {}
        for row, check in enumerate(self.rows):
            self._fill_row(row, check)
            self.rows_by_image.setdefault(check.item.image, []).append(row)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.thumbs.load((path, path) for path in self.rows_by_image)
        self.lbl.setText(summary_text(result) if result else tr("uncertain.none"))
        self._update_button()

    def _fill_row(self, row: int, check: TagCheck) -> None:
        item = check.item
        name = QTableWidgetItem(os.path.basename(item.image))
        name.setFlags((name.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable)
        name.setCheckState(Qt.CheckState.Checked if check.preselected else Qt.CheckState.Unchecked)
        name.setToolTip(item.image)
        values = (item.tag, f"{item.prob:.2f}",
                  tr(f"uncertain.verdict_{check.verdict}", margin=f"{check.margin:+.1f}"),
                  tr(f"uncertain.action_{check.action}"))
        self.table.setItem(row, 0, name)
        for col, text in enumerate(values, start=1):
            cell = QTableWidgetItem(text)
            cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, col, cell)

    def _states(self) -> Dict[TagCheck, Qt.CheckState]:
        # Riga i ↔ self.rows[i]: vale perché la tabella non si ordina (niente setSortingEnabled)
        states = {}
        for row, check in enumerate(self.rows):
            cell = self.table.item(row, 0)
            if cell is not None:
                states[check] = cell.checkState()
        return states

    def checked(self) -> Tuple[TagCheck, ...]:
        return tuple(check for check, state in self._states().items() if state == Qt.CheckState.Checked)

    def drop(self, applied: Tuple[TagCheck, ...], txt_mtimes: Mapping[str, int]) -> None:
        """Le modifiche applicate escono dall'elenco; le altre righe tengono la spunta scelta dall'utente.
        `txt_mtimes`: i file appena scritti dall'app, che restano validi per le righe rimaste."""
        if self.result is None:
            return
        states = self._states()
        result = self.result
        self.show_result(UncertainResult(result.base_dir, result.images,
                                         tuple(c for c in result.checks if c not in applied), result.errors,
                                         {**result.txt_mtimes, **txt_mtimes}))
        self.table.blockSignals(True)
        for row, check in enumerate(self.rows):
            cell = self.table.item(row, 0)
            if cell is not None and check in states:
                cell.setCheckState(states[check])
        self.table.blockSignals(False)
        self._update_button()

    def set_apply_allowed(self, allowed: bool) -> None:
        self._apply_allowed = allowed
        self._update_button()

    def _update_button(self) -> None:
        self.btn_apply.setEnabled(self._apply_allowed and bool(self.checked()))

    def _accept(self) -> None:
        chosen = self.checked()
        if chosen:
            self.edits_accepted.emit(chosen)

    def _on_thumbnail(self, key: str, image: QImage) -> None:
        icon = QIcon(QPixmap.fromImage(image))
        # setIcon emette itemChanged: senza blocco ogni miniatura ricontrollerebbe tutte le spunte
        self.table.blockSignals(True)
        for row in self.rows_by_image.get(key, []):
            cell = self.table.item(row, 0)
            if cell is not None:
                cell.setIcon(icon)
        self.table.blockSignals(False)
