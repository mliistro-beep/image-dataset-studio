# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Viste dell'analisi di coerenza (scheda Progetto): Coerenza, Frequenze, Proposte.

Si aggiungono come schede accanto a Problemi. Le proposte si spuntano e si aggiungono ai concetti da omettere
solo col pulsante: nessuna modifica automatica.
"""
from typing import List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QListWidget, QListWidgetItem, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget
)

from ..i18n import tr
from ..project.lora_profiles import DatasetAnalysis

_FILES_SHOWN = 20


def files_text(files: Sequence[str]) -> str:
    shown = ", ".join(files[:_FILES_SHOWN])
    return shown + (f" … (+{len(files) - _FILES_SHOWN})" if len(files) > _FILES_SHOWN else "")


def make_table(headers: List[str], stretch: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return table


def fill_table(table: QTableWidget, rows: List[Tuple[str, ...]]) -> None:
    table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for col, text in enumerate(values):
            table.setItem(row, col, QTableWidgetItem(text))
    table.resizeColumnsToContents()


class AnalysisTabs(QWidget):
    """Contiene le tre viste; `install` le aggiunge a un QTabWidget esistente."""
    proposals_accepted = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.consistency = make_table([tr("project.col_kind"), tr("project.col_tag"), tr("project.col_file")], 2)
        self.frequencies = make_table([tr("project.col_tag"), tr("project.col_images"), tr("project.col_share")], 0)
        self.proposals_page = QWidget()
        layout = QVBoxLayout(self.proposals_page)
        self.lbl_proposals = QLabel(tr("project.proposals_none"))
        self.lbl_proposals.setWordWrap(True)
        layout.addWidget(self.lbl_proposals)
        self.list_proposals = QListWidget()
        layout.addWidget(self.list_proposals)
        self.btn_add = QPushButton(tr("project.proposals_add"))
        self.btn_add.clicked.connect(self._accept)
        self.btn_add.setEnabled(False)
        self._add_allowed = True
        layout.addWidget(self.btn_add)
        self.list_proposals.itemChanged.connect(lambda _item: self._update_button())

    def install(self, tabs: QTabWidget) -> None:
        tabs.addTab(self.consistency, tr("project.tab_consistency"))
        tabs.addTab(self.frequencies, tr("project.tab_frequencies"))
        tabs.addTab(self.proposals_page, tr("project.tab_proposals"))

    def clear(self) -> None:
        self.show_analysis(None, "")

    def show_analysis(self, analysis: Optional[DatasetAnalysis], lora_label: str, has_vocab: bool = True) -> None:
        fill_table(self.consistency, self._consistency_rows(analysis) if analysis else [])
        fill_table(self.frequencies, [(s.tag, str(s.count), f"{100 * s.count / analysis.images:.0f}%")
                                 for s in analysis.stats] if analysis and analysis.images else [])
        self.list_proposals.clear()
        for tag in analysis.proposals if analysis else ():
            item = QListWidgetItem(tag)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.list_proposals.addItem(item)
        if analysis is None:
            self.lbl_proposals.setText(tr("project.proposals_none"))
        elif not has_vocab:
            self.lbl_proposals.setText(tr("project.analysis_need_vocab"))
        elif analysis.proposals:
            self.lbl_proposals.setText(tr("project.proposals_info", type=lora_label))
        else:
            self.lbl_proposals.setText(tr("project.proposals_none"))
        self._update_button()

    @staticmethod
    def _consistency_rows(analysis: DatasetAnalysis) -> List[Tuple[str, ...]]:
        rows: List[Tuple[str, ...]] = []
        if analysis.subject_traits:
            rows.append((tr("project.kind_subject"), ", ".join(analysis.subject_traits), ""))
        for c in analysis.contradictions:
            for tag, files in c.minority:
                detail = tr("project.contradiction_detail", tag=tag, count=len(files), dominant=c.dominant,
                            dominant_count=c.dominant_count)
                rows.append((tr("project.kind_contradiction"), detail, files_text(files)))
        rows += [(tr("project.kind_isolated"), s.tag, files_text(s.files)) for s in analysis.isolated]
        return rows

    def drop(self, tags: Sequence[str]) -> None:
        """Toglie dall'elenco le proposte già aggiunte ai concetti."""
        for row in reversed(range(self.list_proposals.count())):
            item = self.list_proposals.item(row)
            if item is not None and item.text() in tags:
                self.list_proposals.takeItem(row)
        self._update_button()

    def _checked(self) -> Tuple[str, ...]:
        items = (self.list_proposals.item(i) for i in range(self.list_proposals.count()))
        return tuple(item.text() for item in items if item is not None and item.checkState() == Qt.CheckState.Checked)

    def set_add_allowed(self, allowed: bool) -> None:
        """Il pulsante si spegne quando il progetto non si può salvare (lavoro in corso, nessun dataset, errore)."""
        self._add_allowed = allowed
        self._update_button()

    def _update_button(self) -> None:
        self.btn_add.setEnabled(self._add_allowed and bool(self._checked()))

    def _accept(self) -> None:
        chosen = self._checked()
        if chosen:
            self.proposals_accepted.emit(chosen)
