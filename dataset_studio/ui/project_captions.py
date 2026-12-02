# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Azioni della fase 5 nella scheda Progetto (caption ↔ tag ed esportazione nei profili di formato), in un mixin
a parte perché project_tab.py resti leggibile. Usa lo stato e i metodi di ProjectTab (base_dir, project, vocab,
_launch, _start, _keep, _effective_project, …)."""
import dataclasses
import os
from typing import Any, Callable, FrozenSet, Optional, Tuple, cast

from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget
)

from ..config import AVAILABLE_MODELS, TAGS_DIR
from ..engines import wd14
from ..i18n import tr
from ..project.caption_tags import CaptionResult, build_caption_vocab, compare_dataset
from ..project.consistency import read_tag_texts
from ..project.format_profiles import LAYOUTS, PROFILES, ExportResult, character_keys, export_dataset
from ..project.operations import OperationResult, apply_tag_edits, tag_file_mtimes
from ..project.project_file import Project
from .caption_view import CaptionRow, plan_caption_edits


def _tagger_csv(title: str) -> str:
    """Il CSV del tagger scelto in Batch Tag se è già scaricato, altrimenti ''."""
    info = AVAILABLE_MODELS.get(title)
    path = wd14.model_paths(info["repo"])[1] if info else ""
    return path if path and os.path.isfile(path) else ""


class CaptionActionsMixin:
    base_dir: str
    project: Optional[Project]
    project_error: str
    vocab: Any
    tab_tag: Any
    log_signal: Any
    result_tabs: Any
    captions: Any
    # Metodi di ProjectTab
    _effective_project: Callable[[Project], Project]
    _keep: Callable[[], tuple]
    _start: Callable[..., None]
    _running: Callable[[], bool]
    _log_result: Callable[[str, OperationResult], None]
    _clear_training: Callable[[], None]

    def _widget(self) -> QWidget:
        return cast(QWidget, self)

    def _build_caption_box(self) -> QGroupBox:
        box = QGroupBox(tr("captions.box"))
        layout = QVBoxLayout(box)
        info = QLabel(tr("captions.info"))
        info.setWordWrap(True)
        info.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        layout.addWidget(info)
        self.btn_compare = QPushButton(tr("captions.run"))
        self.btn_compare.setToolTip(tr("captions.run_tip"))
        self.btn_compare.clicked.connect(self._run_compare)
        layout.addWidget(self.btn_compare)
        form = QFormLayout()
        self.combo_profile = QComboBox()
        for profile in PROFILES:
            self.combo_profile.addItem(tr(f"format.profile_{profile}"), profile)
        self.combo_profile.setToolTip(tr("format.profile_tip"))
        form.addRow(tr("format.profile"), self.combo_profile)
        self.combo_layout = QComboBox()
        for layout_id in LAYOUTS:
            self.combo_layout.addItem(tr(f"format.layout_{layout_id}"), layout_id)
        self.combo_layout.setToolTip(tr("format.layout_tip"))
        form.addRow(tr("format.layout"), self.combo_layout)
        layout.addLayout(form)
        self.btn_export = QPushButton(tr("format.run"))
        self.btn_export.setToolTip(tr("format.run_tip"))
        self.btn_export.clicked.connect(self._run_export)
        layout.addWidget(self.btn_export)
        return box

    def _caption_controls(self, usable: bool) -> None:
        allowed = usable and not self.project_error
        for widget in (self.btn_compare, self.btn_export, self.combo_profile, self.combo_layout):
            widget.setEnabled(allowed)
        self.captions.set_apply_allowed(allowed)

    def _characters(self) -> FrozenSet[str]:
        path = _tagger_csv(self.tab_tag.combo_model.currentData())
        try:
            return character_keys(wd14.read_tags_csv(path)) if path else frozenset()
        except (OSError, KeyError, UnicodeDecodeError):
            return frozenset()

    # --- caption ↔ tag ---------------------------------------------------------------------------------------
    def _run_compare(self) -> None:
        title = self.tab_tag.combo_model.currentData()
        csv_path = _tagger_csv(title)
        if not csv_path:
            QMessageBox.information(self._widget(), tr("captions.box"), tr("captions.need_csv", model=title))
            return
        base_dir, vocab = self.base_dir, self.vocab
        project = self._effective_project(self.project or Project())
        excluded = tuple(project.omit_concepts) + self._keep()

        def task(should_stop, _log) -> CaptionResult:
            cvocab = build_caption_vocab(wd14.read_tags_csv(csv_path), vocab)
            # Le date prima della lettura: un .txt cambiato durante il confronto non deve sembrare controllato
            names = [n for n in os.listdir(os.path.join(base_dir, TAGS_DIR)) if n.lower().endswith(".txt")] \
                if os.path.isdir(os.path.join(base_dir, TAGS_DIR)) else []
            mtimes = tag_file_mtimes(base_dir, names)
            texts = read_tag_texts(base_dir, should_stop)
            result = compare_dataset(base_dir, texts, cvocab, vocab, excluded, should_stop)
            return dataclasses.replace(result, txt_mtimes=mtimes)

        self._start(task, self._on_compare_done, writes=False)

    def _on_compare_done(self, result: CaptionResult) -> None:
        if result.base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo
        self.captions.show_result(result)
        contradictions = sum(len(c.comparison.contradictions) for c in result.checks)
        additions = sum(len(c.comparison.missing) for c in result.checks)
        self.log_signal.emit(tr("captions.log_done", images=len(result.checks), contradictions=contradictions,
                                add=additions, without=result.without_caption))
        for name, error in result.errors:
            self.log_signal.emit(tr("project.log_file_error", file=name, error=error))
        self.result_tabs.setCurrentWidget(self.captions.page)

    def _apply_captions(self, rows: Tuple[CaptionRow, ...]) -> None:
        result = self.captions.result
        if result is None or result.base_dir != self.base_dir or self._running():
            return
        edits = plan_caption_edits(rows)
        answer = QMessageBox.question(self._widget(), tr("captions.box"),
                                      tr("captions.apply_confirm", count=len(rows), files=len(edits)),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        base_dir, keep, mtimes = self.base_dir, self._keep(), dict(result.txt_mtimes)
        self._start(lambda should_stop, log: apply_tag_edits(base_dir, edits, keep, should_stop, mtimes),
                    lambda outcome: self._on_captions_applied(outcome, rows), writes=True)

    def _on_captions_applied(self, result: OperationResult, rows: Tuple[CaptionRow, ...]) -> None:
        self._log_result("captions.log_applied", result)
        failed = {name for name, _error in result.errors}
        written = {r.txt for r in rows} - failed
        self.captions.drop(tuple(r for r in rows if r.txt not in failed), tag_file_mtimes(self.base_dir, written))

    # --- esportazione ---------------------------------------------------------------------------------------
    def _run_export(self) -> None:
        profile, layout = self.combo_profile.currentData(), self.combo_layout.currentData()
        base_dir, characters = self.base_dir, self._characters()
        project = self._effective_project(self.project or Project())
        self._start(lambda should_stop, log: export_dataset(base_dir, profile, layout, project, characters,
                                                              should_stop),
                    self._on_export_done, writes=False)

    def _on_export_done(self, result: ExportResult) -> None:
        self._clear_training()   # i numeri e il comando di prima non valgono più per la cartella riscritta
        self.log_signal.emit(tr("format.log_done", count=result.written, folder=result.folder,
                                without=result.without_tags, removed=result.removed))
        for name, error in result.errors:
            self.log_signal.emit(tr("project.log_file_error", file=name, error=error))
        if result.errors:
            QMessageBox.warning(self._widget(), tr("format.run"),
                                tr("format.errors", count=len(result.errors)))

