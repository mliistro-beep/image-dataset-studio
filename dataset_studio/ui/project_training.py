# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Azioni della fase 6 nella scheda Progetto: preparazione del training (ripetizioni suggerite, comando per
Anima LoRA Studio, TOML di dataset per sd-scripts) e ricerca testuale. Mixin come project_captions.py: usa lo
stato e i metodi di ProjectTab."""
import os
from typing import Any, Callable, Optional, cast

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget
)

from ..config import load_settings, save_settings
from ..dataset.layout import write_text_atomic
from ..i18n import tr
from ..project.format_profiles import export_dir, is_export_folder
from ..project.project_file import Project
from ..project.text_search import SearchResult, clean_query
from ..project.training_plan import (
    dataset_toml, export_image_count, exported_layout, plan_training, project_name, studio_command,
)
from ..workers import TextSearchThread

DEFAULT_LORA_DIR = os.path.join("~", "LoRA")
_COMMAND_HEIGHT = 70


class TrainingActionsMixin:
    base_dir: str
    project: Optional[Project]
    project_error: str
    log_signal: Any
    result_tabs: Any
    search: Any
    combo_profile: Any
    combo_layout: Any
    # Metodi di ProjectTab
    _effective_project: Callable[[Project], Project]
    _launch: Callable[..., None]

    def _parent_widget(self) -> QWidget:
        return cast(QWidget, self)

    # --- costruzione ----------------------------------------------------------------------------------------
    def _build_training_box(self) -> QGroupBox:
        box = QGroupBox(tr("training.box"))
        layout = QVBoxLayout(box)
        form = QFormLayout()
        saved = load_settings().get("lora_output_dir")
        self.entry_lora_dir = QLineEdit(saved if isinstance(saved, str) and saved.strip() else DEFAULT_LORA_DIR)
        self.entry_lora_dir.setToolTip(tr("training.output_tip"))
        self.entry_lora_dir.editingFinished.connect(
            lambda: save_settings({"lora_output_dir": self.entry_lora_dir.text().strip()}))
        form.addRow(tr("training.output"), self.entry_lora_dir)
        layout.addLayout(form)
        self.btn_prepare = QPushButton(tr("training.run"))
        self.btn_prepare.setToolTip(tr("training.run_tip"))
        self.btn_prepare.clicked.connect(self._prepare_training)
        layout.addWidget(self.btn_prepare)
        self.lbl_training = QLabel()
        self.lbl_training.setWordWrap(True)
        layout.addWidget(self.lbl_training)
        self.txt_command = QPlainTextEdit()
        self.txt_command.setReadOnly(True)
        self.txt_command.setFixedHeight(_COMMAND_HEIGHT)
        self.txt_command.setPlaceholderText(tr("training.command_ph"))
        layout.addWidget(self.txt_command)
        self.btn_copy = QPushButton(tr("training.copy"))
        self.btn_copy.clicked.connect(self._copy_command)
        layout.addWidget(self.btn_copy)
        # Il comando vale per il formato e le righe con cui è stato preparato: cambiandoli non deve restare
        for combo in (self.combo_profile, self.combo_layout):
            combo.currentIndexChanged.connect(lambda _i: self._clear_training())
        return box

    def _build_search_box(self) -> QGroupBox:
        box = QGroupBox(tr("search.box"))
        layout = QVBoxLayout(box)
        self.entry_search = QLineEdit()
        self.entry_search.setPlaceholderText(tr("search.placeholder"))
        self.entry_search.setToolTip(tr("search.tip"))
        self.entry_search.returnPressed.connect(self._run_search)
        self.entry_search.textChanged.connect(lambda _t: self._search_button_state())
        layout.addWidget(self.entry_search)
        self.btn_search = QPushButton(tr("search.run"))
        self.btn_search.clicked.connect(self._run_search)
        layout.addWidget(self.btn_search)
        return box

    def _training_controls(self, usable: bool) -> None:
        allowed = usable and not self.project_error
        self.btn_prepare.setEnabled(allowed)
        self.btn_copy.setEnabled(bool(self.txt_command.toPlainText()))
        self._search_allowed = allowed
        self._search_button_state()

    def _search_button_state(self) -> None:
        allowed = getattr(self, "_search_allowed", False)
        self.btn_search.setEnabled(allowed and bool(clean_query(self.entry_search.text())))
        self.entry_search.setEnabled(allowed)

    def _clear_training(self) -> None:
        self.lbl_training.setText("")
        self.txt_command.setPlainText("")
        self.btn_copy.setEnabled(False)

    # --- training -------------------------------------------------------------------------------------------
    def _prepare_training(self) -> None:
        profile, chosen_layout = self.combo_profile.currentData(), self.combo_layout.currentData()
        folder = export_dir(self.base_dir, profile)
        # Solo una cartella creata dall'esportazione: una dell'utente con lo stesso nome non è stata formattata
        images = export_image_count(folder) if is_export_folder(folder) else 0
        if images == 0:
            QMessageBox.information(self._parent_widget(), tr("training.box"),
                                    tr("training.need_export", folder=os.path.basename(folder)))
            return
        project = self._effective_project(self.project or Project())
        plan = plan_training(project.lora_type, images)
        layout = exported_layout(folder, chosen_layout)
        toml_path = f"{folder}.toml"
        try:
            write_text_atomic(toml_path, dataset_toml(folder, plan, layout, project.trigger_word))
        except (OSError, UnicodeError) as e:   # UnicodeError: nome di cartella non UTF-8, che TOML non accetta
            QMessageBox.warning(self._parent_widget(), tr("common.error"), str(e))
            return
        output = os.path.expanduser(self.entry_lora_dir.text().strip() or DEFAULT_LORA_DIR)
        name = project_name(project.trigger_word, os.path.basename(self.base_dir))
        self.txt_command.setPlainText(studio_command(plan, name, folder, output))
        self.btn_copy.setEnabled(True)
        text = tr("training.summary", preset=plan.preset, images=plan.images, repeats=plan.repeats,
                  epochs=plan.epochs, steps=plan.total_steps)
        if layout == "two_lines":
            # Anima LoRA Studio non attiva enable_wildcard: sd-scripts leggerebbe solo la prima riga (i tag)
            text += "\n" + tr("training.two_lines_warning")
        self.lbl_training.setText(text)
        self.log_signal.emit(tr("training.log_done", toml=toml_path, repeats=plan.repeats, epochs=plan.epochs,
                                steps=plan.total_steps))
        if layout == "two_lines":
            self.log_signal.emit("⚠️ " + tr("training.two_lines_warning"))

    def _copy_command(self) -> None:
        command = self.txt_command.toPlainText()
        if command:
            QGuiApplication.clipboard().setText(command)
            self.log_signal.emit(tr("training.copied"))

    # --- ricerca --------------------------------------------------------------------------------------------
    def _run_search(self) -> None:
        query = clean_query(self.entry_search.text())
        if not query or not self.btn_search.isEnabled():
            return
        base_dir = self.base_dir
        self._launch(lambda: TextSearchThread(base_dir, query), self._on_search_done, writes=False)

    def _on_search_done(self, result: SearchResult) -> None:
        if result.base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo
        self.search.show_result(result)
        self.log_signal.emit(tr("search.log_done", query=result.query, images=result.images))
        for path, error in result.errors:
            self.log_signal.emit(tr("project.log_file_error", file=os.path.basename(path), error=error))
        self.result_tabs.setCurrentWidget(self.search.page)
