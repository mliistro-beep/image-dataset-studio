# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Scheda Duplicati della modalità avanzata: confronta una o due cartelle qualsiasi e copia le immagini tenute.

Le cartelle di origine non si toccano mai: si sceglie cosa tenere in ogni gruppo e le immagini tenute (più quelle
senza duplicati) si copiano in una cartella nuova, pronta da usare come sorgente di un dataset.
"""
import os
from typing import Dict, List, Optional, Set, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget
)

from ..i18n import tr
from ..model_manager import manager
from ..project.duplicate_scan import ScanResult
from ..project.duplicates import (
    SIMILAR_THRESHOLD, DuplicateGroup, ScannedImage, check_output_dir, copy_plan, plan_copy
)
from ..workers import DuplicateScanThread, ProjectTaskThread
from .widgets import SidebarScrollArea, ThumbnailLoader

SIDEBAR_WIDTH = 340
THUMB_SIZE = 160
_FOLDER_LETTERS = ("A", "B")
_ERRORS_SHOWN = 5


def _info_text(image: ScannedImage) -> str:
    q = image.quality
    fmt = tr("dup.lossless") if q.jpeg_quality is None else tr("dup.jpeg", q=q.jpeg_quality)
    return tr("dup.info", folder=_FOLDER_LETTERS[image.folder], name=os.path.basename(image.path), w=q.width,
              h=q.height, size=f"{q.file_size / 1024:.0f}", format=fmt, sharp=f"{q.sharpness:.0f}")


class DuplicatesTab(QWidget):
    log_signal = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None   # DuplicateScanThread o ProjectTaskThread (copia)
        self.result: Optional[ScanResult] = None
        self.groups: Tuple[DuplicateGroup, ...] = ()
        self.keep_boxes: List[Dict[str, QCheckBox]] = []
        self.thumb_labels: Dict[str, QLabel] = {}
        self.thumbs = ThumbnailLoader(THUMB_SIZE, self)
        self.thumbs.loaded.connect(self._on_thumbnail)
        self._build_ui()
        self._update_controls()

    # ------------------------------------------------------------------
    # Costruzione UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        main = QHBoxLayout(self)
        main.setContentsMargins(4, 4, 4, 4)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(5, 5, 5, 5)
        side.addWidget(self._build_folders_box())
        side.addWidget(self._build_options_box())
        side.addWidget(self._build_result_box())
        side.addStretch()
        main.addWidget(SidebarScrollArea(sidebar, SIDEBAR_WIDTH))
        self.groups_area = QScrollArea()
        self.groups_area.setWidgetResizable(True)
        self._set_groups_widget(QLabel(tr("dup.empty_hint")))
        main.addWidget(self.groups_area, 1)

    def _folder_row(self, form: QFormLayout, label: str) -> QLineEdit:
        entry = QLineEdit()
        button = QPushButton(tr("dup.browse"))
        button.clicked.connect(lambda: self._browse(entry))
        row = QHBoxLayout()
        row.addWidget(entry, 1)
        row.addWidget(button)
        form.addRow(label, row)
        entry.textChanged.connect(self._invalidate)
        return entry

    def _build_folders_box(self) -> QGroupBox:
        box = QGroupBox(tr("dup.folders_box"))
        form = QFormLayout(box)
        self.entry_a = self._folder_row(form, tr("dup.folder_a"))
        self.entry_b = self._folder_row(form, tr("dup.folder_b"))
        return box

    def _build_options_box(self) -> QGroupBox:
        box = QGroupBox(tr("dup.options_box"))
        layout = QVBoxLayout(box)
        self.chk_similar = QCheckBox(tr("dup.similar"))
        self.chk_similar.setToolTip(tr("dup.similar_tip"))
        self.chk_similar.setChecked(True)
        layout.addWidget(self.chk_similar)
        form = QFormLayout()
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0.80, 0.99)
        self.spin_threshold.setSingleStep(0.01)
        self.spin_threshold.setValue(SIMILAR_THRESHOLD)
        self.spin_threshold.setToolTip(tr("dup.threshold_tip"))
        self.chk_similar.toggled.connect(lambda _checked: self._invalidate())
        form.addRow(tr("dup.threshold"), self.spin_threshold)
        layout.addLayout(form)
        self.btn_scan = QPushButton(tr("dup.scan"))
        self.btn_scan.clicked.connect(self._run_scan)
        layout.addWidget(self.btn_scan)
        self.btn_stop = QPushButton(tr("dup.stop"))
        self.btn_stop.clicked.connect(self._stop)
        layout.addWidget(self.btn_stop)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        layout.addWidget(self.lbl_status)
        return box

    def _build_result_box(self) -> QGroupBox:
        box = QGroupBox(tr("dup.result_box"))
        layout = QVBoxLayout(box)
        self.lbl_summary = QLabel(tr("dup.empty_hint"))
        self.lbl_summary.setWordWrap(True)
        layout.addWidget(self.lbl_summary)
        self.btn_copy = QPushButton(tr("dup.copy"))
        self.btn_copy.clicked.connect(self._run_copy)
        layout.addWidget(self.btn_copy)
        return box

    def _set_groups_widget(self, widget: QWidget):
        old = self.groups_area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.groups_area.setWidget(widget)

    # ------------------------------------------------------------------
    # Stato
    # ------------------------------------------------------------------
    def _browse(self, entry: QLineEdit):
        folder = QFileDialog.getExistingDirectory(self, tr("dup.browse_title"), entry.text())
        if folder:
            entry.setText(folder)

    def _folders(self) -> List[str]:
        return [self.entry_a.text().strip(), self.entry_b.text().strip()]

    def _invalidate(self):
        """Cambiate le cartelle o le opzioni, i risultati non valgono più: niente copia da una scansione vecchia."""
        if self.result is not None and not self._running():
            self.result, self.groups = None, ()
            self._show_groups()
        self._update_controls()

    def _running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_controls(self):
        running = self._running()
        for widget in (self.entry_a, self.entry_b, self.chk_similar, self.btn_scan):
            widget.setEnabled(not running)
        self.spin_threshold.setEnabled(not running and self.chk_similar.isChecked())
        self.btn_stop.setEnabled(running)
        self.btn_copy.setEnabled(not running and self.result is not None and bool(self.result.images))
        for boxes in self.keep_boxes:
            for box in boxes.values():
                box.setEnabled(not running)

    def _busy(self) -> bool:
        if self._running() or manager.busy():
            QMessageBox.information(self, tr("common.busy_title"), tr("common.busy_body"))
            return True
        return False

    def _stop(self):
        if self._running() and self.worker is not None:
            self.worker.request_stop()

    def _start(self, worker, on_finished):
        self.worker = worker
        worker.log_signal.connect(self.log_signal)
        worker.progress_signal.connect(self._on_progress)
        worker.finished_signal.connect(on_finished)
        manager.register_worker(worker)
        worker.start()
        self._update_controls()

    def _on_progress(self, message: str, percent: float):
        self.lbl_status.setText(message)
        self.progress.setValue(int(percent))

    def _finish(self, stopped: bool, error: str) -> bool:
        """Chiude un lavoro; True se è andato a buon fine."""
        if self.worker is not None:
            self.worker.wait()
        self.progress.setValue(0)
        self.lbl_status.setText("")
        self._update_controls()
        if stopped:
            self.log_signal.emit(tr("project.log_stopped"))
            return False
        if error:
            self.log_signal.emit(f"❌ {error}")
            QMessageBox.warning(self, tr("common.error"), error)
            return False
        return True

    # ------------------------------------------------------------------
    # Scansione
    # ------------------------------------------------------------------
    def _run_scan(self):
        folders = self._folders()
        if not any(folders) or any(f and not os.path.isdir(f) for f in folders):
            QMessageBox.information(self, tr("dup.folders_box"), tr("dup.no_folder"))
            return
        if folders[0] and folders[1] and os.path.realpath(folders[0]) == os.path.realpath(folders[1]):
            QMessageBox.information(self, tr("dup.folders_box"), tr("dup.same_folder"))
            return
        if self._busy():
            return
        self.result, self.groups = None, ()
        self._show_groups()
        self._start(DuplicateScanThread(folders, self.chk_similar.isChecked(), self.spin_threshold.value()),
                    self._on_scan_done)

    def _on_scan_done(self, outcome, error: str, stopped: bool):
        if not self._finish(stopped, error):
            return
        self.result, self.groups = outcome
        if self.result.errors:
            names = ", ".join(os.path.basename(p) for p, _ in self.result.errors[:_ERRORS_SHOWN])
            self.log_signal.emit(tr("dup.log_errors", count=len(self.result.errors), files=names))
        self.log_signal.emit(tr("dup.log_scan", images=len(self.result.images), groups=len(self.groups)))
        self._show_groups()
        self._update_controls()

    def _show_groups(self):
        self.keep_boxes, self.thumb_labels = [], {}
        if not self.groups:
            text = tr("dup.none", images=len(self.result.images)) if self.result else tr("dup.empty_hint")
            self._set_groups_widget(QLabel(text))
            self._update_summary()
            return
        container = QWidget()
        layout = QVBoxLayout(container)
        for index, group in enumerate(self.groups):
            layout.addWidget(self._group_box(index, group))
        layout.addStretch()
        self._set_groups_widget(container)
        self.thumbs.load((path, path) for path in self.thumb_labels)
        self._update_summary()

    def _group_box(self, index: int, group: DuplicateGroup) -> QGroupBox:
        title = tr("dup.group_title", n=index + 1, kind=tr(f"dup.kind_{group.kind}"))
        box = QGroupBox(f"{title} ({len(group.members)})")
        row = QHBoxLayout(box)
        boxes: Dict[str, QCheckBox] = {}
        for image in group.members:
            cell = QVBoxLayout()
            thumb = QLabel()
            thumb.setFixedSize(THUMB_SIZE, THUMB_SIZE)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setToolTip(image.path)
            self.thumb_labels[image.path] = thumb
            cell.addWidget(thumb)
            keep = QCheckBox(tr("dup.keep") + ("  " + tr("dup.suggested") if image.path == group.keep else ""))
            keep.setChecked(image.path == group.keep)
            keep.toggled.connect(self._update_summary)
            boxes[image.path] = keep
            cell.addWidget(keep)
            info = QLabel(_info_text(image))
            info.setStyleSheet("font-size: 11px;")
            cell.addWidget(info)
            cell.addStretch()
            row.addLayout(cell)
        row.addStretch()
        self.keep_boxes.append(boxes)
        return box

    def _on_thumbnail(self, key: str, image: QImage):
        label = self.thumb_labels.get(key)
        if label is not None:
            label.setPixmap(QPixmap.fromImage(image))

    # ------------------------------------------------------------------
    # Copia
    # ------------------------------------------------------------------
    def _kept(self) -> Dict[int, Set[str]]:
        return {i: {path for path, box in boxes.items() if box.isChecked()} for i, boxes in enumerate(self.keep_boxes)}

    def _update_summary(self):
        if self.result is None:
            self.lbl_summary.setText(tr("dup.empty_hint"))
            return
        plan = plan_copy(self.result.images, self.groups, self._kept(), "")
        self.lbl_summary.setText(tr("dup.summary", images=len(self.result.images), groups=len(self.groups),
                                    keep=len(plan)))

    def _run_copy(self):
        if self.result is None:
            return
        out_dir = QFileDialog.getExistingDirectory(self, tr("dup.copy_title"))
        if not out_dir:
            return
        sources = self.result.folders   # quelle analizzate, non il testo attuale dei campi
        problem = check_output_dir(out_dir, sources)
        if problem:
            QMessageBox.warning(self, tr("dup.result_box"), tr(f"dup.out_{problem}"))
            return
        plan = plan_copy(self.result.images, self.groups, self._kept(), out_dir)
        answer = QMessageBox.question(self, tr("dup.result_box"),
                                      tr("dup.copy_confirm", count=len(plan), folder=out_dir),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes or self._busy():
            return
        expected = {image.path: image.stamp for image in self.result.images}
        self._start(ProjectTaskThread(lambda should_stop, log: copy_plan(plan, should_stop, sources, expected)),
                    lambda result, error, stopped: self._on_copy_done(result, error, stopped, out_dir))

    def _on_copy_done(self, result, error: str, stopped: bool, out_dir: str):
        if not self._finish(stopped, error):
            # La cartella di destinazione contiene solo una parte delle immagini
            self.log_signal.emit(tr("dup.log_partial", folder=out_dir))
            return
        self.log_signal.emit(tr("dup.log_copied", count=result.copied, folder=out_dir))
        if result.skipped:
            names = ", ".join(os.path.basename(p) for p in result.skipped[:_ERRORS_SHOWN])
            self.log_signal.emit(tr("dup.log_skipped", count=len(result.skipped), files=names))
            QMessageBox.warning(self, tr("dup.result_box"), tr("dup.log_skipped", count=len(result.skipped),
                                                               files=names))
