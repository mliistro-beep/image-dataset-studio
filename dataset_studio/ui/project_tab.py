# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Scheda Progetto della modalità avanzata: impostazioni del progetto, filtro dei concetti, controllo del dataset.

Visibile solo con la modalità avanzata accesa. Lavora sul dataset aperto nelle schede Batch; le operazioni su
file girano in un ProjectTaskThread, uno alla volta con gli altri worker.
"""
import os
from collections import defaultdict
from typing import Any, Callable, DefaultDict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
    QWidget
)

from ..config import CAPTIONS_DIR, TAGS_DIR, load_settings
from ..danbooru.data import cached_vocabulary, load_vocabulary
from ..danbooru.vocab import TagVocabulary, group_tags, unknown_group_refs
from ..i18n import tr
from ..model_manager import manager
from ..project.concepts import with_group_tags
from ..project.consistency import read_tag_texts
from ..project.dataset_check import Issue, check_folder
from ..project.dataset_review import ReviewResult
from ..project.lora_profiles import DatasetAnalysis, analyze_texts
from ..project.omit_filter import normalize_tag
from ..project.uncertain_tags import TagCheck, UncertainResult, plan_edits
from ..project.operations import (
    OperationResult, apply_fixes, apply_omit_filter, apply_strip_implied, apply_tag_edits, tag_file_mtimes
)
from ..project.project_file import (
    LORA_TYPES, Project, ProjectFileError, load_project, parse_concepts, save_project
)
from ..workers import DatasetReviewThread, ProjectTaskThread, UncertainTagsThread
from .analysis_view import AnalysisTabs
from .caption_view import CaptionTabs
from .project_captions import CaptionActionsMixin
from .project_training import TrainingActionsMixin
from .review_view import ReviewTabs
from .search_view import SearchTabs
from .tag_group_tree import TagGroupTree
from .uncertain_view import UncertainTabs
from .widgets import SidebarScrollArea

SIDEBAR_WIDTH = 360
_CONCEPTS_HEIGHT = 90
_GROUPS_HEIGHT = 200
AESTHETIC_KINDS = ("none", "anime", "photo")


def _set_text_silently(entry: QLineEdit, text: str) -> None:
    """Cambia il testo senza textChanged: i campi delle schede Batch salverebbero il valore nei settings."""
    entry.blockSignals(True)
    entry.setText(text)
    entry.blockSignals(False)


class ProjectTab(CaptionActionsMixin, TrainingActionsMixin, QWidget):
    log_signal = Signal(str)

    def __init__(self, tab_tag, tab_caption, parent=None):
        super().__init__(parent)
        self.tab_tag = tab_tag
        self.tab_caption = tab_caption
        self.base_dir = ""
        self.project: Optional[Project] = None
        self.project_error = ""
        self.advanced = False
        self.worker: Optional[Any] = None   # ProjectTaskThread, DatasetReviewThread o UncertainTagsThread
        self.issues: List[Issue] = []
        self.issues_base = ""   # dataset a cui si riferiscono i problemi mostrati
        self._loading = False
        self.vocab: Optional[TagVocabulary] = None   # vocabolario Danbooru, caricato all'accensione dell'avanzata
        self._build_ui()
        self.set_dataset(tab_tag.base_dir)

    # ------------------------------------------------------------------
    # Costruzione UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        main = QHBoxLayout(self)
        main.setContentsMargins(4, 4, 4, 4)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(5, 5, 5, 5)
        self.lbl_dataset = QLabel()
        self.lbl_dataset.setWordWrap(True)
        side.addWidget(self.lbl_dataset)
        side.addWidget(self._build_project_box())
        side.addWidget(self._build_filter_box())
        side.addWidget(self._build_check_box())
        side.addWidget(self._build_review_box())
        side.addWidget(self._build_uncertain_box())
        side.addWidget(self._build_caption_box())
        side.addWidget(self._build_training_box())
        side.addWidget(self._build_search_box())
        # Avanzamento del lavoro in corso (analisi, tag incerti, operazioni sui file)
        self.lbl_progress = QLabel()
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        side.addWidget(self.lbl_progress)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFixedHeight(14)
        self.progress.setTextVisible(False)
        self.progress.hide()
        side.addWidget(self.progress)
        side.addStretch()
        main.addWidget(SidebarScrollArea(sidebar, SIDEBAR_WIDTH))
        main.addWidget(self._build_results_box(), 1)

    def _build_project_box(self) -> QGroupBox:
        box = QGroupBox(tr("project.box"))
        form = QFormLayout(box)
        self.combo_type = QComboBox()
        for lora_type in LORA_TYPES:
            self.combo_type.addItem(tr(f"project.type_{lora_type}"), lora_type)
        self.combo_type.currentIndexChanged.connect(self._on_project_edited)
        form.addRow(tr("project.type"), self.combo_type)
        self.entry_trigger = QLineEdit()
        self.entry_trigger.setPlaceholderText(tr("tag.trigger_ph"))
        self.entry_trigger.setToolTip(tr("project.trigger_tip"))
        self.entry_trigger.textChanged.connect(self._on_project_edited)
        form.addRow(tr("project.trigger"), self.entry_trigger)
        # Per i profili di formato (Anima): serie e artista non sono tra i tag di WD14
        self.entry_series = QLineEdit()
        self.entry_series.setToolTip(tr("project.series_tip"))
        self.entry_series.textChanged.connect(self._on_project_edited)
        form.addRow(tr("project.series"), self.entry_series)
        self.entry_artist = QLineEdit()
        self.entry_artist.setToolTip(tr("project.artist_tip"))
        self.entry_artist.textChanged.connect(self._on_project_edited)
        form.addRow(tr("project.artist"), self.entry_artist)
        self.txt_concepts = QPlainTextEdit()
        self.txt_concepts.setPlaceholderText(tr("project.concepts_ph"))
        self.txt_concepts.setToolTip(tr("project.concepts_tip"))
        self.txt_concepts.setFixedHeight(_CONCEPTS_HEIGHT)
        self.txt_concepts.textChanged.connect(self._on_project_edited)
        form.addRow(tr("project.concepts"), self.txt_concepts)
        self.btn_vocab = QPushButton(tr("project.vocab_download"))
        self.btn_vocab.setToolTip(tr("project.vocab_tip"))
        self.btn_vocab.clicked.connect(self._download_vocabulary)
        form.addRow(tr("project.groups"), self.btn_vocab)
        self.tree_groups = TagGroupTree()
        self.tree_groups.setToolTip(tr("project.groups_tip"))
        self.tree_groups.setFixedHeight(_GROUPS_HEIGHT)
        self.tree_groups.changed.connect(self._on_project_edited)
        self.tree_groups.hide()
        form.addRow(self.tree_groups)
        self.lbl_project_status = QLabel()
        self.lbl_project_status.setWordWrap(True)
        self.lbl_project_status.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        form.addRow(self.lbl_project_status)
        return box

    def _build_filter_box(self) -> QGroupBox:
        box = QGroupBox(tr("project.filter_box"))
        layout = QVBoxLayout(box)
        info = QLabel(tr("project.filter_info"))
        info.setWordWrap(True)
        info.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        layout.addWidget(info)
        self.btn_filter = QPushButton(tr("project.filter_run"))
        self.btn_filter.clicked.connect(self._run_filter)
        layout.addWidget(self.btn_filter)
        return box

    def _build_check_box(self) -> QGroupBox:
        box = QGroupBox(tr("project.check_box"))
        layout = QVBoxLayout(box)
        self.btn_check = QPushButton(tr("project.check_run"))
        self.btn_check.clicked.connect(self._run_check)
        layout.addWidget(self.btn_check)
        self.btn_analyze = QPushButton(tr("project.analyze_run"))
        self.btn_analyze.setToolTip(tr("project.analyze_tip"))
        self.btn_analyze.clicked.connect(self._run_analysis)
        layout.addWidget(self.btn_analyze)
        self.btn_fix = QPushButton(tr("project.fix_run", count=0))
        self.btn_fix.setToolTip(tr("project.fix_tip"))
        self.btn_fix.clicked.connect(self._run_fixes)
        layout.addWidget(self.btn_fix)
        self.btn_strip = QPushButton(tr("project.strip_run", count=0))
        self.btn_strip.setToolTip(tr("project.strip_tip"))
        self.btn_strip.clicked.connect(self._run_strip_implied)
        layout.addWidget(self.btn_strip)
        self.btn_stop = QPushButton(tr("project.stop"))
        self.btn_stop.clicked.connect(self._stop)
        layout.addWidget(self.btn_stop)
        return box

    def _build_review_box(self) -> QGroupBox:
        box = QGroupBox(tr("review.box"))
        layout = QVBoxLayout(box)
        self.chk_review_siglip = QCheckBox(tr("review.use_siglip"))
        self.chk_review_siglip.setToolTip(tr("review.use_siglip_tip"))
        self.chk_review_siglip.setChecked(True)
        layout.addWidget(self.chk_review_siglip)
        form = QFormLayout()
        self.combo_aesthetic = QComboBox()
        for kind in AESTHETIC_KINDS:
            self.combo_aesthetic.addItem(tr(f"review.aesthetic_{kind}"), kind)
        self.combo_aesthetic.setToolTip(tr("review.aesthetic_tip"))
        form.addRow(tr("review.aesthetic"), self.combo_aesthetic)
        layout.addLayout(form)
        self.btn_review = QPushButton(tr("review.run"))
        self.btn_review.setToolTip(tr("review.run_tip"))
        self.btn_review.clicked.connect(self._run_review)
        layout.addWidget(self.btn_review)
        return box

    def _build_uncertain_box(self) -> QGroupBox:
        box = QGroupBox(tr("uncertain.box"))
        layout = QVBoxLayout(box)
        info = QLabel(tr("uncertain.info"))
        info.setWordWrap(True)
        info.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        layout.addWidget(info)
        self.btn_uncertain = QPushButton(tr("uncertain.run"))
        self.btn_uncertain.setToolTip(tr("uncertain.run_tip"))
        self.btn_uncertain.clicked.connect(self._run_uncertain)
        layout.addWidget(self.btn_uncertain)
        return box

    def _build_results_box(self) -> QGroupBox:
        box = QGroupBox(tr("project.results_box"))
        outer = QVBoxLayout(box)
        self.result_tabs = QTabWidget()
        problems = QWidget()
        layout = QVBoxLayout(problems)
        layout.setContentsMargins(0, 4, 0, 0)
        self.result_tabs.addTab(problems, tr("project.tab_problems"))
        self.analysis = AnalysisTabs(box)
        self.analysis.proposals_accepted.connect(self._add_proposals)
        self.analysis.install(self.result_tabs)
        self.review = ReviewTabs(box)
        self.review.install(self.result_tabs)
        self.uncertain = UncertainTabs(box)
        self.uncertain.edits_accepted.connect(self._apply_uncertain)
        self.uncertain.install(self.result_tabs)
        self.captions = CaptionTabs(box)
        self.captions.edits_accepted.connect(self._apply_captions)
        self.captions.install(self.result_tabs)
        self.search = SearchTabs(box)
        self.search.install(self.result_tabs)
        outer.addWidget(self.result_tabs)
        self.lbl_results = QLabel(tr("project.results_none"))
        self.lbl_results.setWordWrap(True)
        layout.addWidget(self.lbl_results)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr("project.col_folder"), tr("project.col_file"),
                                              tr("project.col_problem"), tr("project.col_detail")])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        return box

    # ------------------------------------------------------------------
    # Progetto
    # ------------------------------------------------------------------
    def set_dataset(self, base_dir: str):
        self.base_dir = base_dir
        self.project, self.project_error = None, ""
        if base_dir:
            try:
                self.project = load_project(base_dir)
            except ProjectFileError as e:
                self.project_error = str(e)
                if self.advanced:   # spenta, l'app non deve parlare del progetto
                    self.log_signal.emit(f"⚠️ {e}")
        self._fill_form(self.project or Project())
        self._show_issues([])
        self.analysis.clear()
        self.review.clear()
        self.uncertain.clear()
        self.captions.clear()
        self.search.clear()
        self._clear_training()
        self.lbl_results.setText(tr("project.results_none"))
        if self.advanced:   # spenta, i campi Batch restano come nella modalità di base
            self._apply_trigger()
        self._update_controls()

    def _fill_form(self, project: Project):
        self._loading = True
        self.combo_type.setCurrentIndex(max(self.combo_type.findData(project.lora_type), 0))
        self.entry_trigger.setText(project.trigger_word)
        self.entry_series.setText(project.series)
        self.entry_artist.setText(project.artist)
        self.txt_concepts.setPlainText("\n".join(project.omit_concepts))
        self.tree_groups.set_refs(project.omit_groups)
        self._loading = False
        name = os.path.basename(self.base_dir) if self.base_dir else ""
        self.lbl_dataset.setText(tr("project.dataset", name=name) if name else tr("project.no_dataset"))
        if self.project_error:
            self.lbl_project_status.setText(tr("project.status_error"))
        elif self.base_dir and self.project is None:
            self.lbl_project_status.setText(tr("project.status_new"))
        else:
            self.lbl_project_status.setText("")

    def _form_project(self) -> Project:
        # Senza vocabolario l'albero è vuoto: i gruppi già scelti restano quelli del file
        groups = self.tree_groups.refs() if self.vocab is not None else (self.project or Project()).omit_groups
        return Project(lora_type=self.combo_type.currentData(), trigger_word=self.entry_trigger.text().strip(),
                       omit_concepts=parse_concepts(self.txt_concepts.toPlainText()), omit_groups=groups,
                       series=self.entry_series.text().strip(), artist=self.entry_artist.text().strip())

    def _on_project_edited(self):
        """Salvataggio automatico a ogni modifica, come i settings: niente testo da perdere cambiando dataset."""
        if self._loading or not self.base_dir or self.project_error:
            return
        project = self._form_project()
        try:
            save_project(self.base_dir, project)
        except (OSError, ValueError) as e:
            self.lbl_project_status.setText(tr("project.save_error", error=e))
            self.log_signal.emit(tr("project.save_error", error=e))
            return
        self.project = project
        self.lbl_project_status.setText(tr("project.status_saved"))
        self._clear_training()   # tipo di LoRA e trigger word cambiano ripetizioni e comando
        self._apply_trigger()

    def set_advanced(self, enabled: bool):
        self.advanced = enabled
        if enabled and self.project_error:
            self.log_signal.emit(f"⚠️ {self.project_error}")
        if enabled and self.vocab is None:
            cached = cached_vocabulary()   # solo la cache (2 MB): il download lo chiede l'utente
            if cached is not None:
                self._set_vocabulary(cached)
        self._apply_trigger()

    def _set_vocabulary(self, vocab: TagVocabulary):
        self.vocab = vocab
        self._loading = True
        self.tree_groups.set_vocabulary(vocab, (self.project or Project()).omit_groups)
        self._loading = False
        self.btn_vocab.hide()
        self.tree_groups.show()
        self._update_controls()

    def _download_vocabulary(self):
        self._start(lambda should_stop, log: load_vocabulary(lambda *a: None, log, should_stop),
                    self._on_vocabulary_loaded, writes=False)

    def _on_vocabulary_loaded(self, vocab: TagVocabulary):
        self._set_vocabulary(vocab)
        self.log_signal.emit(tr("project.vocab_ready", aliases=len(vocab.aliases),
                                implications=len(vocab.implications), groups=len(vocab.groups)))

    def _apply_trigger(self):
        """Ad avanzata accesa la trigger del progetto riempie i campi Batch; spenta, tornano i valori salvati."""
        trigger = self.project.trigger_word if (self.advanced and self.project) else ""
        settings = load_settings()
        _set_text_silently(self.tab_tag.entry_trigger, trigger or settings.get("trigger_str", ""))
        _set_text_silently(self.tab_caption.entry_prefix, trigger or settings.get("caption_prefix", ""))

    # ------------------------------------------------------------------
    # Operazioni su file
    # ------------------------------------------------------------------
    def _running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_controls(self):
        running = self._running()
        usable = bool(self.base_dir) and not running
        self.btn_check.setEnabled(usable)
        self.btn_analyze.setEnabled(usable and not self.project_error)
        self.analysis.set_add_allowed(usable and not self.project_error)
        self.btn_filter.setEnabled(usable and not self.project_error)
        fixable = sum(1 for issue in self.issues if issue.fixable)
        self.btn_fix.setText(tr("project.fix_run", count=fixable))
        self.btn_fix.setEnabled(usable and fixable > 0)
        strippable = len(self._implied_names())
        self.btn_strip.setText(tr("project.strip_run", count=strippable))
        self.btn_strip.setEnabled(usable and strippable > 0 and self.vocab is not None)
        self.btn_vocab.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        for review_widget in (self.btn_review, self.chk_review_siglip, self.combo_aesthetic):
            review_widget.setEnabled(usable and not self.project_error)
        self.btn_uncertain.setEnabled(usable and not self.project_error)
        self.uncertain.set_apply_allowed(usable and not self.project_error)
        self._caption_controls(usable)
        self._training_controls(usable)
        for widget in (self.combo_type, self.entry_trigger, self.entry_series, self.entry_artist, self.txt_concepts,
                       self.tree_groups):
            widget.setEnabled(bool(self.base_dir) and not running and not self.project_error)

    def _user_text_saved(self) -> bool:
        """Il testo degli editor e di Mass Edit va salvato prima che un'operazione riscriva i .txt."""
        return (self.tab_tag.maybe_save_text() and self.tab_caption.maybe_save_text()
                and self.tab_tag.widget_massedit.maybe_save())

    def _start(self, task: Callable, on_done: Callable[[Any], None], writes: bool):
        self._launch(lambda: ProjectTaskThread(task), on_done, writes)

    def _launch(self, make_worker: Callable[[], Any], on_done: Callable[[Any], None], writes: bool):
        """Avvia il worker creato da `make_worker` (ProjectTaskThread o DatasetReviewThread: stessi segnali)."""
        if self._running() or manager.busy():
            QMessageBox.information(self, tr("common.busy_title"), tr("common.busy_body"))
            return
        if writes and not self._user_text_saved():
            return
        self._lock_batch_tabs(True)
        self.worker = make_worker()
        self.worker.log_signal.connect(self.log_signal)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.finished_signal.connect(lambda result, error, stopped: self._on_done(
            result, error, stopped, on_done, writes))
        manager.register_worker(self.worker)
        self.worker.start()
        self._update_controls()

    def _on_progress(self, text: str, percent: float) -> None:
        # La barra compare al primo avanzamento: le operazioni brevi che non lo segnalano non la mostrano.
        # Il 100% arriva dal caricamento del modello (lungo e senza percentuale): barra in movimento, non piena
        self.lbl_progress.setText(text)
        if percent >= 100:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(int(percent))
        self.progress.show()

    def _on_done(self, result, error: str, stopped: bool, on_done: Callable[[Any], None], writes: bool):
        if self.worker is not None:
            self.worker.wait()
        self.lbl_progress.setText("")
        self.progress.hide()
        self._lock_batch_tabs(False)
        self._update_controls()
        if writes:
            self._reload_batch_views()
        if stopped:
            self.log_signal.emit(tr("project.log_stopped"))
        elif error:
            self.log_signal.emit(f"❌ {error}")
            QMessageBox.warning(self, tr("common.error"), error)
        else:
            on_done(result)

    def _lock_batch_tabs(self, locked: bool):
        """Durante un'operazione niente modifiche ai .txt dalle schede Batch né cambi di dataset."""
        for tab in (self.tab_tag, self.tab_caption):
            tab.set_locked(locked)

    def _stop(self):
        if self._running() and self.worker is not None:
            self.worker.request_stop()

    def _reload_batch_views(self):
        """Gli editor e Mass Edit mostrano il testo appena riscritto (o l'immagine scelta durante il blocco)."""
        for tab in (self.tab_tag, self.tab_caption):
            if tab.base_dir == self.base_dir and tab.list_gallery.currentItem():
                tab._on_gallery_selection_changed()
        if self.tab_tag.btn_mass_edit.isChecked():
            self.tab_tag._reload_mass_edit()

    def _effective_project(self, project: Project) -> Project:
        """Il progetto con i tag dei gruppi (e gli alias); avvisa dei gruppi che il vocabolario non conosce."""
        if self.vocab is not None:
            unknown = unknown_group_refs(project.omit_groups, self.vocab)
            if unknown:
                self.log_signal.emit(tr("project.groups_unknown", refs=", ".join(unknown)))
        return with_group_tags(project, self.vocab)

    def _run_check(self):
        base_dir, vocab = self.base_dir, self.vocab
        project = self._effective_project(self.project or Project())
        if vocab is None:
            self.log_signal.emit(tr("project.vocab_missing"))
        self._start(lambda should_stop, log: (base_dir, [
            issue for folder in (TAGS_DIR, CAPTIONS_DIR)
            for issue in check_folder(base_dir, folder, project, should_stop, vocab)]),
                    self._on_check_done, writes=False)

    def _run_analysis(self):
        base_dir, vocab = self.base_dir, self.vocab
        project = self.project or Project()
        if vocab is None:
            self.log_signal.emit(tr("project.analysis_need_vocab"))
        self._start(lambda should_stop, log: (base_dir, analyze_texts(read_tag_texts(base_dir, should_stop),
                                                                      project, vocab)),
                    self._on_analysis_done, writes=False)

    def _on_analysis_done(self, result):
        base_dir, analysis = result
        if base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo
        self._show_analysis(analysis)

    def _show_analysis(self, analysis: DatasetAnalysis):
        self.analysis.show_analysis(analysis, self.combo_type.currentText(), self.vocab is not None)
        self.log_signal.emit(tr("project.log_analysis", images=analysis.images, tags=len(analysis.stats),
                                contradictions=sum(len(c.minority) for c in analysis.contradictions),
                                isolated=len(analysis.isolated), proposals=len(analysis.proposals)))
        tab = self.analysis.proposals_page if analysis.proposals else self.analysis.consistency
        self.result_tabs.setCurrentWidget(tab)

    def _run_review(self):
        base_dir, vocab = self.base_dir, self.vocab
        lora_type = (self.project or Project()).lora_type
        use_siglip = self.chk_review_siglip.isChecked()
        kind = self.combo_aesthetic.currentData()
        if vocab is None:
            self.log_signal.emit(tr("review.need_vocab"))
        self._launch(lambda: DatasetReviewThread(base_dir, lora_type, vocab, use_siglip, kind),
                     self._on_review_done, writes=False)

    def _on_review_done(self, result: ReviewResult):
        if result.base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo
        self.review.show_review(result)
        flagged = sum(1 for r in result.quality if r.issues)
        self.log_signal.emit(tr("review.log_done", images=len(result.quality), flagged=flagged,
                                repeated=len(result.variety.repeated)))
        for path, error in result.scan.errors + result.aesthetic_errors:
            self.log_signal.emit(tr("project.log_file_error", file=os.path.basename(path), error=error))
        self.result_tabs.setCurrentWidget(self.review.quality_page if flagged else self.review.variety)

    def _run_uncertain(self):
        base_dir = self.base_dir
        tagger = self.tab_tag.combo_model.currentData()
        project = self._effective_project(self.project or Project())
        # Concetti da omettere e trigger word non si verificano: il filtro li toglie o sono voluti
        excluded = tuple(project.omit_concepts) + self._keep()
        self._launch(lambda: UncertainTagsThread(base_dir, tagger, excluded), self._on_uncertain_done, writes=False)

    def _on_uncertain_done(self, result: UncertainResult):
        if result.base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo
        self.uncertain.show_result(result)
        rows = [c for c in result.checks if c.action is not None]
        self.log_signal.emit(tr("uncertain.log_done", count=len(result.checks), proposals=len(rows)))
        for name, error in result.errors:
            self.log_signal.emit(tr("project.log_file_error", file=name, error=error))
        self.result_tabs.setCurrentWidget(self.uncertain.page)

    def _apply_uncertain(self, checks: tuple):
        result = self.uncertain.result
        if result is None or result.base_dir != self.base_dir or self._running():
            return
        edits = plan_edits(checks)
        answer = QMessageBox.question(self, tr("uncertain.box"),
                                      tr("uncertain.apply_confirm", count=len(checks), files=len(edits)),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        base_dir, keep, mtimes = self.base_dir, self._keep(), dict(result.txt_mtimes)
        self._start(lambda should_stop, log: apply_tag_edits(base_dir, edits, keep, should_stop, mtimes),
                    lambda outcome: self._on_uncertain_applied(outcome, checks), writes=True)

    def _on_uncertain_applied(self, result: OperationResult, checks: Tuple[TagCheck, ...]):
        self._log_result("uncertain.log_applied", result)
        failed = {name for name, _error in result.errors}
        written = {c.item.txt for c in checks} - failed
        # I file appena scritti dall'app restano validi per le righe rimaste (i dubbi non ancora scelti)
        mtimes = tag_file_mtimes(self.base_dir, written)
        self.uncertain.drop(tuple(c for c in checks if c.item.txt not in failed), mtimes)

    def _add_proposals(self, tags: tuple):
        """Le proposte spuntate si aggiungono ai concetti scritti (il progetto si salva da solo)."""
        if not self.base_dir or self.project_error or self._running():
            return
        current = parse_concepts(self.txt_concepts.toPlainText())
        known = {normalize_tag(c) for c in current}
        added = [t for t in tags if normalize_tag(t) not in known]
        self.txt_concepts.setPlainText("\n".join(current + tuple(added)))
        self.analysis.drop(tags)
        self.log_signal.emit(tr("project.log_proposals_added", count=len(added)))

    def _on_check_done(self, result):
        base_dir, issues = result
        if base_dir != self.base_dir:
            return   # il dataset è cambiato nel frattempo: i problemi non sono suoi
        self._show_issues(issues)
        self.result_tabs.setCurrentIndex(0)
        self.issues_base = base_dir
        fixable = sum(1 for issue in issues if issue.fixable)
        summary = tr("project.results_summary", count=len(issues), fixable=fixable) if issues \
            else tr("project.results_clean")
        self.lbl_results.setText(summary)
        self.log_signal.emit(f"🔍 {summary}")

    def _show_issues(self, issues: List[Issue]):
        self.issues = list(issues)
        self.table.setRowCount(len(issues))
        for row, issue in enumerate(issues):
            problem = tr(f"check.{issue.code}") + (" 🛠" if issue.fixable else "")
            for col, text in enumerate((issue.folder, issue.name, problem, issue.detail)):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self._update_controls()

    def _run_filter(self):
        form = self._form_project()
        if form.omit_groups and self.vocab is None:
            QMessageBox.information(self, tr("project.filter_box"), tr("project.vocab_needed"))
            return
        project = self._effective_project(form)
        # Si contano i concetti scelti dall'utente, non le loro varianti (alias)
        chosen = len(form.omit_concepts) + (len(group_tags(form.omit_groups, self.vocab)) if self.vocab else 0)
        answer = QMessageBox.question(self, tr("project.filter_box"), tr("project.filter_confirm", count=chosen),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        base_dir = self.base_dir
        self._start(lambda should_stop, log: apply_omit_filter(base_dir, project, should_stop),
                    lambda result: self._log_result("project.log_filtered", result), writes=True)

    def _run_fixes(self):
        by_folder: DefaultDict[str, List[str]] = defaultdict(list)
        for issue in self.issues:
            if issue.fixable and issue.name not in by_folder[issue.folder]:
                by_folder[issue.folder].append(issue.name)
        base_dir = self.issues_base   # i nomi dei file vengono da questo dataset
        if base_dir != self.base_dir:
            return

        vocab, keep = self.vocab, self._keep()

        def task(should_stop, log):
            results = [apply_fixes(base_dir, folder, names, should_stop, vocab, keep)
                       for folder, names in by_folder.items()]
            return OperationResult(sum(r.changed for r in results), [e for r in results for e in r.errors])

        self._start(task, self._on_fixes_done, writes=True)

    def _keep(self) -> tuple:
        """La trigger word non si tocca mai, anche quando coincide con un alias o è implicata da un altro tag."""
        trigger = (self.project or Project()).trigger_word
        return (trigger,) if trigger else ()

    def _implied_names(self) -> List[str]:
        return sorted({issue.name for issue in self.issues if issue.code == "implied_tags"})

    def _run_strip_implied(self):
        names, base_dir, vocab = self._implied_names(), self.issues_base, self.vocab
        if not names or vocab is None or base_dir != self.base_dir:
            return
        answer = QMessageBox.question(self, tr("project.check_box"), tr("project.strip_confirm", count=len(names)),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        keep = self._keep()
        self._start(lambda should_stop, log: apply_strip_implied(base_dir, names, vocab, keep, should_stop),
                    self._on_strip_done, writes=True)

    def _on_strip_done(self, result: OperationResult):
        self._log_result("project.log_stripped", result)
        self._run_check()

    def _on_fixes_done(self, result: OperationResult):
        self._log_result("project.log_fixed", result)
        self._run_check()

    def _log_result(self, key: str, result: OperationResult):
        self.log_signal.emit(tr(key, count=result.changed))
        for name, error in result.errors:
            self.log_signal.emit(tr("project.log_file_error", file=name, error=error))
        if result.errors:
            QMessageBox.warning(self, tr("common.error"), tr("project.errors_body", count=len(result.errors)))
