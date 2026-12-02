# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Viste dell'analisi di varietà e qualità (scheda Progetto, fase 4b): schede Varietà e Qualità.

Solo elenchi: nessuna azione sulle immagini (scelta del 02/12). Le miniature si caricano fuori dal thread
della GUI con ThumbnailLoader; il QPixmap nasce qui, nel thread della GUI.
"""
import os
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QSize
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from ..i18n import tr
from ..project.dataset_review import ReviewResult
from ..project.quality import ImageReport
from ..project.variety import VarietyReport
from .analysis_view import fill_table, files_text, make_table
from .widgets import ThumbnailLoader

THUMB_SIZE = 64


def _section_title(ref: str) -> str:
    """"image_composition/View Angle" → "View Angle"; un gruppo intero ("backgrounds") → "Backgrounds"."""
    return ref.split("/", 1)[1] if "/" in ref else ref.replace("_", " ").capitalize()


def variety_rows(variety: VarietyReport) -> List[Tuple[str, ...]]:
    rows: List[Tuple[str, ...]] = []
    if variety.single_subject:
        rows.append((tr("review.kind_single_subject"),
                     tr("review.single_subject_detail", value=f"{variety.mean_similarity:.2f}"), ""))
    for group in variety.repeated:
        names = [os.path.basename(m.path) for m in group.members]
        rows.append((tr(f"review.kind_repeated_{group.kind}"),
                     tr("review.repeated_detail", count=len(names), keep=os.path.basename(group.keep)),
                     files_text(names)))
    for section in variety.sections:
        title = _section_title(section.ref)
        if section.dominant and variety.images:
            count = dict(section.counts)[section.dominant]
            rows.append((tr("review.kind_dominant"), tr("review.dominant_detail", section=title,
                         tag=section.dominant, share=f"{100 * count / variety.images:.0f}"), ""))
        if section.missing:
            rows.append((tr("review.kind_missing"), tr("review.missing_detail", section=title,
                                                       tags=", ".join(section.missing)), ""))
        if section.counts:
            rows.append((tr("review.kind_distribution"),
                         f"{title}: " + ", ".join(f"{tag} {count}" for tag, count in section.counts), ""))
    if variety.mean_similarity is not None and not variety.single_subject:
        rows.append((tr("review.kind_similarity"), f"{variety.mean_similarity:.2f}", ""))
    return rows


def _issues_text(report: ImageReport) -> str:
    return "; ".join(tr(f"review.issue_{issue.code}", detail=issue.detail) for issue in report.issues)


def _aesthetic_text(report: ImageReport) -> str:
    if report.aesthetic is None:
        return ""
    return f"{report.aesthetic:.2f}" + (f" ({report.aesthetic_label})" if report.aesthetic_label else "")


class ReviewTabs(QWidget):
    """Contiene le due viste; `install` le aggiunge a un QTabWidget esistente."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.variety = make_table([tr("project.col_kind"), tr("review.col_detail"), tr("project.col_file")], 2)
        self.quality_page = QWidget()
        layout = QVBoxLayout(self.quality_page)
        layout.setContentsMargins(0, 4, 0, 0)
        self.lbl_quality = QLabel(tr("review.none"))
        self.lbl_quality.setWordWrap(True)
        layout.addWidget(self.lbl_quality)
        self.quality = make_table([tr("project.col_file"), tr("review.col_resolution"), tr("review.col_sharpness"),
                               tr("review.col_jpeg"), tr("review.col_aesthetic"), tr("review.col_problems")], 5)
        self.quality.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.quality.verticalHeader().setDefaultSectionSize(THUMB_SIZE + 4)
        layout.addWidget(self.quality)
        self.rows_by_path: Dict[str, int] = {}
        self.thumbs = ThumbnailLoader(THUMB_SIZE, self)
        self.thumbs.loaded.connect(self._on_thumbnail)

    def install(self, tabs: QTabWidget) -> None:
        tabs.addTab(self.variety, tr("review.tab_variety"))
        tabs.addTab(self.quality_page, tr("review.tab_quality"))

    def clear(self) -> None:
        self.show_review(None)

    def show_review(self, result: Optional[ReviewResult]) -> None:
        fill_table(self.variety, variety_rows(result.variety) if result else [])
        flagged = [r for r in result.quality if r.issues] if result else []
        fill_table(self.quality, [self._quality_row(r) for r in flagged])
        self.rows_by_path = {r.image.path: row for row, r in enumerate(flagged)}
        self.thumbs.load((path, path) for path in self.rows_by_path)
        if result is None:
            self.lbl_quality.setText(tr("review.none"))
            return
        text = tr("review.quality_summary", flagged=len(flagged), total=len(result.quality))
        scores = [r.aesthetic for r in result.quality if r.aesthetic is not None]
        if scores:
            text += " " + tr("review.aesthetic_mean", value=f"{sum(scores) / len(scores):.2f}")
        self.lbl_quality.setText(text)

    @staticmethod
    def _quality_row(report: ImageReport) -> Tuple[str, ...]:
        q = report.image.quality
        return (os.path.basename(report.image.path), f"{q.width}×{q.height}", f"{q.sharpness:.0f}",
                "" if q.jpeg_quality is None else str(q.jpeg_quality), _aesthetic_text(report),
                _issues_text(report))

    def _on_thumbnail(self, key: str, image: QImage) -> None:
        row = self.rows_by_path.get(key)
        item = self.quality.item(row, 0) if row is not None else None
        if item is not None:
            item.setIcon(QIcon(QPixmap.fromImage(image)))
            item.setToolTip(key)
