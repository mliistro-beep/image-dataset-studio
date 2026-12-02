# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Anteprima grande dell'immagine della riga scelta, con il testo dei suoi .txt sotto: le miniature delle tabelle
(64 px) non bastavano per decidere se un tag proposto è giusto (segnalato dall'utente il 02/12)."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from ..i18n import tr
from .widgets import ThumbnailLoader, ZoomableImageView

PREVIEW_SIZE = 1024   # lato massimo decodificato: basta per uno schermo grande, resta veloce anche per foto da 24 MP


class ImagePreviewPane(QWidget):
    """Immagine (zoom con Ctrl+rotellina, doppio clic per adattarla) e un testo in HTML sotto."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view = ZoomableImageView()
        self.lbl_text = QLabel()
        self.lbl_text.setWordWrap(True)
        self.lbl_text.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # Immagine e testo si dividono lo spazio: il testo lungo di una caption non schiaccia l'immagine
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.view)
        splitter.addWidget(self.lbl_text)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)
        self.path = ""
        self.shown_path = ""   # l'immagine davvero mostrata ("" durante il caricamento)
        self.loader = ThumbnailLoader(PREVIEW_SIZE, self)
        self.loader.loaded.connect(self._on_loaded)
        self.clear()

    def clear(self) -> None:
        self.path = self.shown_path = ""
        self.view.setText(tr("preview.none"))
        self.lbl_text.setText("")

    def show_image(self, path: str, html: str) -> None:
        self.lbl_text.setText(html)
        if path == self.path:
            return
        self.path, self.shown_path = path, ""
        self.view.setText(tr("preview.loading"))
        self.loader.load([(path, path)])

    def _on_loaded(self, key: str, image: QImage) -> None:
        if key == self.path:   # nel frattempo può essere stata scelta un'altra riga
            self.view.setPixmap(QPixmap.fromImage(image))
            self.shown_path = key
