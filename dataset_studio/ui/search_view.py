# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vista «Ricerca» (scheda Progetto, fase 6): le immagini più somiglianti a una frase, con l'anteprima grande e i
loro tag. Solo da guardare: nessuna spunta né Applica."""
import html
import os
from typing import Optional, Tuple

from ..config import CAPTIONS_DIR, TAGS_DIR
from ..dataset.layout import txt_name
from ..i18n import tr
from ..project.text_search import SearchHit, SearchResult
from .proposal_view import ProposalPage, read_text, tags_html


class SearchTabs(ProposalPage):
    """La pagina «Ricerca»."""

    def __init__(self, parent=None):
        super().__init__([tr("search.col_rank"), tr("search.col_score")], tr("search.tab"), parent)
        self.hide_actions()
        self.result: Optional[SearchResult] = None

    def empty_text(self) -> str:
        return tr("search.none")

    def row_values(self, row: SearchHit) -> Tuple[str, ...]:
        return (str(row.rank), f"{row.score:.3f}")

    def row_image(self, row: SearchHit) -> str:
        return row.path

    def row_tag(self, row: SearchHit) -> str:
        return ""

    def row_checkable(self, row: SearchHit) -> bool:
        return False

    def preview_html(self, row: SearchHit) -> str:
        base_dir = self.result.base_dir if self.result else ""
        txt = txt_name(os.path.basename(row.path))
        tags = tags_html(read_text(os.path.join(base_dir, TAGS_DIR, txt)), ())
        caption = html.escape(read_text(os.path.join(base_dir, CAPTIONS_DIR, txt)).strip()).replace("\n", "<br>")
        return tr("captions.preview", caption=caption or "—", tags=tags or "—")

    def clear(self) -> None:
        self.show_result(None)

    def show_result(self, result: Optional[SearchResult]) -> None:
        self.result = result
        summary = tr("search.summary", query=html.escape(result.query), images=result.images,
                     shown=len(result.hits)) if result else None
        self.set_rows(result.hits if result else [], summary)
