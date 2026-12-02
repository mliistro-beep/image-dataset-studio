# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vista dei tag incerti (scheda Progetto, fase 4c): una riga per ogni modifica proposta, con miniatura e spunta.

Le proposte nette (JoyCaption sicuro) arrivano spuntate, i dubbi no. Le righe senza modifica (tag scritto e
confermato, o non scritto e scartato) non si mostrano: le conta il riepilogo.
"""
import os
from typing import List, Mapping, Optional, Tuple

from ..config import TAGS_DIR
from ..i18n import tr
from ..project.uncertain_tags import TagCheck, UncertainResult
from .proposal_view import ProposalPage, read_text, tags_html


def proposal_rows(checks: Tuple[TagCheck, ...]) -> List[TagCheck]:
    """Prima le proposte nette, poi i dubbi; dentro ogni gruppo per file."""
    shown = [c for c in checks if c.action is not None]
    return sorted(shown, key=lambda c: (not c.preselected, c.item.txt, c.item.tag))


def summary_text(result: UncertainResult) -> str:
    rows = proposal_rows(result.checks)
    return tr("uncertain.summary", count=len(result.checks), images=result.images,
              add=sum(1 for c in rows if c.action == "add"), remove=sum(1 for c in rows if c.action == "remove"),
              doubt=sum(1 for c in rows if not c.preselected), unchanged=len(result.checks) - len(rows))


class UncertainTabs(ProposalPage):
    """La pagina «Tag incerti»."""

    def __init__(self, parent=None):
        super().__init__([tr("project.col_tag"), tr("uncertain.col_wd14"), tr("uncertain.col_verdict"),
                          tr("uncertain.col_action")], tr("uncertain.tab"), parent)
        self.result: Optional[UncertainResult] = None

    def empty_text(self) -> str:
        return tr("uncertain.none")

    def row_values(self, row: TagCheck) -> Tuple[str, ...]:
        return (row.item.tag, f"{row.item.prob:.2f}",
                tr(f"uncertain.verdict_{row.verdict}", margin=f"{row.margin:+.1f}"),
                tr(f"uncertain.action_{row.action}"))

    def row_image(self, row: TagCheck) -> str:
        return row.item.image

    def row_tag(self, row: TagCheck) -> str:
        return row.item.tag

    def row_preselected(self, row: TagCheck) -> bool:
        return row.preselected

    def preview_html(self, row: TagCheck) -> str:
        base_dir = self.result.base_dir if self.result else ""
        text = read_text(os.path.join(base_dir, TAGS_DIR, row.item.txt))
        return tr("proposals.preview_tags", tags=tags_html(text, [row.item.tag]) or "—")

    def clear(self) -> None:
        self.show_result(None)

    def show_result(self, result: Optional[UncertainResult]) -> None:
        self.result = result
        self.set_rows(proposal_rows(result.checks) if result else [], summary_text(result) if result else None)

    def drop(self, applied: Tuple[TagCheck, ...], txt_mtimes: Mapping[str, int]) -> None:
        """Le modifiche applicate escono dall'elenco; le altre righe tengono la spunta scelta dall'utente.
        `txt_mtimes`: i file appena scritti dall'app, che restano validi per le righe rimaste."""
        if self.result is None:
            return
        states = self.states()
        result = self.result
        self.result = UncertainResult(result.base_dir, result.images,
                                      tuple(c for c in result.checks if c not in applied), result.errors,
                                      {**result.txt_mtimes, **txt_mtimes})
        self.set_rows(proposal_rows(self.result.checks), summary_text(self.result), states)
