# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vista «Caption ↔ tag» (scheda Progetto, fase 5): contraddizioni tra caption e tag e tag nominati solo dalla
caption. Nessuna riga arriva spuntata (misura del 02/12: molti tag estratti sono falsi): spuntare una
contraddizione vuol dire «ha ragione la caption» (i tag in disaccordo si sostituiscono), spuntare un'aggiunta la
scrive nei tag."""
import dataclasses
import html
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from ..config import TAGS_DIR
from ..i18n import tr
from ..project.caption_tags import CaptionResult
from ..project.uncertain_tags import Edits
from .proposal_view import ProposalPage, read_text, tags_html


@dataclass(frozen=True)
class CaptionRow:
    image: str
    txt: str
    kind: str                         # "contradiction" o "add"
    from_caption: Tuple[str, ...]
    from_tags: Tuple[str, ...]        # vuoto per "add"


def caption_rows(result: CaptionResult) -> List[CaptionRow]:
    """Prima le contraddizioni, poi le aggiunte; dentro ogni gruppo per file."""
    rows = []
    for check in result.checks:
        for from_caption, from_tags in check.comparison.contradictions:
            rows.append(CaptionRow(check.image, check.txt, "contradiction", from_caption, from_tags))
        rows += [CaptionRow(check.image, check.txt, "add", (tag,), ()) for tag in check.comparison.missing]
    return sorted(rows, key=lambda r: (r.kind != "contradiction", r.txt, r.from_caption))


def plan_caption_edits(rows: Iterable[CaptionRow]) -> Edits:
    """Le modifiche per file delle righe spuntate: aggiunte, e per le contraddizioni i tag della caption al
    posto di quelli scritti."""
    adds: Dict[str, List[str]] = {}
    removes: Dict[str, List[str]] = {}
    for row in rows:
        adds.setdefault(row.txt, []).extend(row.from_caption)
        removes.setdefault(row.txt, []).extend(row.from_tags if row.kind == "contradiction" else ())
    return {txt: (tuple(dict.fromkeys(adds[txt])), tuple(dict.fromkeys(removes[txt]))) for txt in adds}


def summary_text(result: CaptionResult) -> str:
    rows = caption_rows(result)
    return tr("captions.summary", images=len(result.checks), without=result.without_caption,
              contradictions=sum(1 for r in rows if r.kind == "contradiction"),
              add=sum(1 for r in rows if r.kind == "add"))


def _spaced(tags: Iterable[str]) -> str:
    return ", ".join(t.replace("_", " ") for t in tags)


class CaptionTabs(ProposalPage):
    """La pagina «Caption ↔ tag»."""

    def __init__(self, parent=None):
        super().__init__([tr("captions.col_kind"), tr("captions.col_caption"), tr("captions.col_tags")],
                         tr("captions.tab"), parent)
        self.result: Optional[CaptionResult] = None

    def empty_text(self) -> str:
        return tr("captions.none")

    def row_values(self, row: CaptionRow) -> Tuple[str, ...]:
        return (tr(f"captions.kind_{row.kind}"), _spaced(row.from_caption), _spaced(row.from_tags) or "—")

    def row_image(self, row: CaptionRow) -> str:
        return row.image

    def row_tag(self, row: CaptionRow) -> str:
        return row.from_caption[0] if row.kind == "add" else tr("captions.kind_contradiction")

    def preview_html(self, row: CaptionRow) -> str:
        check = next((c for c in (self.result.checks if self.result else ()) if c.txt == row.txt), None)
        caption = html.escape(check.caption.strip()).replace("\n", "<br>") if check else ""
        base_dir = self.result.base_dir if self.result else ""
        tags = read_text(os.path.join(base_dir, TAGS_DIR, row.txt))
        return tr("captions.preview", caption=caption or "—",
                  tags=tags_html(tags, row.from_tags) or "—")

    def clear(self) -> None:
        self.show_result(None)

    def show_result(self, result: Optional[CaptionResult]) -> None:
        self.result = result
        self.set_rows(caption_rows(result) if result else [], summary_text(result) if result else None)

    def drop(self, applied: Tuple[CaptionRow, ...], txt_mtimes: Mapping[str, int]) -> None:
        """Toglie dall'elenco le righe applicate; le altre tengono la spunta scelta."""
        if self.result is None:
            return
        states = self.states()
        added = {(row.txt, row.from_caption[0]) for row in applied if row.kind == "add"}
        resolved = {(row.txt, row.from_caption, row.from_tags) for row in applied if row.kind == "contradiction"}
        checks = tuple(dataclasses.replace(c, comparison=dataclasses.replace(
            c.comparison,
            missing=tuple(t for t in c.comparison.missing if (c.txt, t) not in added),
            contradictions=tuple(pair for pair in c.comparison.contradictions if (c.txt, *pair) not in resolved)))
            for c in self.result.checks)
        self.result = dataclasses.replace(self.result, checks=checks,
                                          txt_mtimes={**self.result.txt_mtimes, **txt_mtimes})
        self.set_rows(caption_rows(self.result), summary_text(self.result), states)
