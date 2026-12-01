# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Filtro dei concetti da omettere (modalità avanzata).

Toglie i tag interi dalle righe di tag (dataset_tags). Le caption in linguaggio naturale non si toccano: togliere
parole da una frase la rende sgrammaticata, quindi il controllo del dataset si limita a segnalarle.
"""
import re
from typing import Iterable, List, Optional, Tuple

from .store import CaptionRecord

BOM = "﻿"


def normalize_tag(tag: str) -> str:
    """Forma di confronto: "Blue_Eyes " e "blue eyes" sono lo stesso tag (anche con un BOM davanti)."""
    return " ".join(tag.replace(BOM, "").replace("_", " ").split()).casefold()


def _split_line_ending(line: str) -> Tuple[str, str]:
    """Separa un "\\r" finale (file Windows), così la riga riscritta conserva il suo a capo."""
    return (line[:-1], "\r") if line.endswith("\r") else (line, "")


def _filter_line(line: str, omit: frozenset, keep: frozenset) -> str:
    body, ending = _split_line_ending(line)
    tags = [t.strip() for t in body.split(",")]
    kept = [t for t in tags if t and (normalize_tag(t) in keep or normalize_tag(t) not in omit)]
    if len(kept) == len([t for t in tags if t]):
        return line   # nulla da togliere: la riga resta identica, spazi compresi
    return ", ".join(kept) + ending


def filter_tags_text(text: str, concepts: Iterable[str], keep: Iterable[str] = ()) -> str:
    """Toglie da ogni riga i tag uguali a un concetto; i tag in `keep` (la trigger word) restano sempre.
    Un BOM iniziale resta dov'è (lo toglie il controllo del dataset, se l'utente vuole)."""
    omit = frozenset(normalize_tag(c) for c in concepts if c.strip())
    if not omit:
        return text
    protected = frozenset(normalize_tag(k) for k in keep if k.strip())
    bom = BOM if text.startswith(BOM) else ""
    lines = text[len(bom):].split("\n")
    return bom + "\n".join(_filter_line(line, omit, protected) if line.strip() else line for line in lines)


def _tags(line: str) -> List[str]:
    return [t.strip() for t in _split_line_ending(line)[0].split(",") if t.strip()]


def _merge_line(disk_line: str, full_line: str, written_line: str) -> str:
    """Riga modificata dall'utente: valgono le sue modifiche, più i tag che il filtro aveva tolto."""
    written = {normalize_tag(t) for t in _tags(written_line)}
    present = {normalize_tag(t) for t in _tags(disk_line)}
    omitted = [t for t in _tags(full_line) if normalize_tag(t) not in written and normalize_tag(t) not in present]
    if not omitted:
        return disk_line
    body, ending = _split_line_ending(disk_line)
    return ", ".join(_tags(body) + omitted) + ending


def resolve_full_text(disk_text: str, record: Optional[CaptionRecord]) -> str:
    """Testo completo da filtrare.

    - sul disco c'è il filtrato scritto (o il precedente, dopo un crash a metà): vale il completo del database;
    - il .txt è stato cambiato (editor, Append, Mass Edit): valgono le modifiche, e i tag omessi dal filtro si
      riaggiungono riga per riga, così togliere un concetto dall'elenco li fa ancora tornare;
    - righe in numero diverso (nuova elaborazione, testo riscritto): vale il testo del disco.
    """
    if record is None:
        return disk_text
    if disk_text in (record.written_text, record.previous_text):
        return record.full_text
    disk_lines, full_lines = disk_text.split("\n"), record.full_text.split("\n")
    written_lines = record.written_text.split("\n")
    if not len(disk_lines) == len(full_lines) == len(written_lines):
        return disk_text
    rows = zip(disk_lines, full_lines, written_lines, strict=True)
    return "\n".join(_merge_line(d, f, w) if d.strip() else d for d, f, w in rows)


def mentioned_concepts(text: str, concepts: Iterable[str]) -> Tuple[str, ...]:
    """Concetti nominati come parole intere in un testo libero (per segnalarli, non per toglierli)."""
    haystack = normalize_tag(text)
    found = []
    for concept in concepts:
        needle = normalize_tag(concept)
        # La ricerca semplice scarta subito quasi tutti i concetti (con i tag group sono migliaia)
        if needle and needle in haystack and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack):
            found.append(concept)
    return tuple(found)
