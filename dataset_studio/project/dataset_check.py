# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Controllo del dataset (modalità avanzata).

Trova i problemi dei .txt di una cartella target confrontandoli con original_dataset. Solo quelli meccanici
(BOM, tag ripetuti, separatori disordinati) si correggono da soli con fix_text; gli altri li decide l'utente.
Le regole sui tag valgono solo per dataset_tags: in dataset_captions le righe sono frasi.
"""
import math
import os
from dataclasses import dataclass
from typing import Callable, List

from ..config import TAGS_DIR
from ..dataset.layout import list_images, paths_for, txt_name
from .omit_filter import mentioned_concepts, normalize_tag
from .project_file import Project

BOM = "﻿"
# Stima prudente: i text encoder tagliano oltre questa lunghezza. Il limite reale dipende dal modello
# (da verificare sulla scheda di Anima quando arriveranno i profili di formato).
MAX_CAPTION_TOKENS = 512
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Issue:
    folder: str
    name: str
    code: str
    detail: str = ""
    fixable: bool = False


def estimate_tokens(line: str) -> int:
    """Stima senza tokenizer: il massimo tra parole e caratteri/4 (le parole rare valgono più token)."""
    return max(len(line.split()), math.ceil(len(line) / _CHARS_PER_TOKEN))


def _split_tags(line: str) -> List[str]:
    return [t.strip() for t in line.split(",")]


def _duplicates(tags: List[str]) -> List[str]:
    seen, repeated = set(), []
    for tag in tags:
        key = normalize_tag(tag)
        if key in seen and tag not in repeated:
            repeated.append(tag)
        seen.add(key)
    return repeated


def _tag_line_issues(line: str) -> List[tuple]:
    """(codice, dettaglio, correggibile) per le regole valide solo sulle righe di tag."""
    tags = _split_tags(line)
    found = []
    if "" in tags or line != line.strip():
        found.append(("messy_separators", "", True))
    repeated = _duplicates([t for t in tags if t])
    if repeated:
        found.append(("duplicate_tags", ", ".join(repeated), True))
    return found


def _has_trigger(line: str, trigger: str, folder: str) -> bool:
    """Nei tag la trigger è il primo tag; nelle caption può essere seguita da altre parole del prefisso
    ("sks woman, A photo...")."""
    first = normalize_tag(_split_tags(line)[0])
    if folder == TAGS_DIR:
        return first == trigger
    return first == trigger or first.startswith(trigger + " ")


def _line_issues(line: str, folder: str, project: Project) -> List[tuple]:
    found = []
    trigger = normalize_tag(project.trigger_word)
    if trigger and not _has_trigger(line, trigger, folder):
        found.append(("missing_trigger", "", False))
    if estimate_tokens(line) > MAX_CAPTION_TOKENS:
        found.append(("too_long", str(estimate_tokens(line)), False))
    if folder == TAGS_DIR:
        found += _tag_line_issues(line)
        present = [c for c in project.omit_concepts
                   if normalize_tag(c) in {normalize_tag(t) for t in _split_tags(line)}]
        if present:
            found.append(("omitted_concept_present", ", ".join(present), False))
    else:
        mentioned = mentioned_concepts(line, project.omit_concepts)
        if mentioned:
            found.append(("omitted_concept_mentioned", ", ".join(mentioned), False))
    return found


def check_text(name: str, text: str, folder: str, project: Project) -> List[Issue]:
    """Problemi di un .txt già letto; ogni codice compare una volta per file."""
    issues = {}
    if text.startswith(BOM):
        issues["bom"] = Issue(folder, name, "bom", fixable=True)
        text = text[len(BOM):]
    # Il "\r" dei file Windows è un a capo, non uno spazio di troppo
    lines = [line.removesuffix("\r") for line in text.split("\n") if line.strip()]
    if not lines:
        return [Issue(folder, name, "empty_txt")]
    for line in lines:
        for code, detail, fixable in _line_issues(line, folder, project):
            issues.setdefault(code, Issue(folder, name, code, detail, fixable))
    return list(issues.values())


def _fix_tag_line(line: str) -> str:
    ending = "\r" if line.endswith("\r") else ""
    kept, seen = [], set()
    for tag in _split_tags(line.removesuffix("\r")):
        if tag and normalize_tag(tag) not in seen:
            seen.add(normalize_tag(tag))
            kept.append(tag)
    return ", ".join(kept) + ending


def fix_text(text: str, folder: str) -> str:
    """Corregge solo i problemi meccanici; le righe vuote e l'a capo finale restano."""
    if text.startswith(BOM):
        text = text[len(BOM):]
    if folder != TAGS_DIR:
        return text
    return "\n".join(_fix_tag_line(line) if line.strip() else line for line in text.split("\n"))


def _read_issues(path: str, name: str, folder: str, project: Project) -> List[Issue]:
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return [Issue(folder, name, "unreadable", str(e))]
    return check_text(name, text, folder, project)


def check_folder(base_dir: str, folder: str, project: Project,
                 should_stop: Callable[[], bool] = lambda: False) -> List[Issue]:
    """Controlla la cartella target `folder` (dataset_tags o dataset_captions) rispetto a original_dataset.
    Una cartella non ancora creata non si controlla: chi usa solo i tag non deve vedere ogni immagine segnalata."""
    original_dir = paths_for(base_dir)[0]
    target_dir = os.path.join(base_dir, folder)
    if not os.path.isdir(target_dir):
        return []
    images = list_images(original_dir)
    expected = {txt_name(image) for image in images}
    texts = sorted(f for f in os.listdir(target_dir) if f.lower().endswith(".txt"))
    present = set(texts)
    issues = [Issue(folder, image, "missing_txt") for image in images if txt_name(image) not in present]
    for name in texts:
        if should_stop():
            raise InterruptedError
        if name not in expected:
            issues.append(Issue(folder, name, "orphan_txt"))
        issues += _read_issues(os.path.join(target_dir, name), name, folder, project)
    return sorted(issues, key=lambda i: (i.name, i.code))
