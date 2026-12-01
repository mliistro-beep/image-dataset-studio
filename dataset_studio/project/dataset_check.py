# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Controllo del dataset (modalità avanzata).

Trova i problemi dei .txt di una cartella target confrontandoli con original_dataset. Solo quelli meccanici
(BOM, tag ripetuti, separatori disordinati) si correggono da soli con fix_text; gli altri li decide l'utente.
Le regole sui tag valgono solo per dataset_tags: in dataset_captions le righe sono frasi. Con il vocabolario
Danbooru si segnalano anche gli alias (correzione meccanica: il nome attuale è univoco) e i tag ridondanti per
implicazione (tolti solo su richiesta, con strip_implied_text: alcuni trainer preferiscono tenerli).
La trigger word non si tocca mai, anche quando coincide con un alias.
"""
import math
import os
from functools import lru_cache
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

from ..config import TAGS_DIR
from ..danbooru.vocab import TagVocabulary, canonical_tag, redundant_tags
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


def _keys(tags: Iterable[str]) -> FrozenSet[str]:
    return frozenset(normalize_tag(t) for t in tags if t.strip())


def _aliased(tags: List[str], vocab: TagVocabulary, keep: FrozenSet[str]) -> List[str]:
    return [f"{t} → {canonical_tag(t, vocab)}" for t in tags
            if normalize_tag(t) not in keep and canonical_tag(t, vocab) != t]


def _implied(tags: List[str], vocab: TagVocabulary, keep: FrozenSet[str]) -> List[str]:
    return [t for t in redundant_tags(tags, vocab) if normalize_tag(t) not in keep]


def _tag_line_issues(line: str, vocab: Optional[TagVocabulary], keep: FrozenSet[str]) -> List[tuple]:
    """(codice, dettaglio, correggibile) per le regole valide solo sulle righe di tag."""
    tags = _split_tags(line)
    found = []
    if "" in tags or line != line.strip():
        found.append(("messy_separators", "", True))
    tags = [t for t in tags if t]
    repeated = _duplicates(tags)
    if repeated:
        found.append(("duplicate_tags", ", ".join(repeated), True))
    if vocab is not None:
        aliased = _aliased(tags, vocab, keep)
        if aliased:
            found.append(("aliased_tags", ", ".join(aliased), True))
        implied = _implied(tags, vocab, keep)
        if implied:
            found.append(("implied_tags", ", ".join(implied), False))
    return found


def _has_trigger(line: str, trigger: str, folder: str) -> bool:
    """Nei tag la trigger è il primo tag; nelle caption può essere seguita da altre parole del prefisso
    ("sks woman, A photo...")."""
    first = normalize_tag(_split_tags(line)[0])
    if folder == TAGS_DIR:
        return first == trigger
    return first == trigger or first.startswith(trigger + " ")


@lru_cache(maxsize=4)
def _concept_keys(concepts: Tuple[str, ...], trigger: str) -> Dict[str, str]:
    """Forma di confronto → concetto, calcolata una volta per controllo (con i tag group i concetti sono migliaia).
    La trigger word non è mai un concetto da omettere (il filtro la protegge): segnalarla non servirebbe."""
    keys: Dict[str, str] = {}
    for concept in concepts:
        key = normalize_tag(concept)
        if key and key != trigger:
            keys.setdefault(key, concept)
    return keys


def _line_issues(line: str, folder: str, project: Project, vocab: Optional[TagVocabulary]) -> List[tuple]:
    found = []
    trigger = normalize_tag(project.trigger_word)
    if trigger and not _has_trigger(line, trigger, folder):
        found.append(("missing_trigger", "", False))
    if estimate_tokens(line) > MAX_CAPTION_TOKENS:
        found.append(("too_long", str(estimate_tokens(line)), False))
    concepts = _concept_keys(tuple(project.omit_concepts), trigger)
    if folder == TAGS_DIR:
        found += _tag_line_issues(line, vocab, _keys((project.trigger_word,)))
        line_keys = dict.fromkeys(normalize_tag(t) for t in _split_tags(line))
        present = [concepts[key] for key in line_keys if key in concepts]
        if present:
            found.append(("omitted_concept_present", ", ".join(present), False))
    else:
        mentioned = mentioned_concepts(line, concepts.values())
        if mentioned:
            found.append(("omitted_concept_mentioned", ", ".join(mentioned), False))
    return found


def check_text(name: str, text: str, folder: str, project: Project,
               vocab: Optional[TagVocabulary] = None) -> List[Issue]:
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
        for code, detail, fixable in _line_issues(line, folder, project, vocab):
            issues.setdefault(code, Issue(folder, name, code, detail, fixable))
    return list(issues.values())


def _uses_spaces(tags: List[str]) -> Optional[bool]:
    """Stile della riga: tag con spazi o con trattini bassi; None se nessun tag lo dice (tutte parole singole)."""
    if any(" " in t for t in tags):
        return True
    if any("_" in t for t in tags):
        return False
    return None


def _fix_tag_line(line: str, vocab: Optional[TagVocabulary], keep: FrozenSet[str]) -> str:
    ending = "\r" if line.endswith("\r") else ""
    kept, seen = [], set()
    tags = _split_tags(line.removesuffix("\r"))
    spaces = _uses_spaces(tags)
    for tag in tags:
        if tag and vocab is not None and normalize_tag(tag) not in keep:
            tag = canonical_tag(tag, vocab, spaces)
        if tag and normalize_tag(tag) not in seen:
            seen.add(normalize_tag(tag))
            kept.append(tag)
    return ", ".join(kept) + ending


def fix_text(text: str, folder: str, vocab: Optional[TagVocabulary] = None, keep: Iterable[str] = ()) -> str:
    """Corregge solo i problemi meccanici (con il vocabolario anche gli alias, tranne i tag in `keep`);
    le righe vuote e l'a capo finale restano."""
    if text.startswith(BOM):
        text = text[len(BOM):]
    if folder != TAGS_DIR:
        return text
    protected = _keys(keep)
    return "\n".join(_fix_tag_line(line, vocab, protected) if line.strip() else line for line in text.split("\n"))


def _strip_implied_line(line: str, vocab: TagVocabulary, keep: FrozenSet[str]) -> str:
    body, ending = (line[:-1], "\r") if line.endswith("\r") else (line, "")
    tags = [t for t in _split_tags(body) if t]
    redundant = {normalize_tag(t) for t in _implied(tags, vocab, keep)}
    if not redundant:
        return line
    return ", ".join(t for t in tags if normalize_tag(t) not in redundant) + ending


def strip_implied_text(text: str, vocab: TagVocabulary, keep: Iterable[str] = ()) -> str:
    """Toglie da ogni riga di tag quelli già implicati da un altro tag della riga (solo su richiesta)."""
    protected = _keys(keep)
    return "\n".join(_strip_implied_line(line, vocab, protected) if line.strip() else line
                     for line in text.split("\n"))


def _read_issues(path: str, name: str, folder: str, project: Project,
                 vocab: Optional[TagVocabulary]) -> List[Issue]:
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return [Issue(folder, name, "unreadable", str(e))]
    return check_text(name, text, folder, project, vocab)


def check_folder(base_dir: str, folder: str, project: Project,
                 should_stop: Callable[[], bool] = lambda: False,
                 vocab: Optional[TagVocabulary] = None) -> List[Issue]:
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
        issues += _read_issues(os.path.join(target_dir, name), name, folder, project, vocab)
    return sorted(issues, key=lambda i: (i.name, i.code))
