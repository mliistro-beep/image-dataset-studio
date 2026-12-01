# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Analisi di coerenza dei tag di un dataset (modalità avanzata): frequenze, tag isolati, contraddizioni.

Si leggono i .txt di dataset_tags col testo completo (quello prima del filtro, dal database): i tag omessi
contano, perché l'analisi serve proprio a decidere cosa omettere. Un tag conta una volta per immagine anche se
compare in più righe.
"""
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Tuple

from ..config import PROJECT_DB_FILE, TAGS_DIR
from ..danbooru.vocab import TagVocabulary, group_tags, redundant_tags
from .omit_filter import BOM, normalize_tag, resolve_full_text
from .store import CaptionStore

# Sotto questa dimensione un tag in una sola immagine è normale
ISOLATED_MIN_IMAGES = 10
# Un valore domina una sezione a valore unico quando è in almeno questa quota di immagini
DOMINANT_SHARE = 0.6
# Sezioni in cui un'immagine ha di solito un solo valore. La pelle no: "tanlines" convive con "dark_skin"
SINGLE_VALUE_SECTIONS = (
    "hair_color/Specific colors",
    "eyes_tags/Individual colors of the iris",
    "hair_styles/Length and volume",
)


@dataclass(frozen=True)
class TagStat:
    tag: str                    # come è scritto la prima volta
    count: int                  # immagini in cui compare
    files: Tuple[str, ...]


@dataclass(frozen=True)
class Contradiction:
    section: str                # riferimento della sezione (vocab.group_ref)
    dominant: str
    dominant_count: int
    minority: Tuple[Tuple[str, Tuple[str, ...]], ...]   # (tag, file in cui compare)


def _image_tags(text: str) -> Dict[str, str]:
    """Forma di confronto → forma scritta, per tutte le righe di un .txt."""
    tags: Dict[str, str] = {}
    for line in text.split("\n"):
        for tag in line.split(","):
            tag = tag.replace(BOM, "").strip()
            if tag:
                tags.setdefault(normalize_tag(tag), tag)
    return tags


def tag_stats(files: Mapping[str, str]) -> Tuple[TagStat, ...]:
    """Frequenza di ogni tag, dal più frequente; a pari frequenza in ordine alfabetico."""
    written: Dict[str, str] = {}
    where: Dict[str, List[str]] = {}
    for name in sorted(files):
        for key, tag in _image_tags(files[name]).items():
            written.setdefault(key, tag)
            where.setdefault(key, []).append(name)
    stats = [TagStat(written[key], len(names), tuple(names)) for key, names in where.items()]
    return tuple(sorted(stats, key=lambda s: (-s.count, normalize_tag(s.tag))))


def count_images(files: Mapping[str, str]) -> int:
    """Immagini con almeno un tag: un .txt vuoto, con solo un BOM o solo virgole non conta."""
    return sum(1 for text in files.values() if _image_tags(text))


def isolated_tags(stats: Tuple[TagStat, ...], images: int) -> Tuple[TagStat, ...]:
    """Tag presenti in una sola immagine: spesso un errore del tagger o un dettaglio da togliere."""
    if images < ISOLATED_MIN_IMAGES:
        return ()
    return tuple(s for s in stats if s.count == 1)


def _related(a: str, b: str, vocab: TagVocabulary) -> bool:
    """Due tag legati da un'implicazione (very_long_hair → long_hair) non si contraddicono."""
    return bool(redundant_tags([a, b], vocab))


def find_contradictions(stats: Tuple[TagStat, ...], images: int,
                        vocab: TagVocabulary) -> Tuple[Contradiction, ...]:
    """Nelle sezioni a valore unico: un valore domina e pochi file ne hanno un altro (es. occhi blu in 78
    immagini, verdi in 2). L'immagine in minoranza può essere giusta: si segnala, non si corregge."""
    by_key = {normalize_tag(s.tag): s for s in stats}
    found = []
    for section in SINGLE_VALUE_SECTIONS:
        keys = dict.fromkeys(normalize_tag(t) for t in group_tags((section,), vocab))
        present = [by_key[k] for k in keys if k in by_key]
        if len(present) < 2:
            continue
        dominant = max(present, key=lambda s: s.count)
        if dominant.count < DOMINANT_SHARE * images:
            continue
        minority = tuple((s.tag, s.files) for s in present
                         if s is not dominant and not _related(s.tag, dominant.tag, vocab))
        if minority:
            found.append(Contradiction(section, dominant.tag, dominant.count, minority))
    return tuple(found)


def read_tag_texts(base_dir: str, should_stop: Callable[[], bool]) -> Dict[str, str]:
    """Testo completo di ogni .txt di dataset_tags (col database, se il filtro lo ha riscritto).
    I file illeggibili si saltano: li segnala già il controllo del dataset. InterruptedError se fermato."""
    folder = os.path.join(base_dir, TAGS_DIR)
    if not os.path.isdir(folder):
        return {}
    # Solo lettura: un dataset mai filtrato non ha il database, e l'analisi non deve crearlo
    store = CaptionStore(base_dir, readonly=True) if os.path.exists(os.path.join(base_dir, PROJECT_DB_FILE)) \
        else None
    texts: Dict[str, str] = {}
    try:
        for name in sorted(f for f in os.listdir(folder) if f.lower().endswith(".txt")):
            if should_stop():
                raise InterruptedError
            try:
                with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
                    disk = f.read()
            except (OSError, UnicodeDecodeError):
                continue
            texts[name] = resolve_full_text(disk, store.get(TAGS_DIR, name) if store else None)
    finally:
        if store is not None:
            store.close()
    return texts
