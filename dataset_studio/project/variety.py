# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Varietà del dataset (modalità avanzata, fase 4b): scatti ripetuti, inquadrature e sfondi sovrarappresentati,
stile legato a un solo soggetto. Solo avvisi: il dataset non si modifica.
"""
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from ..danbooru.vocab import TagVocabulary, group_tags
from .consistency import count_images, tag_stats
from .duplicates import DuplicateGroup, ScannedImage
from .omit_filter import normalize_tag

DOMINANT_SHARE = 0.7
# Similarità media tra gli embedding SigLIP 2 oltre la quale uno stile sembra legato a un solo soggetto. Misure
# del 02/12 su 7 dataset reali di una sola persona (40 foto ciascuno): da 0,75 a 0,84; un misto di 7 persone
# diverse arriva già a 0,74, perché SigLIP vede soprattutto il genere di foto. Con 0,80 nessun falso allarme sul
# misto: l'avviso scatta solo sui dataset molto omogenei, e l'avviso dai tag (fase 3) resta il più affidabile
SINGLE_SUBJECT_SIMILARITY = 0.80
FRAMING_REF = "image_composition/Framing the body"
COMPOSITION_REFS = (FRAMING_REF, "image_composition/View Angle", "backgrounds")
# Inquadrature che servono a una LoRA di soggetto: senza, il modello non sa disegnarlo in quel taglio
EXPECTED_FRAMINGS = ("portrait", "upper_body", "cowboy_shot", "full_body")
_SUBJECT_TYPES = ("character", "person")


@dataclass(frozen=True)
class SectionShare:
    ref: str                               # sezione o gruppo del vocabolario
    counts: Tuple[Tuple[str, int], ...]    # tag presenti → immagini, dal più frequente
    dominant: Optional[str]                # tag in almeno il 70% delle immagini
    missing: Tuple[str, ...]               # inquadrature attese assenti (solo personaggio e persona)


@dataclass(frozen=True)
class VarietyReport:
    images: int                            # immagini con tag
    repeated: Tuple[DuplicateGroup, ...]
    sections: Tuple[SectionShare, ...]
    mean_similarity: Optional[float]       # None senza embedding
    single_subject: bool                   # solo per lo stile


def composition_shares(texts: Mapping[str, str], vocab: Optional[TagVocabulary],
                       lora_type: str) -> Tuple[SectionShare, ...]:
    """Distribuzione di inquadrature, angolazioni e sfondi nei .txt (`texts`: nome → testo completo)."""
    if vocab is None:
        return ()
    images = count_images(texts)
    by_key = {normalize_tag(s.tag): s for s in tag_stats(texts)}
    sections = []
    for ref in COMPOSITION_REFS:
        keys = dict.fromkeys(normalize_tag(t) for t in group_tags((ref,), vocab))
        present = sorted((by_key[k] for k in keys if k in by_key), key=lambda s: -s.count)
        counts = tuple((s.tag, s.count) for s in present)
        dominant = counts[0][0] if counts and images and counts[0][1] >= DOMINANT_SHARE * images else None
        missing: Tuple[str, ...] = ()
        if ref == FRAMING_REF and lora_type in _SUBJECT_TYPES and images:
            missing = tuple(t for t in EXPECTED_FRAMINGS if normalize_tag(t) not in by_key)
        sections.append(SectionShare(ref, counts, dominant, missing))
    return tuple(sections)


def mean_similarity(vectors: Optional[np.ndarray]) -> Optional[float]:
    """Media della similarità coseno tra tutte le coppie di vettori normalizzati, in O(n): la somma dei
    prodotti scalari di tutte le coppie è |Σv|² meno la diagonale."""
    if vectors is None or len(vectors) < 2:
        return None
    v = np.asarray(vectors, dtype=np.float64)
    n = len(v)
    total = float(np.square(v.sum(axis=0)).sum())
    diagonal = float(np.square(v).sum())
    return (total - diagonal) / (n * (n - 1))


def analyze_variety(images: Sequence[ScannedImage], vectors: Optional[np.ndarray],
                    groups: Sequence[DuplicateGroup], texts: Mapping[str, str], vocab: Optional[TagVocabulary],
                    lora_type: str) -> VarietyReport:
    similarity = mean_similarity(vectors)
    single = lora_type == "style" and similarity is not None and similarity >= SINGLE_SUBJECT_SIMILARITY
    return VarietyReport(count_images(texts), tuple(groups), composition_shares(texts, vocab, lora_type),
                         similarity, single)
