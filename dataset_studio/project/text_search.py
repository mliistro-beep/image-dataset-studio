# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Ricerca testuale (modalità avanzata, fase 6): le immagini del dataset ordinate per somiglianza con una frase in
inglese, con gli embedding SigLIP 2 di immagini (in cache dalla fase 4a) e testo.

Il valore assoluto della somiglianza testo-immagine non dice se la frase è vera (misura della fase 4c: il sigmoide
di SigLIP era quasi sempre vicino a 0): conta solo l'ordine.
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

MAX_HITS = 200   # oltre, l'ordine non aiuta più a trovare le immagini


@dataclass(frozen=True)
class SearchHit:
    rank: int      # 1 = la più somigliante
    path: str
    score: float   # somiglianza coseno: utile solo per confrontare le immagini tra loro


@dataclass(frozen=True)
class SearchResult:
    base_dir: str
    query: str
    hits: Tuple[SearchHit, ...]
    images: int                             # immagini lette
    errors: Tuple[Tuple[str, str], ...]     # (percorso, messaggio)


def clean_query(text: str) -> str:
    """Una riga sola, spazi normalizzati."""
    return " ".join(text.split())


def rank_images(query: np.ndarray, vectors: np.ndarray, paths: Sequence[str],
                limit: Optional[int] = MAX_HITS) -> Tuple[SearchHit, ...]:
    """`query` e le righe di `vectors` sono normalizzati: il prodotto scalare è la somiglianza coseno."""
    if len(paths) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors for {len(paths)} images")
    if not paths:
        return ()
    scores = vectors @ query.astype(np.float32)
    order = np.argsort(-scores, kind="stable")[:limit]
    return tuple(SearchHit(rank, paths[int(i)], float(scores[int(i)])) for rank, i in enumerate(order, start=1))
