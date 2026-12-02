# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Analisi di varietà e qualità del dataset aperto (nel worker): mette insieme la scansione dei duplicati,
i .txt dei tag e, se scelto, il punteggio estetico. Le immagini sorgente si leggono soltanto.

I modelli arrivano come funzioni: l'embedder di SigLIP per la scansione, poi `get_scorer`, chiamata solo dopo,
perché caricare il modello estetico scarica SigLIP (un modello alla volta in memoria).
"""
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..config import ORIGINAL_DIR
from ..danbooru.vocab import TagVocabulary
from ..images import flatten_to_rgb
from .consistency import read_tag_texts
from .duplicate_scan import Embedder, ScanResult, scan_folders
from .duplicates import find_duplicates
from .embedding_cache import EmbeddingCache
from .quality import ImageReport, quality_reports
from .variety import VarietyReport, analyze_variety

SCORE_BATCH = 8
# Basta una copia ridotta: i modelli estetici lavorano a 448 (anime) e 384 (foto) px
_SCORE_SIDE = 768

Scorer = Callable[[List[Image.Image]], np.ndarray]
# fase ("scan" o "aesthetic"), fatte, totali, nome del file
Progress = Callable[[str, int, int, str], None]


@dataclass(frozen=True)
class ReviewResult:
    base_dir: str
    scan: ScanResult
    variety: VarietyReport
    quality: Tuple[ImageReport, ...]
    aesthetic_kind: str                          # none, anime o photo
    aesthetic_errors: Tuple[Tuple[str, str], ...]


def _load_small(path: str) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        rgb = flatten_to_rgb(img)
    rgb.thumbnail((_SCORE_SIDE, _SCORE_SIDE))
    return rgb


def score_images(paths: Sequence[str], scorer: Scorer, progress_cb: Progress,
                 should_stop: Callable[[], bool], batch: int = SCORE_BATCH
                 ) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
    """Punteggio estetico di ogni immagine, a lotti. Le immagini illeggibili si saltano e si elencano.
    InterruptedError se fermato."""
    scores: Dict[str, float] = {}
    errors: List[Tuple[str, str]] = []
    pending: List[Tuple[str, Image.Image]] = []

    def flush() -> None:
        if pending:
            values = scorer([img for _, img in pending])
            scores.update((path, float(v)) for (path, _), v in zip(pending, values, strict=True))
            pending.clear()

    for done, path in enumerate(paths, start=1):
        if should_stop():
            raise InterruptedError
        progress_cb("aesthetic", done, len(paths), os.path.basename(path))
        try:
            pending.append((path, _load_small(path)))
        except Exception as e:   # PIL solleva anche SyntaxError, struct.error...: un file rotto non ferma tutto
            errors.append((path, str(e) or type(e).__name__))
            continue
        if len(pending) >= batch:
            flush()
    flush()
    return scores, errors


def review_dataset(base_dir: str, lora_type: str, vocab: Optional[TagVocabulary], embed: Optional[Embedder],
                   cache: Optional[EmbeddingCache], model_id: str, get_scorer: Optional[Callable[[], Scorer]],
                   aesthetic_kind: str, progress_cb: Progress, should_stop: Callable[[], bool]) -> ReviewResult:
    """Varietà e qualità delle immagini di original_dataset. InterruptedError se fermato."""
    scan = scan_folders([os.path.join(base_dir, ORIGINAL_DIR)], embed, cache, model_id,
                        lambda done, total, name: progress_cb("scan", done, total, name), should_stop)
    groups = find_duplicates(scan.images, scan.vectors, should_stop=should_stop)
    texts = read_tag_texts(base_dir, should_stop)
    variety = analyze_variety(scan.images, scan.vectors, groups, texts, vocab, lora_type)
    scores: Dict[str, float] = {}
    errors: List[Tuple[str, str]] = []
    kind = aesthetic_kind if get_scorer is not None else "none"
    if get_scorer is not None:
        scores, errors = score_images([image.path for image in scan.images], get_scorer(), progress_cb,
                                      should_stop)
    return ReviewResult(base_dir, scan, variety, quality_reports(scan.images, texts, scores, kind), kind,
                        tuple(errors))
