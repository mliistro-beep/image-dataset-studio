# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Scansione delle cartelle per i duplicati: hash, qualità ed embedding di ogni immagine (nel worker).

Ogni immagine si decodifica una volta sola. Gli embedding si calcolano a lotti e solo per i file che la cache non
conosce; i file identici si calcolano una volta. Le immagini illeggibili si saltano e si elencano.
"""
import os
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..dataset.layout import find_source_images
from ..images import flatten_to_rgb
from .duplicates import ScannedImage
from .embedding_cache import EmbeddingCache
from .image_quality import dhash, file_sha256, measure_quality

EMBED_BATCH = 16
# Basta una copia piccola per l'embedding (SigLIP lavora a 224 px): meno memoria tra un lotto e l'altro
_EMBED_SIDE = 448

Embedder = Callable[[List[Image.Image]], np.ndarray]


@dataclass(frozen=True)
class ScanResult:
    folders: Tuple[str, ...]               # cartelle analizzate: la copia non deve mai scrivere dentro di loro
    images: Tuple[ScannedImage, ...]
    vectors: Optional[np.ndarray]          # una riga per immagine, None senza embedder
    errors: Tuple[Tuple[str, str], ...]    # (percorso, messaggio)


def _open(path: str) -> Tuple[ScannedImage, Image.Image]:
    """Misure dell'immagine e una sua copia ridotta in RGB per l'embedding."""
    stat = os.stat(path)
    sha = file_sha256(path)
    with Image.open(path) as img:
        img.load()
        quality = measure_quality(img, stat.st_size)
        rgb = flatten_to_rgb(img)
    rgb.thumbnail((_EMBED_SIDE, _EMBED_SIDE))   # dopo le misure: basta la copia ridotta
    return ScannedImage(path, 0, sha, dhash(rgb), quality, (stat.st_size, stat.st_mtime_ns)), rgb


class _EmbedQueue:
    """Raccoglie le immagini da calcolare e le passa all'embedder a lotti, salvando in cache."""

    def __init__(self, embed: Embedder, cache: Optional[EmbeddingCache], model: str):
        self.embed, self.cache, self.model = embed, cache, model
        self.vectors: Dict[str, np.ndarray] = {}
        self.pending: Dict[str, Image.Image] = {}
        self.dim: Optional[int] = None   # dimensione dei vettori calcolati ora dal modello (affidabile)

    def add(self, sha: str, image: Image.Image) -> None:
        if sha in self.vectors or sha in self.pending:
            return
        cached = self.cache.get_many(self.model, [sha]) if self.cache else {}
        if sha in cached:
            self.vectors[sha] = cached[sha]
            return
        self.pending[sha] = image
        if len(self.pending) >= EMBED_BATCH:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        shas = list(self.pending)
        computed = dict(zip(shas, self.embed([self.pending[s] for s in shas]), strict=True))
        self.dim = next(iter(computed.values())).size
        if self.cache:
            self.cache.put_many(self.model, computed)
        self.vectors.update(computed)
        self.pending.clear()


def scan_folders(folders: Sequence[str], embed: Optional[Embedder], cache: Optional[EmbeddingCache], model: str,
                 progress_cb: Callable[[int, int, str], None],
                 should_stop: Callable[[], bool]) -> ScanResult:
    """Misura le immagini delle cartelle (la cartella è l'indice in `folders`). InterruptedError se fermato."""
    paths = [(index, path) for index, folder in enumerate(folders) if folder
             for path in find_source_images(folder)]
    queue = _EmbedQueue(embed, cache, model) if embed else None
    images: List[ScannedImage] = []
    errors: List[Tuple[str, str]] = []
    for done, (folder, path) in enumerate(paths, start=1):
        if should_stop():
            raise InterruptedError
        progress_cb(done, len(paths), os.path.basename(path))
        try:
            scanned, small = _open(path)
        except Exception as e:   # PIL solleva anche SyntaxError, struct.error...: un file rotto non ferma tutto
            errors.append((path, str(e) or type(e).__name__))
            continue
        images.append(ScannedImage(scanned.path, folder, scanned.sha256, scanned.dhash, scanned.quality,
                                   scanned.stamp))
        if queue:
            queue.add(scanned.sha256, small)
    vectors = None
    if queue:
        if should_stop():
            raise InterruptedError
        queue.flush()
        _recompute_odd_vectors(queue, images)
        vectors = np.stack([queue.vectors[image.sha256] for image in images]) if images else np.zeros((0, 0))
    return ScanResult(tuple(f for f in folders if f), tuple(images), vectors, tuple(errors))


def _recompute_odd_vectors(queue: "_EmbedQueue", images: List[ScannedImage]) -> None:
    """Un vettore in cache di lunghezza diversa dagli altri (cache rovinata) si ricalcola dall'immagine."""
    sizes = Counter(v.size for v in queue.vectors.values())
    if len(sizes) < 2:
        return
    expected = queue.dim if queue.dim is not None else sizes.most_common(1)[0][0]
    for image in images:
        if queue.vectors[image.sha256].size != expected:
            del queue.vectors[image.sha256]
            queue.pending[image.sha256] = _open(image.path)[1]
    queue.flush()
