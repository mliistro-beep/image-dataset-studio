# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Duplicati tra due cartelle (modalità avanzata): raggruppamento e copia delle immagini tenute.

Tre livelli: copie identiche (stesso hash del file), quasi uguali (hash percettivo vicino: ridimensionate o
ricompresse), simili (embedding vicini: ritagli, colori diversi). Le immagini sorgente non si toccano mai: il
risultato è una cartella nuova con le immagini singole e, per ogni gruppo, quelle scelte dall'utente.
"""
import os
import shutil
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from .image_quality import ImageQuality, quality_rank

NEAR_MAX_BITS = 6          # su 64: sotto questa distanza due immagini sono la stessa ridimensionata o ricompressa
SIMILAR_THRESHOLD = 0.93   # similarità coseno degli embedding SigLIP
# Un dHash con pochissimi (o quasi tutti) bit a 1 viene da un'immagine piatta (tinta unita, buio): due immagini
# piatte diverse avrebbero lo stesso hash, quindi per loro il confronto percettivo non dice nulla
_FLAT_BITS = 4
_BLOCK = 256               # righe per blocco nei confronti a coppie: memoria limitata e Stop controllato spesso
_KIND_ORDER = ("exact", "near", "similar")
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class ScannedImage:
    path: str
    folder: int            # 0 = prima cartella, 1 = seconda
    sha256: str
    dhash: int
    quality: ImageQuality
    stamp: Tuple[int, int] = (0, 0)   # (dimensione, mtime_ns) alla scansione: la copia salta i file cambiati


@dataclass(frozen=True)
class DuplicateGroup:
    kind: str                          # il legame più debole del gruppo: exact, near o similar
    members: Tuple[ScannedImage, ...]
    keep: str                          # percorso suggerito (qualità migliore)


class CopyResult(NamedTuple):
    copied: int
    skipped: Tuple[str, ...]           # file cambiati o spariti dopo la scansione


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.kind = [0] * size   # indice in _KIND_ORDER del legame più debole del gruppo

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int, kind: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return   # già collegate da un legame più forte: due copie identiche hanno anche lo stesso dhash
        self.parent[rb] = ra
        self.kind[ra] = max(self.kind[ra], self.kind[rb], kind)


def _is_flat(value: int) -> bool:
    bits = bin(value).count("1")
    return bits < _FLAT_BITS or bits > 64 - _FLAT_BITS


def _link_near(groups: _UnionFind, hashes: Sequence[int], max_bits: int, should_stop: Callable[[], bool]) -> None:
    usable = [i for i, h in enumerate(hashes) if not _is_flat(h)]
    values = np.array([hashes[i] for i in usable], dtype=np.uint64)
    for start in range(0, len(values), _BLOCK):
        if should_stop():
            raise InterruptedError
        block = values[start:start + _BLOCK]
        xor = np.bitwise_xor(block[:, None], values[None, :])
        bits = _POPCOUNT[xor.view(np.uint8)].reshape(xor.shape[0], xor.shape[1], 8).sum(axis=2)
        for row, col in zip(*np.nonzero(bits <= max_bits), strict=True):
            if start + row < col:
                groups.union(usable[start + row], usable[col], 1)


def _link_similar(groups: _UnionFind, vectors: np.ndarray, threshold: float,
                  should_stop: Callable[[], bool]) -> None:
    """Gruppi a stella: ogni gruppo ancora libero diventa il riferimento e prende i gruppi liberi che gli
    somigliano. Così non si formano catene (a~b, b~c, c~d...) che unirebbero immagini molto diverse."""
    roots = sorted({groups.find(i) for i in range(len(vectors))})
    anchors = np.stack([vectors[root] for root in roots])
    taken = np.zeros(len(roots), dtype=bool)
    for start in range(0, len(roots), _BLOCK):
        if should_stop():
            raise InterruptedError
        scores = anchors[start:start + _BLOCK] @ anchors.T
        for offset, row in enumerate(scores):
            leader = start + offset
            if taken[leader]:
                continue
            matches = np.nonzero((row >= threshold) & ~taken)[0]
            for other in matches[matches > leader]:
                groups.union(roots[leader], roots[int(other)], 2)
                taken[other] = True
            taken[leader] = True


def find_duplicates(images: Sequence[ScannedImage], vectors: Optional[np.ndarray],
                    near_max_bits: int = NEAR_MAX_BITS, similar_threshold: float = SIMILAR_THRESHOLD,
                    should_stop: Callable[[], bool] = lambda: False) -> Tuple[DuplicateGroup, ...]:
    """Gruppi di duplicati, nell'ordine delle immagini; senza embedding solo identiche e quasi uguali.
    InterruptedError se fermato."""
    if len(images) < 2:
        return ()
    groups = _UnionFind(len(images))
    by_sha: Dict[str, int] = {}
    for i, image in enumerate(images):
        if image.sha256 in by_sha:
            groups.union(by_sha[image.sha256], i, 0)
        else:
            by_sha[image.sha256] = i
    _link_near(groups, [image.dhash for image in images], near_max_bits, should_stop)
    if vectors is not None and len(vectors):
        _link_similar(groups, np.asarray(vectors, dtype=np.float32), similar_threshold, should_stop)
    members: Dict[int, List[int]] = {}
    for i in range(len(images)):
        members.setdefault(groups.find(i), []).append(i)
    result = []
    for root, indexes in members.items():
        if len(indexes) < 2:
            continue
        group = tuple(images[i] for i in indexes)
        best = max(group, key=lambda image: quality_rank(image.quality))   # a pari qualità vince il primo
        result.append(DuplicateGroup(_KIND_ORDER[groups.kind[root]], group, best.path))
    position = {image.path: i for i, image in enumerate(images)}
    return tuple(sorted(result, key=lambda g: min(position[m.path] for m in g.members)))


def _unique_name(name: str, used: Set[str]) -> str:
    stem, ext = os.path.splitext(name)
    candidate, n = name, 2
    while candidate.casefold() in used:
        candidate, n = f"{stem}_{n}{ext}", n + 1
    used.add(candidate.casefold())
    return candidate


def plan_copy(images: Sequence[ScannedImage], groups: Sequence[DuplicateGroup], keep: Mapping[int, Set[str]],
              out_dir: str) -> List[Tuple[str, str]]:
    """(sorgente, destinazione) delle immagini da copiare: quelle in nessun gruppo e, per ogni gruppo (per
    indice), quelle in `keep`. Nomi uguali da cartelle diverse ricevono un suffisso, così nessuno si perde."""
    grouped = {member.path: index for index, group in enumerate(groups) for member in group.members}
    used: Set[str] = set()
    plan = []
    for image in images:
        index = grouped.get(image.path)
        if index is not None and image.path not in keep.get(index, set()):
            continue
        plan.append((image.path, os.path.join(out_dir, _unique_name(os.path.basename(image.path), used))))
    return plan


def _inside(path: str, folder: str) -> bool:
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def check_output_dir(out_dir: str, sources: Sequence[str]) -> Optional[str]:
    """None se la cartella va bene; altrimenti il motivo: "inside_source" (si scriverebbe tra le sorgenti),
    "contains_source" (una sorgente sta dentro la destinazione) o "not_empty" (file vecchi e nuovi mescolati)."""
    sources = [s for s in sources if s]
    if any(_inside(out_dir, source) for source in sources):
        return "inside_source"
    if any(_inside(source, out_dir) for source in sources):
        return "contains_source"
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        return "not_empty"
    return None


def _unchanged(path: str, expected: Optional[Tuple[int, int]]) -> bool:
    try:
        stat = os.stat(path)
    except OSError:
        return False
    return expected is None or (stat.st_size, stat.st_mtime_ns) == expected


def copy_plan(plan: Sequence[Tuple[str, str]], should_stop: Callable[[], bool], sources: Sequence[str] = (),
              expected: Optional[Mapping[str, Tuple[int, int]]] = None) -> CopyResult:
    """Copia i file (con le date originali) senza mai sovrascrivere né scrivere dentro `sources`. I file cambiati
    o spariti dopo la scansione (`expected`: dimensione e mtime) si saltano. Ogni file passa da un nome
    temporaneo: un'interruzione non lascia copie troncate col nome finale. InterruptedError se fermato."""
    if any(_inside(dst, source) for _, dst in plan for source in sources if source):
        raise ValueError("destination inside a source folder")
    copied, skipped = 0, []
    for src, dst in plan:
        if should_stop():
            raise InterruptedError
        if os.path.exists(dst):
            raise FileExistsError(dst)
        if not _unchanged(src, (expected or {}).get(src)):
            skipped.append(src)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        partial = dst + ".part"
        try:
            shutil.copy2(src, partial)
            os.replace(partial, dst)
        except BaseException:
            if os.path.exists(partial):
                os.remove(partial)
            raise
        copied += 1
    return CopyResult(copied, tuple(skipped))
