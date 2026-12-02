# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Misure di un'immagine per i duplicati: hash del file, hash percettivo, qualità stimata (solo numpy e PIL).

La qualità serve a suggerire quale copia tenere: prima la risoluzione, poi la compressione (un JPEG molto
compresso perde dettagli), poi la nitidezza. È un suggerimento: la scelta resta all'utente.
"""
import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image

_HASH_CHUNK = 1024 * 1024
# La nitidezza si misura su una copia ridotta: così non dipende dalla risoluzione
_SHARPNESS_SIDE = 512
# Tabella di quantizzazione della luminanza dello standard JPEG (qualità 50), in ordine naturale
_STD_LUMINANCE = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


@dataclass(frozen=True)
class ImageQuality:
    width: int
    height: int
    sharpness: float               # varianza del laplaciano sulla copia ridotta
    jpeg_quality: Optional[int]    # None per i formati senza perdita
    file_size: int


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(img: Image.Image) -> int:
    """Hash percettivo a 64 bit (differenze tra pixel vicini): resta quasi uguale ridimensionando o
    ricomprimendo, cambia con il contenuto."""
    small = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def estimate_jpeg_quality(img: Image.Image) -> Optional[int]:
    """Qualità JPEG (1–100) stimata dalla tabella di quantizzazione della luminanza, come la scala IJG."""
    tables = getattr(img, "quantization", None)
    if img.format != "JPEG" or not tables or 0 not in tables:
        return None
    table = np.array(tables[0], dtype=np.float64)
    if table.size != _STD_LUMINANCE.size:
        return None
    scale = float(np.mean(table * 100.0 / _STD_LUMINANCE))
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return int(round(min(100.0, max(1.0, quality))))


def _sharpness(img: Image.Image) -> float:
    gray = img.convert("L")
    gray.thumbnail((_SHARPNESS_SIDE, _SHARPNESS_SIDE))
    a = np.asarray(gray, dtype=np.float64)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    laplacian = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4.0 * a[1:-1, 1:-1]
    return float(laplacian.var())


def measure_quality(img: Image.Image, file_size: int) -> ImageQuality:
    return ImageQuality(img.width, img.height, _sharpness(img), estimate_jpeg_quality(img), file_size)


def quality_rank(quality: ImageQuality) -> Tuple[int, int, float]:
    """Più alto è meglio: pixel, poi compressione (senza perdita = 100), poi nitidezza."""
    jpeg = 100 if quality.jpeg_quality is None else quality.jpeg_quality
    return quality.width * quality.height, jpeg, quality.sharpness
