# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Qualità delle immagini del dataset (modalità avanzata, fase 4b): segnala, non modifica nulla.

Le soglie sono fisse (scelta del 02/12). La sfocatura si misura rispetto alla mediana del dataset: il valore
assoluto della nitidezza cambia troppo con il tipo di immagine (foto, illustrazioni, sfondi lisci).
"""
import os
import statistics
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

from ..dataset.layout import txt_name
from .consistency import image_tags
from .duplicates import ScannedImage
from .omit_filter import normalize_tag

MIN_SIDE_ALARM = 512       # lato corto: sotto, l'immagine perde troppo dettaglio anche per i modelli a 512
MIN_SIDE_WARN = 1024       # i modelli base di oggi si addestrano a 1024
BLUR_RATIO = 1 / 3         # nitidezza sotto un terzo della mediana del dataset
BLUR_MIN_IMAGES = 4        # con meno immagini la mediana non dice nulla
JPEG_MIN_QUALITY = 75
# Tag che di solito vanno tolti dall'immagine o dal dataset: il modello li imparerebbe insieme al soggetto
ALARM_TAGS = frozenset(normalize_tag(t) for t in (
    "watermark", "third-party_watermark", "signature", "artist_name", "web_address", "logo", "dated",
    "patreon_username", "patreon_logo", "twitter_username", "copyright_name", "text", "english_text",
    "japanese_text", "chinese_text", "korean_text", "jpeg_artifacts", "blurry", "scan_artifacts", "lowres",
))
# deepghs/anime_aesthetic: punteggio atteso 0–6 (worst … masterpiece). Le soglie delle etichette sono i
# percentili 95/85/75/50/25/10 dei campioni del modello (samples.npz al commit a83ab54), calcolati il 02/12
ANIME_LABELS = (("masterpiece", 5.1024), ("best", 4.6692), ("great", 4.2881), ("good", 3.2617),
                ("normal", 1.9656), ("low", 1.2021))
ANIME_LOW = 1.9656         # sotto "normal": low o worst
PHOTO_LOW = 4.0            # Aesthetic Predictor V2.5, scala 1–10 (5,5 e oltre è già un'ottima immagine)


@dataclass(frozen=True)
class QualityIssue:
    code: str      # low_res, small, blurry, jpeg, alarm_tags, low_aesthetic
    detail: str    # valori misurati, senza testo da tradurre


@dataclass(frozen=True)
class ImageReport:
    image: ScannedImage
    issues: Tuple[QualityIssue, ...]
    aesthetic: Optional[float] = None
    aesthetic_label: str = ""   # solo per il modello anime


def anime_label(score: float) -> str:
    for label, threshold in ANIME_LABELS:
        if score >= threshold:
            return label
    return "worst"


def _resolution_issue(image: ScannedImage) -> Optional[QualityIssue]:
    side = min(image.quality.width, image.quality.height)
    detail = f"{image.quality.width}×{image.quality.height}"
    if side < MIN_SIDE_ALARM:
        return QualityIssue("low_res", detail)
    if side < MIN_SIDE_WARN:
        return QualityIssue("small", detail)
    return None


def _alarm_issue(text: Optional[str]) -> Optional[QualityIssue]:
    if not text:
        return None
    found = [written for key, written in image_tags(text).items() if key in ALARM_TAGS]
    return QualityIssue("alarm_tags", ", ".join(found)) if found else None


def _aesthetic_issue(score: Optional[float], kind: str) -> Optional[QualityIssue]:
    if score is None:
        return None
    low = ANIME_LOW if kind == "anime" else PHOTO_LOW
    return QualityIssue("low_aesthetic", f"{score:.2f}") if score < low else None


def quality_reports(images: Sequence[ScannedImage], tag_texts: Mapping[str, str], scores: Mapping[str, float],
                    aesthetic_kind: str) -> Tuple[ImageReport, ...]:
    """Un resoconto per immagine, nell'ordine dato. `tag_texts`: nome del .txt → testo completo;
    `scores`: percorso → punteggio estetico; `aesthetic_kind`: none, anime o photo."""
    median = statistics.median(i.quality.sharpness for i in images) if len(images) >= BLUR_MIN_IMAGES else None
    reports = []
    for image in images:
        issues = [_resolution_issue(image)]
        if median and image.quality.sharpness < median * BLUR_RATIO:
            issues.append(QualityIssue("blurry", f"{image.quality.sharpness:.0f} / {median:.0f}"))
        jpeg = image.quality.jpeg_quality
        if jpeg is not None and jpeg < JPEG_MIN_QUALITY:
            issues.append(QualityIssue("jpeg", str(jpeg)))
        issues.append(_alarm_issue(tag_texts.get(txt_name(os.path.basename(image.path)))))
        score = scores.get(image.path)
        issues.append(_aesthetic_issue(score, aesthetic_kind))
        label = anime_label(score) if score is not None and aesthetic_kind == "anime" else ""
        reports.append(ImageReport(image, tuple(i for i in issues if i is not None), score, label))
    return tuple(reports)
