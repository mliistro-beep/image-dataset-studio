# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Profili di formato (modalità avanzata, fase 5): il dataset riscritto nel formato di un modello, in una cartella
a parte (dataset_<profilo>/). original_dataset, dataset_tags e dataset_captions restano come sono.

Anima, dalla scheda ufficiale (huggingface.co/circlestone-labs/Anima, letta il 02/12):
[qualità/anno/sicurezza] [1girl/1boy/1other] [personaggio] [serie] [artista] [tag generali], ordine libero dentro
ogni sezione, minuscole con spazi, artista con @. I tag di qualità restano fuori dalle caption (deciso il 01/12).
"""
import os
import re
import shutil
from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from ..config import CAPTIONS_DIR, TAGS_DIR
from ..dataset.layout import list_images, paths_for, txt_name, write_text_atomic
from ..i18n import tr
from .omit_filter import normalize_tag
from .project_file import Project, clean_artist

PROFILES = ("anima", "generic")
LAYOUTS = ("two_lines", "one_line", "tags_only")
# File che segna una cartella creata dall'esportazione: solo lì si può cancellare quello che non serve più
EXPORT_MARKER = ".dataset_studio_export"
CHARACTER_CATEGORY = "4"   # nel CSV dei tagger WD

QUALITY_TAGS = frozenset({"masterpiece", "best quality", "high quality", "good quality", "normal quality",
                          "low quality", "worst quality"})
_SCORE = re.compile(r"^score \d+( up)?$")
_COUNT = re.compile(r"^(\d+\+?|multiple) ?(girl|boy|other)s?$")


class ExportFolderError(Exception):
    """La cartella di destinazione esiste e non l'ha creata l'esportazione: il messaggio è già tradotto."""


def _tags(text: str) -> List[str]:
    return [t.strip() for line in text.replace("﻿", "").split("\n") for t in line.split(",") if t.strip()]


def _is_quality(key: str) -> bool:
    return key in QUALITY_TAGS or bool(_SCORE.match(key))


def _anima_tags(tags_text: str, project: Project, characters: FrozenSet[str]) -> str:
    trigger = project.trigger_word.strip()
    seen: Set[str] = {normalize_tag(trigger)} if trigger else set()
    count: List[str] = []
    named: List[str] = []
    general: List[str] = []
    for tag in _tags(tags_text):
        key = normalize_tag(tag)
        if key in seen or _is_quality(key):
            continue
        seen.add(key)
        (count if _COUNT.match(key) else named if key in characters else general).append(key)
    series = [normalize_tag(s) for s in project.series.split(",") if s.strip()]
    name = clean_artist(project.artist)   # il progetto del modulo può avere ancora la @ scritta dall'utente
    artist = [f"@{normalize_tag(name)}"] if project.lora_type == "style" and name else []
    return ", ".join(([trigger] if trigger else []) + count + named + series + artist + general)


def _caption_lines(caption_text: str) -> List[str]:
    return [line.strip() for line in caption_text.replace("﻿", "").split("\n") if line.strip()]


def _without_trigger(line: str, trigger: str) -> str:
    """La caption senza la trigger word in testa, solo se è una parola intera: con trigger "ann" la caption
    "Annabelle stands" resta com'è."""
    if trigger and re.match(rf"{re.escape(trigger)}(?=[\s,]|$)", line, re.IGNORECASE):
        return line[len(trigger):].lstrip(" ,")
    return line


def _with_trigger(line: str, trigger: str) -> str:
    """Ogni riga è una caption a sé (il trainer ne sceglie una): deve avere la trigger word."""
    return f"{trigger}, {_without_trigger(line, trigger)}" if trigger else line


def format_entry(profile: str, layout: str, tags_text: str, caption_text: str, project: Project,
                 characters: FrozenSet[str]) -> str:
    """Il testo del .txt esportato. `characters`: i personaggi del CSV del tagger (forma di confronto)."""
    trigger = project.trigger_word.strip()
    if profile == "anima":
        tags_line = _anima_tags(tags_text, project, characters)
    else:
        tags_line = ", ".join(_tags(tags_text))
    captions = _caption_lines(caption_text) if layout != "tags_only" else []
    if not captions:
        return tags_line
    if layout == "one_line":
        # Come nell'esempio della scheda di Anima: tag, poi la frase. Una riga sola: si usa la prima caption
        return f"{tags_line}. {_without_trigger(captions[0], trigger)}" if tags_line else captions[0]
    return "\n".join([tags_line, *(_with_trigger(c, trigger) for c in captions)])


def export_dir(base_dir: str, profile: str) -> str:
    return os.path.join(base_dir, f"dataset_{profile}")


@dataclass(frozen=True)
class ExportResult:
    folder: str
    written: int        # immagini esportate (con il loro .txt)
    without_tags: int   # immagini senza .txt di tag, lasciate fuori
    removed: int        # file di un'esportazione precedente che non servono più
    errors: Tuple[Tuple[str, str], ...]


def _read(path: str) -> str:
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


_MARKER_HEADER = "Image Dataset Studio"
_LAYOUT_PREFIX = "layout="


def _prepare_folder(folder: str) -> Set[str]:
    """Crea la cartella (o controlla che sia dell'app) e ritorna i file scritti dall'esportazione precedente,
    elencati nel marcatore: solo quelli si possono togliere, non i file aggiunti a mano."""
    marker = os.path.join(folder, EXPORT_MARKER)
    if os.path.islink(folder) or (os.path.isdir(folder) and os.listdir(folder) and not os.path.isfile(marker)):
        raise ExportFolderError(tr("format.not_ours", folder=folder))
    os.makedirs(folder, exist_ok=True)
    return {line for line in _marker_lines(folder)[1:] if line and os.path.basename(line) == line}


def _marker_lines(folder: str) -> List[str]:
    try:
        return _read(os.path.join(folder, EXPORT_MARKER)).splitlines()
    except (OSError, UnicodeDecodeError):
        return []


def _write_marker(folder: str, names: Iterable[str], layout: str) -> None:
    # Prima riga: chi l'ha scritto e con quali righe (serve alla preparazione del training); poi i file esportati
    header = f"{_MARKER_HEADER} {_LAYOUT_PREFIX}{layout}"
    write_text_atomic(os.path.join(folder, EXPORT_MARKER), "\n".join([header, *sorted(names)]) + "\n")


def is_export_folder(folder: str) -> bool:
    """Una cartella creata dall'esportazione (con il marcatore), non una dell'utente con lo stesso nome."""
    return os.path.isdir(folder) and not os.path.islink(folder) and os.path.isfile(os.path.join(folder, EXPORT_MARKER))


def recorded_layout(folder: str) -> str:
    """Le righe scelte all'ultima esportazione, o "" per una cartella esportata prima che si registrassero."""
    lines = _marker_lines(folder)
    for word in (lines[0].split() if lines else ()):
        if word.startswith(_LAYOUT_PREFIX) and word[len(_LAYOUT_PREFIX):] in LAYOUTS:
            return word[len(_LAYOUT_PREFIX):]
    return ""


def _copy_if_changed(src: str, dst: str) -> None:
    if os.path.islink(dst):   # copy2 scriverebbe nel file a cui punta il link, fuori dalla cartella
        os.remove(dst)
    try:
        a, b = os.stat(src), os.stat(dst)
        if a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime):
            return
    except OSError:
        pass
    shutil.copy2(src, dst)


def _write_if_changed(path: str, text: str) -> None:
    try:
        if _read(path) == text:
            return
    except (OSError, UnicodeDecodeError):
        pass
    write_text_atomic(path, text)


def export_dataset(base_dir: str, profile: str, layout: str, project: Project, characters: FrozenSet[str],
                   should_stop: Callable[[], bool],
                   progress_cb: Optional[Callable[[int, int, str], None]] = None) -> ExportResult:
    """Copia le immagini con un .txt di tag e scrive il .txt nel formato del profilo. Il testo è quello sul
    disco di dataset_tags: senza i concetti omessi solo se il filtro è stato applicato. Una nuova esportazione
    toglie i file della precedente che non servono più."""
    if profile not in PROFILES or layout not in LAYOUTS:
        raise ValueError(f"unknown profile or layout: {profile}, {layout}")
    original_dir = paths_for(base_dir)[0]
    folder = export_dir(base_dir, profile)
    previous = _prepare_folder(folder)
    images = list_images(original_dir)
    keep: Set[str] = set()
    errors: List[Tuple[str, str]] = []
    written = without = 0
    for done, name in enumerate(images):
        if should_stop():
            raise InterruptedError
        if progress_cb:
            progress_cb(done, len(images), name)
        txt = txt_name(name)
        tags_path = os.path.join(base_dir, TAGS_DIR, txt)
        if not os.path.isfile(tags_path):
            without += 1
            continue
        keep.update((name, txt))
        caption_path = os.path.join(base_dir, CAPTIONS_DIR, txt)
        try:
            caption = _read(caption_path) if os.path.isfile(caption_path) else ""
            text = format_entry(profile, layout, _read(tags_path), caption, project, characters)
            _copy_if_changed(os.path.join(original_dir, name), os.path.join(folder, name))
            _write_if_changed(os.path.join(folder, txt), text)
            written += 1
        except (OSError, UnicodeDecodeError) as e:
            errors.append((name, str(e)))
    removed = _remove_stale(folder, previous - keep, errors)
    _write_marker(folder, keep, layout)
    return ExportResult(folder, written, without, removed, tuple(errors))


def _remove_stale(folder: str, names: Iterable[str], errors: List[Tuple[str, str]]) -> int:
    removed = 0
    for name in sorted(names):
        path = os.path.join(folder, name)
        if not os.path.lexists(path) or (os.path.isdir(path) and not os.path.islink(path)):
            continue
        try:
            os.remove(path)
            removed += 1
        except OSError as e:
            errors.append((name, str(e)))
    return removed


def character_keys(tags_data: Iterable[Mapping[str, str]]) -> FrozenSet[str]:
    """I personaggi del CSV del tagger (categoria 4), nella forma di confronto."""
    return frozenset(normalize_tag(row["name"]) for row in tags_data if row["category"] == CHARACTER_CATEGORY)

