# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Dati Danbooru su disco: download al primo uso, conversione in un vocabolario JSON, cache.

I CSV vengono da un commit fisso di deepghs/danbooru_wikis_full (MIT): un aggiornamento del dataset non cambia
il comportamento dell'app senza che lo si sia provato. Non sono distribuiti con l'app perché Danbooru non
dichiara una licenza per i suoi dati. Dopo la conversione i CSV (75 MB) si cancellano e resta il JSON (2 MB).
"""
import csv
import json
import logging
import os
from typing import Callable, Optional

from ..config import CACHE_BASE_DIR
from ..dataset.layout import write_text_atomic
from ..engines.wd14 import VERIFIED_SUFFIX, ensure_cached_file
from ..i18n import tr
from .vocab import (
    GROUP_PREFIX, TagVocabulary, parse_aliases, parse_implications, parse_tag_group, vocabulary_from_dict,
    vocabulary_to_dict,
)

DATASET_REPO = "deepghs/danbooru_wikis_full"
# Commit del 16/06/2024. Per aggiornarlo, prova il nuovo commit e cambia qui l'hash.
DATASET_REVISION = "34b306815f64f046d5b08fcee65e962f87f32593"
ALIASES_FILE = "tag_aliases.csv"
IMPLICATIONS_FILE = "tag_implications.csv"
WIKI_FILE = "wiki_pages.csv"
SOURCE_FILES = (ALIASES_FILE, IMPLICATIONS_FILE, WIKI_FILE)
VOCAB_DIR = os.path.join(CACHE_BASE_DIR, "danbooru")
# Le pagine della wiki hanno campi molto lunghi: il limite predefinito di csv (128 KB) non basta
_CSV_FIELD_LIMIT = 64 * 1024 * 1024

logger = logging.getLogger(__name__)


def vocab_file_name() -> str:
    return f"vocabulary-{DATASET_REVISION[:12]}.json"


def _rows(path: str):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def build_vocabulary(source_dir: str) -> TagVocabulary:
    """Vocabolario dai tre CSV; i tag group senza tag (pagine di rimando) si saltano."""
    csv.field_size_limit(_CSV_FIELD_LIMIT)
    groups = []
    for row in _rows(os.path.join(source_dir, WIKI_FILE)):
        if not row["title"].startswith(GROUP_PREFIX) or row.get("is_deleted") == "True":
            continue
        group = parse_tag_group(row["title"], row["body"])
        if group.sections:
            groups.append(group)
    return TagVocabulary(
        aliases=parse_aliases(_rows(os.path.join(source_dir, ALIASES_FILE))),
        implications=parse_implications(_rows(os.path.join(source_dir, IMPLICATIONS_FILE))),
        groups=tuple(sorted(groups, key=lambda g: g.title.casefold())),
    )


def _read_cache(path: str) -> Optional[TagVocabulary]:
    try:
        with open(path, encoding="utf-8") as f:
            return vocabulary_from_dict(json.load(f))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        # Cache danneggiata: si ricostruisce dai CSV
        logger.warning("Danbooru vocabulary cache unreadable (%s), rebuilding: %s", path, e)
        return None


def _remove_sources() -> None:
    for name in SOURCE_FILES:
        for path in (os.path.join(VOCAB_DIR, name), os.path.join(VOCAB_DIR, name + VERIFIED_SUFFIX)):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("Cannot remove %s: %s", path, e)


def cached_vocabulary() -> Optional[TagVocabulary]:
    """Il vocabolario se è già in cache, senza scaricare nulla (veloce: si può chiamare dalla GUI)."""
    return _read_cache(os.path.join(VOCAB_DIR, vocab_file_name()))


def load_vocabulary(progress_cb: Callable[[str, float], None], log_cb: Callable[[str], None],
                    should_stop: Callable[[], bool]) -> TagVocabulary:
    """Il vocabolario dalla cache, o scaricato e costruito. InterruptedError se l'utente ferma."""
    cache_path = os.path.join(VOCAB_DIR, vocab_file_name())
    cached = _read_cache(cache_path)
    if cached is not None:
        return cached
    os.makedirs(VOCAB_DIR, exist_ok=True)
    base_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/"
    for name in SOURCE_FILES:
        if should_stop():
            raise InterruptedError
        ensure_cached_file(base_url + name, os.path.join(VOCAB_DIR, name), name,
                           tr("danbooru.downloading", file=name), tr("danbooru.cached", file=name),
                           progress_cb, log_cb, should_stop)
    if should_stop():
        raise InterruptedError
    log_cb(tr("danbooru.building"))
    try:
        vocab = build_vocabulary(VOCAB_DIR)
    except Exception:
        # CSV verificati ma illeggibili (colonne cambiate, file danneggiato dopo la verifica): senza questa pulizia
        # ogni tentativo riuserebbe gli stessi file e fallirebbe allo stesso modo
        _remove_sources()
        raise
    write_text_atomic(cache_path, json.dumps(vocabulary_to_dict(vocab), ensure_ascii=False))
    _remove_sources()
    return vocab
