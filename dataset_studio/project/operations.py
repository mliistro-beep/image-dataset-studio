# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Operazioni su disco della modalità avanzata: filtro dei concetti e correzioni sicure del controllo.

Regola: il testo completo non si perde mai. Per ogni file si salva prima il record nel database, poi si scrive
il .txt; se la scrittura fallisce si rimette il record di prima, così database e disco restano coerenti.
Lavorano un file alla volta e controllano `should_stop` prima di ognuno (InterruptedError = fermato).
"""
import os
import sqlite3
from typing import Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from ..config import TAGS_DIR
from ..dataset.layout import write_text_atomic
from ..danbooru.vocab import TagVocabulary
from ..i18n import tr
from .dataset_check import fix_text, strip_implied_text
from .omit_filter import filter_tags_text, resolve_full_text
from .project_file import Project
from .store import CaptionRecord, CaptionStore
from .uncertain_tags import Edits, edit_tags_text


# Errori di un singolo file: si segnalano e si passa al successivo (UnicodeError è un ValueError)
_FILE_ERRORS = (OSError, ValueError, sqlite3.Error)


class OperationResult(NamedTuple):
    changed: int
    errors: List[Tuple[str, str]]   # (nome del .txt, messaggio)


def _read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _restore(store: CaptionStore, folder: str, name: str, old: Optional[CaptionRecord]) -> None:
    if old is None:
        store.delete_many(folder, [name])
    else:
        store.put_many(folder, {name: old})


def _write_with_record(store: CaptionStore, folder: str, path: str, disk: str, old: Optional[CaptionRecord],
                       new: CaptionRecord) -> None:
    """Salva il record (con il testo ancora sul disco come precedente), poi scrive il file. Se il processo muore
    nel mezzo, il testo sul disco resta riconoscibile; se la scrittura fallisce, torna il record di prima."""
    name = os.path.basename(path)
    store.put_many(folder, {name: new._replace(previous_text=disk)})
    try:
        write_text_atomic(path, new.written_text)
    except Exception:
        _restore(store, folder, name, old)
        raise


def _txt_files(folder_path: str) -> List[str]:
    if not os.path.isdir(folder_path):
        return []
    return sorted(f for f in os.listdir(folder_path) if f.lower().endswith(".txt"))


def _filter_one(store: CaptionStore, path: str, project: Project) -> bool:
    """Filtra un .txt di dataset_tags; True se il file sul disco è cambiato."""
    disk = _read(path)
    old = store.get(TAGS_DIR, os.path.basename(path))
    full = resolve_full_text(disk, old)
    keep = (project.trigger_word,) if project.trigger_word else ()
    new = CaptionRecord(full, filter_tags_text(full, project.omit_concepts, keep=keep))
    if new.written_text == disk:
        if old is None or old[:2] != new[:2]:
            store.put_many(TAGS_DIR, {os.path.basename(path): new})
        return False
    _write_with_record(store, TAGS_DIR, path, disk, old, new)
    return True


def apply_omit_filter(base_dir: str, project: Project, should_stop: Callable[[], bool]) -> OperationResult:
    """Riscrive i .txt di dataset_tags senza i concetti da omettere, ripartendo dal testo completo."""
    folder_path = os.path.join(base_dir, TAGS_DIR)
    names = _txt_files(folder_path)
    if not names:
        return OperationResult(0, [])
    changed, errors = 0, []
    with CaptionStore(base_dir) as store:
        for name in names:
            if should_stop():
                raise InterruptedError
            try:
                changed += _filter_one(store, os.path.join(folder_path, name), project)
            except _FILE_ERRORS as e:
                errors.append((name, str(e)))
    return OperationResult(changed, errors)


def _transform_one(store: Optional[CaptionStore], folder: str, path: str, transform: Callable[[str], str]) -> bool:
    disk = _read(path)
    fixed = transform(disk)
    if fixed == disk:
        return False
    old = store.get(folder, os.path.basename(path)) if store else None
    if store is None or old is None or old.written_text != disk:
        write_text_atomic(path, fixed)
        return True
    # File filtrato: si corregge anche il testo completo, così togliere un concetto lo fa ancora tornare
    _write_with_record(store, folder, path, disk, old, CaptionRecord(transform(old.full_text), fixed))
    return True


def apply_fixes(base_dir: str, folder: str, names: Sequence[str], should_stop: Callable[[], bool],
                vocab: Optional[TagVocabulary] = None, keep: Iterable[str] = ()) -> OperationResult:
    """Applica le correzioni meccaniche (fix_text, con gli alias se c'è il vocabolario) ai .txt indicati della
    cartella target `folder`; i tag in `keep` (la trigger word) non si toccano."""
    keep = tuple(keep)
    return _apply(base_dir, folder, names, should_stop, lambda text: fix_text(text, folder, vocab, keep))


def apply_strip_implied(base_dir: str, names: Sequence[str], vocab: TagVocabulary, keep: Iterable[str],
                        should_stop: Callable[[], bool]) -> OperationResult:
    """Toglie su richiesta i tag ridondanti per implicazione dai .txt indicati di dataset_tags."""
    keep = tuple(keep)
    return _apply(base_dir, TAGS_DIR, names, should_stop, lambda text: strip_implied_text(text, vocab, keep))


def apply_tag_edits(base_dir: str, edits: Edits, keep: Iterable[str], should_stop: Callable[[], bool],
                    checked_mtimes: Optional[Mapping[str, int]] = None) -> OperationResult:
    """Aggiunge e toglie i tag approvati nella verifica dei tag incerti (`edits`: .txt → (aggiunte, rimozioni));
    la trigger word in `keep` non si toglie mai. Su un file filtrato cambia anche il testo completo.
    Un .txt cambiato dopo la verifica (mtime diverso da `checked_mtimes`) non si tocca: le modifiche
    dell'utente vengono prima delle proposte, che si riferivano al testo di prima."""
    keep = tuple(keep)
    folder_path = os.path.join(base_dir, TAGS_DIR)
    errors: List[Tuple[str, str]] = []
    names = []
    for name in sorted(edits):
        expected = (checked_mtimes or {}).get(name)
        try:
            changed_since = expected is not None and os.stat(os.path.join(folder_path, name)).st_mtime_ns != expected
        except OSError:
            changed_since = False   # il file mancante lo segnala _apply
        if changed_since:
            errors.append((name, tr("uncertain.changed_since")))
        else:
            names.append(name)
    transforms = {name: (lambda text, add=add, remove=remove: edit_tags_text(text, add, remove, keep))
                  for name, (add, remove) in edits.items()}
    result = _apply(base_dir, TAGS_DIR, names, should_stop, lambda text: text, transforms)
    return OperationResult(result.changed, errors + result.errors)


def tag_file_mtimes(base_dir: str, names: Iterable[str]) -> Dict[str, int]:
    """mtime in ns dei .txt di dataset_tags: chi propone modifiche li confronta prima di scrivere (un file
    cambiato nel frattempo non si tocca). I file mancanti non compaiono."""
    mtimes = {}
    for name in names:
        try:
            mtimes[name] = os.stat(os.path.join(base_dir, TAGS_DIR, name)).st_mtime_ns
        except OSError:
            pass
    return mtimes


def _apply(base_dir: str, folder: str, names: Sequence[str], should_stop: Callable[[], bool],
           transform: Callable[[str], str],
           per_file: Optional[Mapping[str, Callable[[str], str]]] = None) -> OperationResult:
    folder_path = os.path.join(base_dir, folder)
    changed, errors = 0, []
    store = CaptionStore(base_dir) if folder == TAGS_DIR else None
    try:
        for name in names:
            if should_stop():
                raise InterruptedError
            try:
                changed += _transform_one(store, folder, os.path.join(folder_path, name),
                                          (per_file or {}).get(name, transform))
            except _FILE_ERRORS as e:
                errors.append((name, str(e)))
    finally:
        if store is not None:
            store.close()
    return OperationResult(changed, errors)
