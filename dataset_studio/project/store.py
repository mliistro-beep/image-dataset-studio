# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Database della modalità avanzata: ids_project.sqlite nella cartella base del dataset.

Per ogni .txt delle cartelle target conserva il testo completo e il testo filtrato scritto sul disco, così il
filtro dei concetti non fa mai perdere testo. Le fasi successive aggiungeranno tabelle (embedding, duplicati):
lo schema è versionato con PRAGMA user_version. Una connessione va usata solo dal thread che la apre.
"""
import os
import sqlite3
from datetime import datetime, timezone
from typing import Iterable, Mapping, NamedTuple, Optional
from urllib.parse import quote

from ..config import PROJECT_DB_FILE
from ..i18n import tr
from .project_file import ProjectFileError

SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE IF NOT EXISTS captions (
    folder TEXT NOT NULL,
    txt_name TEXT NOT NULL,
    full_text TEXT NOT NULL,
    written_text TEXT NOT NULL,
    previous_text TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (folder, txt_name)
)
"""


class CaptionRecord(NamedTuple):
    full_text: str
    written_text: str
    # Filtrato scritto prima di written_text: se il processo muore tra il database e il file, sul disco c'è
    # ancora questo, e va riconosciuto come filtrato e non come un testo nuovo
    previous_text: Optional[str] = None


def _uri_path(path: str) -> str:
    """Percorso per un URI file: di SQLite (i caratteri speciali dei nomi di cartella vanno codificati)."""
    return quote(os.path.abspath(path))


class CaptionStore:
    """Apre (o crea) il database del dataset; da usare con `with`. Con `readonly` il database deve esistere
    e non viene modificato (analisi: niente file nuovi, funziona anche su una cartella in sola lettura)."""

    def __init__(self, base_dir: str, readonly: bool = False):
        path = os.path.join(base_dir, PROJECT_DB_FILE)
        try:
            if readonly:
                self._db = sqlite3.connect(f"file:{_uri_path(path)}?mode=ro", uri=True)
            else:
                self._db = sqlite3.connect(path)
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.DatabaseError as e:
            self._close_quietly()
            raise ProjectFileError(tr("project.db_invalid", path=path, detail=str(e))) from e
        if version > SCHEMA_VERSION:
            self._db.close()
            raise ProjectFileError(tr("project.file_newer", path=path))
        if readonly:
            return
        with self._db:
            self._db.execute(_SCHEMA)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _close_quietly(self) -> None:
        db = getattr(self, "_db", None)
        if db is not None:
            db.close()

    def __enter__(self) -> "CaptionStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def get(self, folder: str, txt_name: str) -> Optional[CaptionRecord]:
        row = self._db.execute("SELECT full_text, written_text, previous_text FROM captions "
                               "WHERE folder = ? AND txt_name = ?", (folder, txt_name)).fetchone()
        return CaptionRecord(*row) if row else None

    def put_many(self, folder: str, records: Mapping[str, CaptionRecord]) -> None:
        """Salva tutti i record in una sola transazione: con un errore non ne salva nessuno."""
        for record in records.values():
            if not isinstance(record.full_text, str) or not isinstance(record.written_text, str) \
                    or not isinstance(record.previous_text, (str, type(None))):
                raise TypeError("caption texts must be strings")
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO captions (folder, txt_name, full_text, written_text, previous_text, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                [(folder, name, r.full_text, r.written_text, r.previous_text, stamp) for name, r in records.items()])

    def delete_many(self, folder: str, txt_names: Iterable[str]) -> None:
        with self._db:
            self._db.executemany("DELETE FROM captions WHERE folder = ? AND txt_name = ?",
                                 [(folder, name) for name in txt_names])
