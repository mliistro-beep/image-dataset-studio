# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Database della modalità avanzata (ids_project.sqlite): testo completo e testo filtrato scritto di ogni .txt."""
import sqlite3

import pytest

from dataset_studio.config import CAPTIONS_DIR, PROJECT_DB_FILE, TAGS_DIR
from dataset_studio.project.project_file import ProjectFileError
from dataset_studio.project.store import CaptionRecord, CaptionStore


def test_get_returns_none_for_a_text_never_stored(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        assert store.get(TAGS_DIR, "000.txt") is None


def test_put_many_then_get_returns_the_stored_texts_per_folder(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("ohwx, 1girl, smile", "ohwx, 1girl")})
        store.put_many(CAPTIONS_DIR, {"000.txt": CaptionRecord("A girl.", "A girl.")})

    with CaptionStore(str(tmp_path)) as store:
        assert store.get(TAGS_DIR, "000.txt") == CaptionRecord("ohwx, 1girl, smile", "ohwx, 1girl")
        assert store.get(CAPTIONS_DIR, "000.txt") == CaptionRecord("A girl.", "A girl.")
    assert (tmp_path / PROJECT_DB_FILE).is_file()


def test_put_many_replaces_an_existing_record(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("a, b", "a")})
        store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("a, b, c", "a, c")})

        assert store.get(TAGS_DIR, "000.txt") == CaptionRecord("a, b, c", "a, c")


def test_records_keep_the_previous_filtered_text(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("a, b, c", "a", "a, c")})

        assert store.get(TAGS_DIR, "000.txt") == CaptionRecord("a, b, c", "a", "a, c")


def test_delete_many_removes_only_the_named_records(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("a", "a"), "001.txt": CaptionRecord("b", "b")})

        store.delete_many(TAGS_DIR, ["000.txt"])

        assert store.get(TAGS_DIR, "000.txt") is None
        assert store.get(TAGS_DIR, "001.txt") == CaptionRecord("b", "b")


def test_put_many_writes_nothing_when_a_record_is_invalid(tmp_path):
    with CaptionStore(str(tmp_path)) as store:
        with pytest.raises(TypeError):
            invalid = CaptionRecord(None, "b")  # type: ignore[arg-type]
            store.put_many(TAGS_DIR, {"000.txt": CaptionRecord("a", "a"), "001.txt": invalid})

        assert store.get(TAGS_DIR, "000.txt") is None


def test_store_rejects_a_database_written_by_a_newer_version(tmp_path):
    db = sqlite3.connect(tmp_path / PROJECT_DB_FILE)
    db.execute("PRAGMA user_version = 99")
    db.close()

    with pytest.raises(ProjectFileError):
        CaptionStore(str(tmp_path))


def test_store_rejects_a_file_that_is_not_a_database(tmp_path):
    (tmp_path / PROJECT_DB_FILE).write_bytes(b"not a database at all, just some bytes" * 10)

    with pytest.raises(ProjectFileError):
        CaptionStore(str(tmp_path))
