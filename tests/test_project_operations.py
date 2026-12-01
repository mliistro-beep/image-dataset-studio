# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Operazioni su disco della modalità avanzata: filtro dei concetti e correzioni sicure, senza perdere testo."""
import pytest

from dataset_studio.config import CAPTIONS_DIR, TAGS_DIR
from dataset_studio.project import operations
from dataset_studio.project.operations import apply_fixes, apply_omit_filter
from dataset_studio.project.project_file import Project
from dataset_studio.project.store import CaptionStore


def never_stop():
    return False


def write_tags(base, name, text):
    folder = base / TAGS_DIR
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")


def read_tags(base, name):
    return (base / TAGS_DIR / name).read_text(encoding="utf-8")


def test_filter_writes_the_filtered_text_and_keeps_the_full_one_in_the_database(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile")
    write_tags(tmp_path, "001.txt", "ohwx, solo")

    result = apply_omit_filter(str(tmp_path), Project(trigger_word="ohwx", omit_concepts=("smile",)), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl"
    assert read_tags(tmp_path, "001.txt") == "ohwx, solo"
    assert (result.changed, result.errors) == (1, [])
    with CaptionStore(str(tmp_path)) as store:
        assert tuple(store.get(TAGS_DIR, "000.txt") or ())[:2] == ("ohwx, 1girl, smile", "ohwx, 1girl")


def test_removing_a_concept_brings_its_tags_back_from_the_database(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile, hat")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile", "hat")), never_stop)

    apply_omit_filter(str(tmp_path), Project(omit_concepts=("hat",)), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, smile"


def test_a_text_edited_after_filtering_becomes_the_new_full_text(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, hat, smile")

    apply_omit_filter(str(tmp_path), Project(omit_concepts=()), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, hat, smile"


def test_a_failed_write_restores_the_previous_database_record(tmp_path, monkeypatch):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile, hat")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    def failing_write(path, text):
        raise OSError("disk full")
    monkeypatch.setattr(operations, "write_text_atomic", failing_write)
    result = apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile", "hat")), never_stop)

    assert [name for name, _ in result.errors] == ["000.txt"]
    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, hat"
    with CaptionStore(str(tmp_path)) as store:
        assert tuple(store.get(TAGS_DIR, "000.txt") or ())[:2] == ("ohwx, 1girl, smile, hat", "ohwx, 1girl, hat")


def test_a_crash_between_database_and_file_write_loses_nothing(tmp_path, monkeypatch):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile, hat")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    def crash(path, text):
        raise SystemExit("process killed")   # non si ripristina nulla: come un SIGKILL
    monkeypatch.setattr(operations, "write_text_atomic", crash)
    with pytest.raises(SystemExit):
        apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile", "hat")), never_stop)
    monkeypatch.undo()

    apply_omit_filter(str(tmp_path), Project(omit_concepts=()), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, smile, hat"


def test_a_text_that_cannot_be_encoded_is_reported_and_the_run_continues(tmp_path, monkeypatch):
    write_tags(tmp_path, "000.txt", "ohwx, smile, hat")
    write_tags(tmp_path, "001.txt", "ohwx, smile")
    real_write = operations.write_text_atomic

    def write(path, text):
        if path.endswith("000.txt"):
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "surrogates not allowed")
        real_write(path, text)
    monkeypatch.setattr(operations, "write_text_atomic", write)

    result = apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    assert [name for name, _ in result.errors] == ["000.txt"]
    assert read_tags(tmp_path, "001.txt") == "ohwx"
    with CaptionStore(str(tmp_path)) as store:
        assert store.get(TAGS_DIR, "000.txt") is None


def test_filter_skips_unreadable_files_and_reports_them(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, smile")
    (tmp_path / TAGS_DIR / "001.txt").write_bytes(b"\xff\xfe")

    result = apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    assert [name for name, _ in result.errors] == ["001.txt"]
    assert read_tags(tmp_path, "000.txt") == "ohwx"


def test_filter_stops_when_asked(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, smile")

    with pytest.raises(InterruptedError):
        apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), lambda: True)
    assert read_tags(tmp_path, "000.txt") == "ohwx, smile"


def test_filter_without_tags_folder_does_nothing(tmp_path):
    assert apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop).changed == 0


def test_fixes_rewrite_only_the_named_files(tmp_path):
    write_tags(tmp_path, "000.txt", "﻿ohwx,, 1girl, 1girl")
    write_tags(tmp_path, "001.txt", "ohwx,, solo")

    result = apply_fixes(str(tmp_path), TAGS_DIR, ["000.txt"], never_stop)

    assert (result.changed, result.errors) == (1, [])
    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl"
    assert read_tags(tmp_path, "001.txt") == "ohwx,, solo"


def test_fixes_on_a_filtered_file_keep_the_full_text_restorable(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, 1girl, smile")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    apply_fixes(str(tmp_path), TAGS_DIR, ["000.txt"], never_stop)
    apply_omit_filter(str(tmp_path), Project(omit_concepts=()), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, smile"


def test_fixes_on_captions_only_remove_the_bom(tmp_path):
    folder = tmp_path / CAPTIONS_DIR
    folder.mkdir()
    (folder / "000.txt").write_text("﻿ohwx, A girl,, smiling.", encoding="utf-8")

    apply_fixes(str(tmp_path), CAPTIONS_DIR, ["000.txt"], never_stop)

    assert (folder / "000.txt").read_text(encoding="utf-8") == "ohwx, A girl,, smiling."
