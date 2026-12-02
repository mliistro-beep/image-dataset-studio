# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Operazioni su disco della modalità avanzata: filtro dei concetti e correzioni sicure, senza perdere testo."""
import pytest

from dataset_studio.config import CAPTIONS_DIR, TAGS_DIR
from dataset_studio.project import operations
from dataset_studio.danbooru.vocab import TagGroup, TagSection, TagVocabulary
from dataset_studio.project.concepts import with_group_tags
from dataset_studio.project.operations import apply_fixes, apply_omit_filter, apply_strip_implied, apply_tag_edits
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


VOCAB = TagVocabulary(aliases={"old hat": "new_hat"}, implications={"very long hair": ("long_hair",)})


def test_fixes_replace_aliases_in_the_file_and_in_the_full_text(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, old_hat, smile")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("smile",)), never_stop)

    apply_fixes(str(tmp_path), TAGS_DIR, ["000.txt"], never_stop, vocab=VOCAB)

    assert read_tags(tmp_path, "000.txt") == "ohwx, new_hat"
    apply_omit_filter(str(tmp_path), Project(), never_stop)
    assert read_tags(tmp_path, "000.txt") == "ohwx, new_hat, smile"


def test_strip_implied_removes_redundant_tags_on_request(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, long_hair, very_long_hair")
    write_tags(tmp_path, "001.txt", "ohwx, long_hair")

    result = apply_strip_implied(str(tmp_path), ["000.txt", "001.txt"], VOCAB, ("ohwx",), never_stop)

    assert (result.changed, result.errors) == (1, [])
    assert read_tags(tmp_path, "000.txt") == "ohwx, very_long_hair"
    assert read_tags(tmp_path, "001.txt") == "ohwx, long_hair"


def test_with_group_tags_adds_the_tags_of_the_chosen_groups_to_the_concepts():
    vocab = TagVocabulary(groups=(TagGroup("hair_color", "Hair color", (TagSection("", ("red_hair",)),)),))
    project = Project(omit_concepts=("smile",), omit_groups=("hair_color",))

    assert with_group_tags(project, vocab).omit_concepts == ("smile", "red_hair")
    assert with_group_tags(project, None) == project


def test_with_group_tags_also_matches_the_aliases_of_the_omitted_concepts():
    vocab = TagVocabulary(aliases={"gold hair": "blonde_hair", "foo": "bar"})
    project = Project(omit_concepts=("blonde hair", "foo"), omit_groups=())

    concepts = with_group_tags(project, vocab).omit_concepts

    assert {"blonde hair", "gold hair", "foo", "bar"} <= set(concepts)


def test_tag_edits_add_and_remove_per_file(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile")
    write_tags(tmp_path, "001.txt", "ohwx, solo")

    result = apply_tag_edits(str(tmp_path), {"000.txt": (("blue_eyes",), ("smile",)), "001.txt": ((), ("ohwx",))},
                             ("ohwx",), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, blue eyes"
    assert read_tags(tmp_path, "001.txt") == "ohwx, solo"
    assert (result.changed, result.errors) == (1, [])


def test_tag_edits_on_a_filtered_file_change_the_full_text_too(tmp_path):
    write_tags(tmp_path, "000.txt", "ohwx, 1girl, smile, hat")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("hat",)), never_stop)

    apply_tag_edits(str(tmp_path), {"000.txt": (("outdoors",), ("smile",))}, (), never_stop)
    apply_omit_filter(str(tmp_path), Project(omit_concepts=()), never_stop)

    assert read_tags(tmp_path, "000.txt") == "ohwx, 1girl, hat, outdoors"


def test_tag_edits_report_a_missing_file_and_go_on(tmp_path):
    write_tags(tmp_path, "001.txt", "1girl")

    result = apply_tag_edits(str(tmp_path), {"000.txt": (("smile",), ()), "001.txt": (("smile",), ())}, (),
                             never_stop)

    assert read_tags(tmp_path, "001.txt") == "1girl, smile"
    assert result.changed == 1 and [name for name, _ in result.errors] == ["000.txt"]


def test_tag_edits_stop_before_the_next_file(tmp_path):
    write_tags(tmp_path, "000.txt", "1girl")

    with pytest.raises(InterruptedError):
        apply_tag_edits(str(tmp_path), {"000.txt": (("smile",), ())}, (), lambda: True)
    assert read_tags(tmp_path, "000.txt") == "1girl"


def test_tag_edits_skip_a_file_changed_after_the_check(tmp_path):
    import os
    write_tags(tmp_path, "000.txt", "1girl")
    write_tags(tmp_path, "001.txt", "1girl")
    seen = {n: os.stat(tmp_path / TAGS_DIR / n).st_mtime_ns for n in ("000.txt", "001.txt")}
    write_tags(tmp_path, "000.txt", "1girl, edited by hand")
    os.utime(tmp_path / TAGS_DIR / "000.txt", ns=(seen["000.txt"] + 10**9, seen["000.txt"] + 10**9))

    result = apply_tag_edits(str(tmp_path), {"000.txt": (("smile",), ()), "001.txt": (("smile",), ())}, (),
                             never_stop, seen)

    assert read_tags(tmp_path, "000.txt") == "1girl, edited by hand"
    assert read_tags(tmp_path, "001.txt") == "1girl, smile"
    assert result.changed == 1 and [name for name, _ in result.errors] == ["000.txt"]


def test_tag_file_mtimes_skips_missing_files(tmp_path):
    from dataset_studio.project.operations import tag_file_mtimes
    (tmp_path / TAGS_DIR).mkdir(exist_ok=True)
    (tmp_path / TAGS_DIR / "000.txt").write_text("smile", encoding="utf-8")

    mtimes = tag_file_mtimes(str(tmp_path), ["000.txt", "gone.txt"])

    assert list(mtimes) == ["000.txt"] and mtimes["000.txt"] == (tmp_path / TAGS_DIR / "000.txt").stat().st_mtime_ns
