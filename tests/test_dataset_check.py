# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Controllo del dataset (modalità avanzata): problemi trovati e correzioni meccaniche."""
import pytest
from PIL import Image

from dataset_studio.config import CAPTIONS_DIR, ORIGINAL_DIR, TAGS_DIR
from dataset_studio.project.dataset_check import (
    MAX_CAPTION_TOKENS, Issue, check_folder, check_text, fix_text, strip_implied_text
)
from dataset_studio.danbooru.vocab import TagVocabulary
from dataset_studio.project.project_file import Project

PROJECT = Project(lora_type="character", trigger_word="ohwx", omit_concepts=("blue eyes",))


def codes(issues):
    return sorted(i.code for i in issues)


def test_clean_tag_text_has_no_issues():
    assert check_text("000.txt", "ohwx, 1girl, smile", TAGS_DIR, PROJECT) == []


def test_tag_text_problems_are_reported_and_marked_fixable_when_mechanical():
    issues = check_text("000.txt", "﻿ohwx, 1girl,, smile, 1girl, blue_eyes", TAGS_DIR, PROJECT)

    assert codes(issues) == ["bom", "duplicate_tags", "messy_separators", "omitted_concept_present"]
    assert {i.code: i.fixable for i in issues} == {
        "bom": True, "duplicate_tags": True, "messy_separators": True, "omitted_concept_present": False}
    assert next(i for i in issues if i.code == "duplicate_tags").detail == "1girl"


def test_missing_trigger_is_reported_per_file_not_fixed():
    issues = check_text("000.txt", "1girl, ohwx\nohwx, solo", TAGS_DIR, PROJECT)

    assert [(i.code, i.fixable) for i in issues] == [("missing_trigger", False)]


def test_caption_trigger_may_be_followed_by_other_words_in_the_prefix():
    project = Project(trigger_word="sks")

    assert check_text("000.txt", "sks woman, A photo of a woman.", CAPTIONS_DIR, project) == []
    assert codes(check_text("000.txt", "sksx, A photo.", CAPTIONS_DIR, project)) == ["missing_trigger"]


def test_windows_line_endings_are_not_messy_separators():
    assert check_text("000.txt", "ohwx, 1girl\r\nohwx, solo\r\n", TAGS_DIR, PROJECT) == []


def test_fix_text_keeps_windows_line_endings():
    assert fix_text("ohwx,, 1girl\r\nohwx, solo, solo\r\n", TAGS_DIR) == "ohwx, 1girl\r\nohwx, solo\r\n"


def test_check_folder_stops_when_asked(tmp_path):
    base = make_dataset(tmp_path)

    with pytest.raises(InterruptedError):
        check_folder(str(base), TAGS_DIR, PROJECT, should_stop=lambda: True)


def test_no_trigger_check_when_the_project_has_no_trigger():
    assert check_text("000.txt", "1girl", TAGS_DIR, Project()) == []


def test_empty_text_is_reported():
    assert codes(check_text("000.txt", " \n", TAGS_DIR, PROJECT)) == ["empty_txt"]


def test_natural_language_caption_reports_omitted_concepts_but_not_tag_rules():
    caption = "ohwx, A girl with blue eyes, smiling,, happy, happy."

    assert codes(check_text("000.txt", caption, CAPTIONS_DIR, PROJECT)) == ["omitted_concept_mentioned"]


def test_overly_long_caption_is_reported():
    caption = "ohwx, " + "word " * (MAX_CAPTION_TOKENS * 2)

    assert "too_long" in codes(check_text("000.txt", caption, CAPTIONS_DIR, PROJECT))


def test_fix_text_removes_bom_duplicates_and_messy_separators_only():
    assert fix_text("﻿ ohwx,1girl,, smile ,1girl, Smile\n,solo,\n", TAGS_DIR) == "ohwx, 1girl, smile\nsolo\n"


def test_fix_text_on_captions_only_removes_the_bom():
    assert fix_text("﻿ohwx, A girl,, smiling.", CAPTIONS_DIR) == "ohwx, A girl,, smiling."


def make_dataset(tmp_path):
    original = tmp_path / ORIGINAL_DIR
    tags = tmp_path / TAGS_DIR
    original.mkdir()
    tags.mkdir()
    for name in ("000.png", "001.png"):
        Image.new("RGB", (4, 4)).save(original / name)
    (tags / "000.txt").write_text("ohwx, 1girl", encoding="utf-8")
    (tags / "005.txt").write_text("ohwx, solo", encoding="utf-8")
    (tags / "002.txt").write_bytes(b"\xff\xfe broken")
    return tmp_path


def test_check_folder_matches_original_images_with_target_texts(tmp_path):
    base = make_dataset(tmp_path)

    issues = check_folder(str(base), TAGS_DIR, PROJECT)

    assert [(i.name, i.code) for i in issues] == [
        ("001.png", "missing_txt"), ("002.txt", "orphan_txt"), ("002.txt", "unreadable"), ("005.txt", "orphan_txt")]
    assert all(isinstance(i, Issue) and i.folder == TAGS_DIR for i in issues)


def test_check_folder_skips_a_target_folder_not_created_yet(tmp_path):
    # Chi usa solo i tag non deve vedere ogni immagine segnalata come "senza .txt" in dataset_captions
    base = make_dataset(tmp_path)

    assert check_folder(str(base), CAPTIONS_DIR, PROJECT) == []


VOCAB = TagVocabulary(
    aliases={"old hat": "new_hat", "miku": "hatsune_miku"},
    implications={"very long hair": ("long_hair",)},
)


def test_aliased_tags_are_reported_as_fixable_and_the_trigger_is_left_alone():
    project = Project(trigger_word="miku")
    issues = check_text("000.txt", "miku, old_hat, smile", TAGS_DIR, project, VOCAB)

    assert [(i.code, i.detail, i.fixable) for i in issues] == [("aliased_tags", "old_hat → new_hat", True)]


def test_implied_tags_are_reported_but_not_fixed_automatically():
    issues = check_text("000.txt", "ohwx, long hair, very long hair", TAGS_DIR, PROJECT, VOCAB)

    assert [(i.code, i.detail, i.fixable) for i in issues] == [("implied_tags", "long hair", False)]


def test_vocabulary_rules_do_not_apply_to_natural_language_captions():
    assert check_text("000.txt", "ohwx, a girl with an old hat", CAPTIONS_DIR, PROJECT, VOCAB) == []


def test_fix_text_replaces_aliases_then_drops_the_duplicates_they_create():
    text = "miku, old hat, new hat, smile\r\nold_hat"

    assert fix_text(text, TAGS_DIR, VOCAB, keep=("miku",)) == "miku, new hat, smile\r\nnew_hat"


def test_strip_implied_text_removes_only_redundant_tags():
    text = "ohwx, long_hair, very_long_hair\n\nsmile"

    assert strip_implied_text(text, VOCAB, keep=("ohwx",)) == "ohwx, very_long_hair\n\nsmile"


def test_fix_text_writes_aliases_in_the_style_of_the_line():
    vocab = TagVocabulary(aliases={"longhair": "long_hair"})

    assert fix_text("1girl, blue eyes, longhair", TAGS_DIR, vocab) == "1girl, blue eyes, long hair"


def test_the_trigger_is_never_reported_as_an_omitted_concept():
    project = Project(trigger_word="ohwx", omit_concepts=("ohwx", "smile"))

    issues = check_text("000.txt", "ohwx, smile", TAGS_DIR, project)

    assert [(i.code, i.detail) for i in issues] == [("omitted_concept_present", "smile")]
