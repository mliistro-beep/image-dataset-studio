# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Filtro dei concetti da omettere: toglie tag dalle righe di tag, non perde mai testo."""
from dataset_studio.project.omit_filter import (
    filter_tags_text, mentioned_concepts, resolve_full_text
)
from dataset_studio.project.store import CaptionRecord


def test_filter_removes_matching_tags_ignoring_case_and_underscores():
    text = "ohwx, 1girl, Blue_Eyes, smile, red hair"

    assert filter_tags_text(text, ("blue eyes", "red_hair")) == "ohwx, 1girl, smile"


def test_filter_leaves_a_line_untouched_when_nothing_matches():
    text = "ohwx,1girl ,  smile"

    assert filter_tags_text(text, ("blue eyes",)) == text


def test_filter_works_line_by_line_and_keeps_the_line_structure():
    text = "ohwx, 1girl, smile\nohwx, solo, smile\n"

    assert filter_tags_text(text, ("smile",)) == "ohwx, 1girl\nohwx, solo\n"


def test_filter_never_removes_the_protected_trigger_word():
    assert filter_tags_text("ohwx, smile", ("ohwx", "smile"), keep=("ohwx",)) == "ohwx"


def test_filter_matches_whole_tags_only():
    assert filter_tags_text("smile, smiley face, closed eyes", ("smile", "eyes")) == "smiley face, closed eyes"


def test_resolve_full_text_uses_the_stored_full_text_when_disk_holds_what_was_written():
    record = CaptionRecord(full_text="ohwx, 1girl, smile", written_text="ohwx, 1girl")

    assert resolve_full_text("ohwx, 1girl", record) == "ohwx, 1girl, smile"


def test_resolve_full_text_takes_the_disk_text_when_there_is_no_record():
    assert resolve_full_text("ohwx, 1girl, hat", None) == "ohwx, 1girl, hat"


def test_resolve_full_text_keeps_the_omitted_tags_after_an_edit_or_an_append():
    # L'utente (o Append, o Mass Edit) ha cambiato il filtrato: le sue modifiche valgono, i tag omessi restano
    record = CaptionRecord(full_text="ohwx, 1girl, smile, hat", written_text="ohwx, 1girl, hat")

    assert resolve_full_text("ohwx, 1girl, red dress", record) == "ohwx, 1girl, red dress, smile"


def test_resolve_full_text_takes_the_disk_text_when_the_line_count_changed():
    record = CaptionRecord(full_text="ohwx, smile", written_text="ohwx")

    assert resolve_full_text("ohwx, solo\nohwx, 1girl", record) == "ohwx, solo\nohwx, 1girl"


def test_resolve_full_text_survives_a_crash_before_the_new_filtered_text_reached_the_disk():
    # Il database ha già il nuovo filtrato, sul disco c'è ancora il precedente
    record = CaptionRecord(full_text="a, b, c", written_text="a", previous_text="a, c")

    assert resolve_full_text("a, c", record) == "a, b, c"


def test_filter_keeps_bom_and_windows_line_endings():
    assert filter_tags_text("﻿red hair, 1girl\r\nohwx, smile\r\n", ("red hair", "smile")) == "﻿1girl\r\nohwx\r\n"


def test_mentioned_concepts_finds_whole_words_in_natural_language():
    caption = "ohwx, A girl with Blue eyes smiles at the viewer, smiley sticker on her bag."

    assert mentioned_concepts(caption, ("blue_eyes", "smile", "hat")) == ("blue_eyes",)
