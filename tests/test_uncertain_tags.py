# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Tag incerti (fase 4c): raccolta dalla fascia di WD14, verdetto di JoyCaption, modifiche ai .txt."""
import numpy as np
import pytest

from dataset_studio.project.uncertain_tags import (
    CONFIRM_MARGIN, REJECT_MARGIN, TagCheck, UncertainTag, collect_uncertain, edit_tags_text, plan_edits,
    tag_question, verdict,
)

TAGS = [
    {"name": "general", "category": "9"},
    {"name": "smile", "category": "0"},
    {"name": "blue_eyes", "category": "0"},
    {"name": "outdoors", "category": "0"},
    {"name": "hatsune_miku", "category": "4"},
    {"name": "long_hair", "category": "0"},
    {"name": "red_dress", "category": "0"},
]


def _probs(**values):
    probs = np.zeros(len(TAGS), dtype=np.float32)
    for name, value in values.items():
        probs[[t["name"] for t in TAGS].index(name)] = value
    return probs


def test_only_general_tags_inside_the_band_are_collected():
    probs = _probs(general=0.3, smile=0.3, blue_eyes=0.2, outdoors=0.46, hatsune_miku=0.3, long_hair=0.45,
                   red_dress=0.25)

    found = collect_uncertain("/d/000.jpg", "000.txt", probs, TAGS, "", ())

    assert [u.tag for u in found] == ["smile", "long_hair", "red_dress"]


def test_written_is_read_from_the_full_text_in_any_spelling():
    probs = _probs(smile=0.3, long_hair=0.4)

    found = collect_uncertain("/d/000.jpg", "000.txt", probs, TAGS, "1girl, Long Hair\n", ())

    assert {u.tag: u.written for u in found} == {"smile": False, "long_hair": True}


def test_omitted_concepts_and_the_trigger_are_never_checked():
    probs = _probs(smile=0.3, long_hair=0.4, red_dress=0.3)

    found = collect_uncertain("/d/000.jpg", "000.txt", probs, TAGS, "", ("long hair", "red_dress"))

    assert [u.tag for u in found] == ["smile"]


def test_the_question_uses_spaces():
    assert tag_question("blue_eyes") == "Does this image show blue eyes? Answer yes or no."


@pytest.mark.parametrize("margin, expected", [
    (CONFIRM_MARGIN, "yes"), (CONFIRM_MARGIN + 3, "yes"), (REJECT_MARGIN, "no"), (REJECT_MARGIN - 1, "no"),
    (0.0, "doubt"), (CONFIRM_MARGIN - 0.01, "doubt"), (REJECT_MARGIN + 0.01, "doubt"),
])
def test_verdict_thresholds(margin, expected):
    assert verdict(margin) == expected


def _check(written, margin, txt="000.txt", tag="smile"):
    return TagCheck(UncertainTag("/d/" + txt.replace(".txt", ".jpg"), txt, tag, 0.3, written), margin)


@pytest.mark.parametrize("written, margin, action, preselected", [
    (True, -8.0, "remove", True),
    (True, 0.0, "remove", False),
    (True, 4.0, None, False),
    (False, 4.0, "add", True),
    (False, 0.0, "add", False),
    (False, -8.0, None, False),
])
def test_action_follows_written_state_and_verdict(written, margin, action, preselected):
    check = _check(written, margin)

    assert check.action == action and check.preselected == preselected


def test_plan_edits_groups_by_file_and_skips_checks_without_action():
    checks = [_check(True, -8.0, "000.txt", "smile"), _check(False, 4.0, "000.txt", "outdoors"),
              _check(False, 4.0, "001.txt", "blue_eyes"), _check(True, 4.0, "001.txt", "long_hair")]

    assert plan_edits(checks) == {"000.txt": (("outdoors",), ("smile",)), "001.txt": (("blue_eyes",), ())}


def test_edit_removes_in_any_spelling_and_adds_with_spaces():
    text = "asx, 1girl, smile, long hair\n"

    assert edit_tags_text(text, ["blue_eyes"], ["Smile"]) == "asx, 1girl, long hair, blue eyes\n"


def test_edit_keeps_underscores_when_the_file_uses_them():
    assert edit_tags_text("1girl, long_hair", ["blue_eyes"], []) == "1girl, long_hair, blue_eyes"


def test_edit_does_not_duplicate_a_tag_already_present():
    assert edit_tags_text("1girl, blue eyes", ["blue_eyes"], []) == "1girl, blue eyes"


def test_edit_never_removes_the_trigger():
    assert edit_tags_text("asx, smile", [], ["asx", "smile"], keep=("asx",)) == "asx"


def test_edit_of_an_empty_file_writes_the_added_tags():
    assert edit_tags_text("", ["blue_eyes", "smile"], []) == "blue eyes, smile"


def test_edit_keeps_bom_and_windows_line_ending():
    text = "﻿1girl, smile\r\n"

    assert edit_tags_text(text, ["outdoors"], ["smile"]) == "﻿1girl, outdoors\r\n"


def test_edit_without_changes_returns_the_same_text():
    text = "1girl,  smile ,long hair"

    assert edit_tags_text(text, [], []) is text


def test_yes_no_margin_takes_the_best_spelling_of_each_answer():
    from dataset_studio.engines.vlm import yes_no_margin

    logits = [0.0, 5.0, 1.0, -2.0, 3.0]

    assert yes_no_margin(logits, [1, 4], [2, 3]) == 4.0


def _dataset(tmp_path, names_with_txt, names_without_txt=()):
    from PIL import Image

    from dataset_studio.config import TAGS_DIR
    original = tmp_path / "original_dataset"
    original.mkdir()
    (tmp_path / TAGS_DIR).mkdir()
    for name in tuple(names_with_txt) + tuple(names_without_txt):
        Image.new("RGB", (8, 8)).save(original / name)
    for name in names_with_txt:
        (tmp_path / TAGS_DIR / (name.rsplit(".", 1)[0] + ".txt")).write_text("1girl, long hair", encoding="utf-8")
    return str(tmp_path)


def test_collect_reads_only_images_with_a_txt_and_reports_unreadable_ones(tmp_path):
    from dataset_studio.project.uncertain_tags import collect_dataset
    base = _dataset(tmp_path, ["000.jpg", "001.jpg"], ["002.jpg"])
    texts = {"000.txt": "1girl, long hair", "001.txt": "1girl, long hair"}
    seen = []

    def probs_of(path):
        seen.append(path.rsplit("/", 1)[1])
        if path.endswith("001.jpg"):
            raise OSError("broken")
        return _probs(smile=0.3, long_hair=0.4)

    items, read, errors = collect_dataset(base, texts, probs_of, TAGS, ("ohwx",), lambda *a: None, lambda: False)

    assert seen == ["000.jpg", "001.jpg"] and read == 1
    assert [(u.txt, u.tag, u.written) for u in items] == [("000.txt", "smile", False), ("000.txt", "long_hair", True)]
    assert [(name, error) for name, error in errors] == [("001.jpg", "broken")]


def test_collect_stops_on_request(tmp_path):
    from dataset_studio.project.uncertain_tags import collect_dataset
    base = _dataset(tmp_path, ["000.jpg"])

    with pytest.raises(InterruptedError):
        collect_dataset(base, {"000.txt": ""}, lambda p: _probs(), TAGS, (), lambda *a: None, lambda: True)


def test_judge_asks_once_per_image_with_all_its_questions():
    from dataset_studio.project.uncertain_tags import judge_items
    items = [UncertainTag("/d/000.jpg", "000.txt", "smile", 0.3, False),
             UncertainTag("/d/000.jpg", "000.txt", "outdoors", 0.3, True),
             UncertainTag("/d/001.jpg", "001.txt", "smile", 0.3, False)]
    calls = []

    def margins_of(path, questions):
        calls.append((path, len(questions)))
        return [3.0] * len(questions)

    checks, errors = judge_items(items, margins_of, lambda *a: None, lambda: False)

    assert calls == [("/d/000.jpg", 2), ("/d/001.jpg", 1)]
    assert [c.item for c in checks] == items and {c.verdict for c in checks} == {"yes"} and errors == []


def test_judge_skips_an_unreadable_image_and_goes_on():
    from dataset_studio.project.uncertain_tags import judge_items
    items = [UncertainTag("/d/000.jpg", "000.txt", "smile", 0.3, False),
             UncertainTag("/d/001.jpg", "001.txt", "smile", 0.3, False)]

    def margins_of(path, questions):
        if path.endswith("000.jpg"):
            raise OSError("gone")
        return [-9.0]

    checks, errors = judge_items(items, margins_of, lambda *a: None, lambda: False)

    assert [c.item.txt for c in checks] == ["001.txt"] and errors == [("000.jpg", "gone")]


def test_judge_stops_on_request():
    from dataset_studio.project.uncertain_tags import judge_items
    items = [UncertainTag("/d/000.jpg", "000.txt", "smile", 0.3, False)]

    with pytest.raises(InterruptedError):
        judge_items(items, lambda p, q: [0.0], lambda *a: None, lambda: True)


def test_judge_refuses_answers_that_do_not_match_the_questions():
    from dataset_studio.project.uncertain_tags import judge_items
    items = [UncertainTag("/d/000.jpg", "000.txt", "smile", 0.3, False),
             UncertainTag("/d/000.jpg", "000.txt", "outdoors", 0.3, False)]

    with pytest.raises(RuntimeError):
        judge_items(items, lambda p, q: [3.0], lambda *a: None, lambda: False)


def test_tags_without_letters_are_not_checked():
    tags = TAGS + [{"name": "^_^", "category": "0"}]
    probs = np.append(_probs(smile=0.3), np.float32(0.3))

    assert [u.tag for u in collect_uncertain("/d/000.jpg", "000.txt", probs, tags, "", ())] == ["smile"]


@pytest.mark.parametrize("questions, minutes", [(0, 1), (10, 1), (1319, 16), (100, 2)])
def test_judge_time_estimate_is_in_whole_minutes_and_never_zero(questions, minutes):
    from dataset_studio.project.uncertain_tags import estimated_minutes

    assert estimated_minutes(questions) == minutes
