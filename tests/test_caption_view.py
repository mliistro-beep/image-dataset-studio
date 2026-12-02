# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Righe e modifiche della scheda «Caption ↔ tag» (fase 5): solo la logica, senza widget."""
from dataset_studio.project.caption_tags import CaptionCheck, CaptionResult, Comparison
from dataset_studio.ui.caption_view import CaptionRow, caption_rows, plan_caption_edits


def _result():
    return CaptionResult("/d", (
        CaptionCheck("/d/o/000.png", "000.txt", "black hair", Comparison(
            ("black_hair", "sneakers"), ((("black_hair",), ("blonde hair",)),), ("sneakers",))),
    ), 0, ())


def test_every_row_can_be_applied_and_contradictions_come_first():
    rows = caption_rows(_result())

    assert [(r.kind, r.from_caption) for r in rows] == [("contradiction", ("black_hair",)), ("add", ("sneakers",))]


def test_a_ticked_contradiction_replaces_the_tags_with_the_caption():
    rows = caption_rows(_result())

    assert plan_caption_edits(rows) == {"000.txt": (("black_hair", "sneakers"), ("blonde hair",))}


def test_an_addition_alone_removes_nothing():
    row = CaptionRow("/d/o/000.png", "000.txt", "add", ("sneakers",), ())

    assert plan_caption_edits([row]) == {"000.txt": (("sneakers",), ())}
