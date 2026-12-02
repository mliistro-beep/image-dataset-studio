# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Ricerca testuale (fase 6): immagini ordinate per somiglianza con la frase."""
import numpy as np
import pytest

from dataset_studio.project.text_search import clean_query, rank_images


def _unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_images_are_sorted_by_cosine_similarity_with_the_query():
    vectors = np.stack([_unit(1, 0), _unit(0, 1), _unit(1, 1)])

    hits = rank_images(_unit(1, 0.2), vectors, ["a.png", "b.png", "c.png"])

    assert [h.path for h in hits] == ["a.png", "c.png", "b.png"]
    assert hits[0].rank == 1 and hits[0].score == pytest.approx(float(_unit(1, 0.2) @ _unit(1, 0)))


def test_limit_keeps_the_best_hits():
    vectors = np.stack([_unit(1, 0), _unit(0, 1)])

    hits = rank_images(_unit(0, 1), vectors, ["a", "b"], limit=1)

    assert len(hits) == 1 and hits[0].path == "b" and hits[0].score == pytest.approx(1.0)


def test_no_images_gives_no_hits():
    assert rank_images(_unit(1, 0), np.zeros((0, 2), dtype=np.float32), []) == ()


def test_vectors_and_paths_must_match():
    with pytest.raises(ValueError):
        rank_images(_unit(1, 0), np.stack([_unit(1, 0)]), ["a", "b"])


@pytest.mark.parametrize("text, expected", [("  a  woman\nwith glasses ", "a woman with glasses"), ("   ", "")])
def test_queries_are_trimmed_to_one_line(text, expected):
    assert clean_query(text) == expected


def test_queries_are_lowercased_for_siglip():
    from dataset_studio.engines.siglip import prepare_texts
    assert prepare_texts(["A Woman Wearing GLASSES"]) == ["a woman wearing glasses"]
