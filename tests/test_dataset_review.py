# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Varietà e qualità del dataset (modalità avanzata, fase 4b): logica pura e orchestrazione con modelli finti."""
import os

import numpy as np
import pytest
from PIL import Image, ImageFilter

from dataset_studio.config import ORIGINAL_DIR, TAGS_DIR
from dataset_studio.danbooru.vocab import TagGroup, TagSection, TagVocabulary
from dataset_studio.project.dataset_review import review_dataset, score_images
from dataset_studio.project.duplicates import DuplicateGroup, ScannedImage
from dataset_studio.project.image_quality import ImageQuality
from dataset_studio.project.quality import anime_label, quality_reports
from dataset_studio.project.variety import analyze_variety, composition_shares, mean_similarity

VOCAB = TagVocabulary(groups=(
    TagGroup("image_composition", "Image composition", (
        TagSection("View Angle", ("from_side", "from_behind", "from_above")),
        TagSection("Framing the body", ("portrait", "upper_body", "cowboy_shot", "full_body")),
    )),
    TagGroup("backgrounds", "Backgrounds", (TagSection("Colors", ("white_background", "black_background")),)),
))


def _image(name, width=1024, height=1024, sharpness=100.0, jpeg=None, sha=None) -> ScannedImage:
    quality = ImageQuality(width, height, sharpness, jpeg, 1000)
    return ScannedImage(f"/d/{name}", 0, sha or name, 0, quality)


def _codes(report):
    return [issue.code for issue in report.issues]


# ---------------------------------------------------------------------------
# Qualità
# ---------------------------------------------------------------------------

def test_resolution_below_512_is_an_alarm_and_below_1024_a_warning():
    images = [_image("a.png", 400, 2000), _image("b.png", 900, 1200), _image("c.png", 1024, 1536)]

    reports = {os.path.basename(r.image.path): r for r in quality_reports(images, {}, {}, "none")}

    assert _codes(reports["a.png"]) == ["low_res"]
    assert _codes(reports["b.png"]) == ["small"]
    assert _codes(reports["c.png"]) == []


def test_blur_is_relative_to_the_dataset_median():
    images = [_image(f"{i}.png", sharpness=s) for i, s in enumerate((300, 320, 310, 290, 50))]

    reports = quality_reports(images, {}, {}, "none")

    assert [_codes(r) for r in reports] == [[], [], [], [], ["blurry"]]


def test_blur_needs_a_few_images_to_have_a_median():
    images = [_image("a.png", sharpness=300), _image("b.png", sharpness=10)]

    assert all(not r.issues for r in quality_reports(images, {}, {}, "none"))


def test_strong_jpeg_compression_is_reported():
    images = [_image("a.jpg", jpeg=60), _image("b.jpg", jpeg=90), _image("c.png", jpeg=None)]

    assert [_codes(r) for r in quality_reports(images, {}, {}, "none")] == [["jpeg"], [], []]


def test_alarm_tags_come_from_the_matching_txt():
    images = [_image("001.png"), _image("002.png")]
    texts = {"001.txt": "1girl, Watermark, signature\nsolo", "002.txt": "1girl, smile"}

    reports = quality_reports(images, texts, {}, "none")

    assert _codes(reports[0]) == ["alarm_tags"]
    assert reports[0].issues[0].detail == "Watermark, signature"
    assert not reports[1].issues


def test_anime_scores_map_to_the_model_labels():
    assert anime_label(5.5) == "masterpiece"
    assert anime_label(3.5) == "good"
    assert anime_label(1.5) == "low"
    assert anime_label(0.2) == "worst"


def test_low_aesthetic_scores_are_reported_for_each_model():
    images = [_image("a.png"), _image("b.png")]
    anime = quality_reports(images, {}, {"/d/a.png": 1.0, "/d/b.png": 4.0}, "anime")
    photo = quality_reports(images, {}, {"/d/a.png": 3.0, "/d/b.png": 6.0}, "photo")

    assert [_codes(r) for r in anime] == [["low_aesthetic"], []]
    assert anime[0].aesthetic == 1.0 and anime[0].aesthetic_label == "worst"
    assert [_codes(r) for r in photo] == [["low_aesthetic"], []]
    assert photo[1].aesthetic_label == ""


# ---------------------------------------------------------------------------
# Varietà
# ---------------------------------------------------------------------------

def _texts(*lines):
    return {f"{i:03d}.txt": line for i, line in enumerate(lines)}


def test_a_framing_in_most_images_is_dominant():
    texts = _texts(*(["1girl, upper_body, white_background"] * 8 + ["1girl, full_body"] * 2))

    sections = {s.ref: s for s in composition_shares(texts, VOCAB, "style")}

    framing = sections["image_composition/Framing the body"]
    assert framing.dominant == "upper_body"
    assert framing.counts == (("upper_body", 8), ("full_body", 2))
    assert sections["backgrounds"].dominant == "white_background"
    assert sections["image_composition/View Angle"].counts == ()


def test_missing_framings_are_listed_only_for_character_and_person():
    texts = _texts("1girl, upper_body", "1girl, portrait", "1girl, upper_body")

    character = {s.ref: s for s in composition_shares(texts, VOCAB, "character")}
    style = {s.ref: s for s in composition_shares(texts, VOCAB, "style")}

    assert character["image_composition/Framing the body"].missing == ("cowboy_shot", "full_body")
    assert style["image_composition/Framing the body"].missing == ()
    assert character["image_composition/Framing the body"].dominant is None   # 2 su 3 è sotto il 70%


def test_composition_without_vocabulary_is_empty():
    assert composition_shares(_texts("upper_body"), None, "character") == ()


def test_mean_similarity_matches_the_pairwise_average():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(6, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ vectors.T
    expected = (scores.sum() - np.trace(scores)) / (6 * 5)

    assert mean_similarity(vectors) == pytest.approx(expected, abs=1e-5)
    assert mean_similarity(vectors[:1]) is None
    assert mean_similarity(None) is None


def test_a_style_dataset_of_very_similar_images_is_tied_to_one_subject():
    base = np.ones((4, 8), dtype=np.float32) + np.eye(4, 8, dtype=np.float32) * 0.1
    close = base / np.linalg.norm(base, axis=1, keepdims=True)
    varied = np.eye(4, 8, dtype=np.float32)
    images = [_image(f"{i}.png") for i in range(4)]

    assert analyze_variety(images, close, (), {}, VOCAB, "style").single_subject
    assert not analyze_variety(images, varied, (), {}, VOCAB, "style").single_subject
    assert not analyze_variety(images, close, (), {}, VOCAB, "character").single_subject


def test_variety_keeps_the_repeated_shots():
    images = [_image("a.png"), _image("b.png", sha="a.png")]
    group = DuplicateGroup("exact", tuple(images), images[0].path)

    report = analyze_variety(images, None, (group,), {}, VOCAB, "style")

    assert report.repeated == (group,) and report.mean_similarity is None and not report.single_subject


# ---------------------------------------------------------------------------
# Orchestrazione
# ---------------------------------------------------------------------------

def _pattern(seed, size=(1024, 1024)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).resize(size, Image.Resampling.NEAREST)


def _dataset(tmp_path):
    original, tags = tmp_path / ORIGINAL_DIR, tmp_path / TAGS_DIR
    original.mkdir()
    tags.mkdir()
    _pattern(0).save(original / "001.png")
    _pattern(0).save(original / "002.png")                                     # copia identica
    _pattern(1).filter(ImageFilter.GaussianBlur(8)).save(original / "003.png")
    _pattern(2, (400, 400)).save(original / "004.png")
    _pattern(3).save(original / "005.png")
    (tags / "001.txt").write_text("1girl, upper_body", encoding="utf-8")
    (tags / "003.txt").write_text("1girl, watermark", encoding="utf-8")
    return tmp_path


def test_review_without_models_measures_quality_and_repeated_shots(tmp_path):
    base = _dataset(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in (base / ORIGINAL_DIR).iterdir()}

    result = review_dataset(str(base), "character", VOCAB, None, None, "", None, "none",
                            lambda *a: None, lambda: False)

    by_name = {os.path.basename(r.image.path): _codes(r) for r in result.quality}
    assert by_name["004.png"] == ["low_res"]
    assert "alarm_tags" in by_name["003.png"]
    assert [g.kind for g in result.variety.repeated] == ["exact"]
    assert result.variety.images == 2   # immagini con un .txt
    assert {p: p.stat().st_mtime_ns for p in (base / ORIGINAL_DIR).iterdir()} == before


def test_review_scores_every_image_with_the_aesthetic_model(tmp_path):
    base = _dataset(tmp_path)
    calls = []

    def scorer(images):
        calls.append(len(images))
        return np.full(len(images), 1.0, dtype=np.float32)

    result = review_dataset(str(base), "style", VOCAB, None, None, "", lambda: scorer, "anime",
                            lambda *a: None, lambda: False)

    assert sum(calls) == 5
    assert all(r.aesthetic == 1.0 and "low_aesthetic" in _codes(r) for r in result.quality)


def test_review_with_embeddings_computes_the_mean_similarity(tmp_path):
    base = _dataset(tmp_path)

    def embed(images):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(images), 1))

    result = review_dataset(str(base), "style", VOCAB, embed, None, "m", None, "none",
                            lambda *a: None, lambda: False)

    assert result.variety.mean_similarity == pytest.approx(1.0)
    assert result.variety.single_subject


def test_review_can_be_stopped(tmp_path):
    base = _dataset(tmp_path)

    with pytest.raises(InterruptedError):
        review_dataset(str(base), "style", VOCAB, None, None, "", None, "none", lambda *a: None, lambda: True)


def test_unreadable_images_are_skipped_by_the_scorer(tmp_path):
    good, bad = tmp_path / "a.png", tmp_path / "b.png"
    _pattern(0, (64, 64)).save(good)
    bad.write_bytes(b"not an image")

    scores, errors = score_images([str(good), str(bad)], lambda imgs: np.arange(len(imgs), dtype=np.float32),
                                  lambda *a: None, lambda: False)

    assert scores == {str(good): 0.0}
    assert [path for path, _ in errors] == [str(bad)]
