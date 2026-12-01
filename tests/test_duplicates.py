# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Duplicati tra cartelle: qualità dell'immagine, raggruppamento, copia delle immagini tenute (logica pura)."""
import io
import os

import numpy as np
import pytest
from PIL import Image, ImageFilter

from dataset_studio.project.duplicates import (
    ScannedImage, check_output_dir, copy_plan, find_duplicates, plan_copy,
)
from dataset_studio.project.image_quality import (
    ImageQuality, dhash, estimate_jpeg_quality, file_sha256, measure_quality, quality_rank,
)


def _pattern(size=(256, 256), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize(size, Image.Resampling.NEAREST)


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


def test_jpeg_quality_is_estimated_from_the_quantization_tables():
    img = _pattern()
    high, low = estimate_jpeg_quality(_jpeg(img, 90)), estimate_jpeg_quality(_jpeg(img, 40))
    assert high is not None and abs(high - 90) <= 2
    assert low is not None and abs(low - 40) <= 2
    assert estimate_jpeg_quality(img) is None   # non è un JPEG


def test_a_blurred_copy_is_less_sharp():
    img = _pattern()
    sharp = measure_quality(img, 1000).sharpness
    blurred = measure_quality(img.filter(ImageFilter.GaussianBlur(4)), 1000).sharpness
    assert blurred < sharp / 2


def test_dhash_is_stable_for_resized_copies_and_different_for_other_images():
    img = _pattern()
    same = dhash(img.resize((128, 128)))
    assert bin(dhash(img) ^ same).count("1") <= 4
    assert bin(dhash(img) ^ dhash(_pattern(seed=1))).count("1") > 16


def test_quality_rank_prefers_resolution_then_compression_then_sharpness():
    big = ImageQuality(2000, 2000, sharpness=10.0, jpeg_quality=80, file_size=1)
    small = ImageQuality(1000, 1000, sharpness=99.0, jpeg_quality=None, file_size=1)
    lossless = ImageQuality(2000, 2000, sharpness=10.0, jpeg_quality=None, file_size=1)
    assert quality_rank(big) > quality_rank(small)
    assert quality_rank(lossless) > quality_rank(big)


def test_file_sha256(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    assert file_sha256(str(path)).startswith("ba7816bf")


def _scanned(path, folder, sha="x", hash_=0x0F0F0F0F0F0F0F0F, pixels=100, sharp=1.0):
    return ScannedImage(path, folder, sha, hash_, ImageQuality(pixels, 1, sharp, None, 1))


def test_exact_near_and_similar_groups():
    images = [
        _scanned("a/1.png", 0, sha="s1", hash_=0b0000),
        _scanned("b/1.png", 1, sha="s1", hash_=0b0000, pixels=200),        # copia identica di a/1
        _scanned("a/2.png", 0, sha="s2", hash_=0xFF00),
        _scanned("b/2.png", 1, sha="s3", hash_=0xFF01, pixels=300),        # quasi uguale ad a/2
        _scanned("a/3.png", 0, sha="s4", hash_=0x0FF0F0F0F0F0F0F0),
        _scanned("b/3.png", 1, sha="s5", hash_=0x5555555555555555),        # simile ad a/3 solo per l'embedding
        _scanned("a/4.png", 0, sha="s6", hash_=0x00FF00FF00FF00FF),        # nessun duplicato
    ]
    vectors = np.eye(7, dtype=np.float32)
    vectors[5] = vectors[4] * 0.96 + vectors[6] * 0.28
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    groups = find_duplicates(images, vectors, similar_threshold=0.93)

    summary = sorted((g.kind, tuple(m.path for m in g.members), g.keep) for g in groups)
    assert summary == [
        ("exact", ("a/1.png", "b/1.png"), "b/1.png"),
        ("near", ("a/2.png", "b/2.png"), "b/2.png"),
        ("similar", ("a/3.png", "b/3.png"), "a/3.png"),
    ]


def test_without_embeddings_only_exact_and_near_groups():
    images = [_scanned("a/3.png", 0, sha="s4", hash_=0), _scanned("b/3.png", 1, sha="s5", hash_=0x5555555555555555)]
    assert find_duplicates(images, None) == ()


def test_plan_copy_keeps_singles_and_the_chosen_members(tmp_path):
    images = [_scanned("a/1.png", 0, sha="s1"), _scanned("b/1.png", 1, sha="s1"),
              _scanned("a/2.png", 0, sha="s2", hash_=0x5555555555555555)]
    groups = find_duplicates(images, None)

    plan = plan_copy(images, groups, {0: {"b/1.png"}}, str(tmp_path / "out"))

    assert plan == [("b/1.png", str(tmp_path / "out" / "1.png")), ("a/2.png", str(tmp_path / "out" / "2.png"))]


def test_plan_copy_renames_files_with_the_same_name(tmp_path):
    images = [_scanned("a/1.png", 0, sha="s1"), _scanned("b/1.png", 1, sha="s2")]

    plan = plan_copy(images, (), {}, str(tmp_path))

    assert [os.path.basename(dst) for _, dst in plan] == ["1.png", "1_2.png"]


def test_output_dir_must_be_new_or_empty_and_outside_the_sources(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.png").write_bytes(b"x")

    assert check_output_dir(str(tmp_path / "new"), [str(a)]) is None
    assert check_output_dir(str(a), [str(a)]) == "inside_source"
    assert check_output_dir(str(a / "sub"), [str(a)]) == "inside_source"
    assert check_output_dir(str(tmp_path / "full"), [str(a)]) == "not_empty"


def test_copy_plan_copies_without_overwriting(tmp_path):
    src = tmp_path / "src.png"
    src.write_bytes(b"data")
    out = tmp_path / "out"

    result = copy_plan([(str(src), str(out / "1.png"))], lambda: False)

    assert result.copied == 1 and (out / "1.png").read_bytes() == b"data"
    with pytest.raises(FileExistsError):
        copy_plan([(str(src), str(out / "1.png"))], lambda: False)


def test_copy_plan_stops(tmp_path):
    src = tmp_path / "src.png"
    src.write_bytes(b"data")
    with pytest.raises(InterruptedError):
        copy_plan([(str(src), str(tmp_path / "o" / "1.png"))], lambda: True)


def test_scan_folders_measures_images_uses_the_cache_and_skips_broken_files(tmp_path):
    from dataset_studio.project.duplicate_scan import scan_folders
    from dataset_studio.project.embedding_cache import EmbeddingCache

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _pattern().save(a / "1.png")
    _pattern().save(b / "1.png")
    _pattern(seed=2).convert("RGBA").save(b / "2.png")
    (b / "broken.jpg").write_bytes(b"not an image")
    embedded = []

    def embed(images):
        embedded.append(len(images))
        return np.ones((len(images), 4), dtype=np.float32) / 2.0

    with EmbeddingCache(str(tmp_path / "cache.sqlite")) as cache:
        result = scan_folders([str(a), str(b)], embed, cache, "m", lambda *a: None, lambda: False)
        again = scan_folders([str(a), str(b)], embed, cache, "m", lambda *a: None, lambda: False)

    assert [(os.path.basename(i.path), i.folder) for i in result.images] == [("1.png", 0), ("1.png", 1), ("2.png", 1)]
    assert [os.path.basename(p) for p, _ in result.errors] == ["broken.jpg"]
    assert result.vectors is not None and result.vectors.shape == (3, 4)
    # Due immagini identiche: un solo embedding; alla seconda scansione nessuno (tutto in cache)
    assert embedded == [2]
    assert again.vectors is not None and np.allclose(again.vectors, result.vectors, atol=1e-3)


def test_scan_folders_without_embedder_and_with_stop(tmp_path):
    from dataset_studio.project.duplicate_scan import scan_folders

    _pattern().save(tmp_path / "1.png")
    result = scan_folders([str(tmp_path)], None, None, "m", lambda *a: None, lambda: False)
    assert result.vectors is None and len(result.images) == 1
    with pytest.raises(InterruptedError):
        scan_folders([str(tmp_path)], None, None, "m", lambda *a: None, lambda: True)


def test_similar_groups_do_not_chain_through_intermediate_images():
    # a~b e b~c ma a e c non si somigliano: non devono finire tutti nello stesso gruppo
    images = [_scanned(f"a/{i}.png", 0, sha=f"s{i}", hash_=h) for i, h in
              enumerate((0x0F0F0F0F0F0F0F0F, 0x3C3C3C3C3C3C3C3C, 0x5A5A5A5A5A5A5A5A))]
    vectors = np.array([[1.0, 0.0], [0.94, 0.34], [0.77, 0.64]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    groups = find_duplicates(images, vectors, similar_threshold=0.93)

    assert [tuple(m.path for m in g.members) for g in groups] == [("a/0.png", "a/1.png")]


def test_flat_images_are_not_near_duplicates_of_each_other():
    images = [_scanned("a/black.png", 0, sha="s1", hash_=0), _scanned("a/white.png", 0, sha="s2", hash_=0)]
    assert find_duplicates(images, None) == ()


def test_find_duplicates_can_be_stopped():
    images = [_scanned(f"a/{i}.png", 0, sha=f"s{i}", hash_=0x0F0F0F0F0F0F0F0F + i) for i in range(3)]
    with pytest.raises(InterruptedError):
        find_duplicates(images, None, should_stop=lambda: True)


def test_copy_plan_refuses_destinations_inside_a_source(tmp_path):
    src = tmp_path / "a"
    src.mkdir()
    (src / "1.png").write_bytes(b"x")
    with pytest.raises(ValueError):
        copy_plan([(str(src / "1.png"), str(src / "sub" / "1.png"))], lambda: False, sources=[str(src)])
    assert not (src / "sub").exists()


def test_output_dir_containing_a_source_is_refused(tmp_path):
    source = tmp_path / "parent" / "a"
    source.mkdir(parents=True)
    assert check_output_dir(str(tmp_path / "parent"), [str(source)]) == "contains_source"


def test_copy_plan_skips_files_changed_after_the_scan(tmp_path):
    src = tmp_path / "src.png"
    src.write_bytes(b"data")
    stamp = os.stat(src)
    expected = {str(src): (stamp.st_size, stamp.st_mtime_ns)}
    src.write_bytes(b"changed!")

    result = copy_plan([(str(src), str(tmp_path / "out" / "1.png"))], lambda: False, expected=expected)

    assert (result.copied, result.skipped) == (0, (str(src),))
    assert not (tmp_path / "out" / "1.png").exists()


def test_scan_survives_unexpected_decoder_errors(tmp_path, monkeypatch):
    from dataset_studio.project import duplicate_scan

    _pattern().save(tmp_path / "1.png")
    _pattern(seed=3).save(tmp_path / "2.png")
    real_open = duplicate_scan._open

    def flaky(path):
        if path.endswith("1.png"):
            raise SyntaxError("broken PNG file")
        return real_open(path)

    monkeypatch.setattr(duplicate_scan, "_open", flaky)
    result = duplicate_scan.scan_folders([str(tmp_path)], None, None, "m", lambda *a: None, lambda: False)

    assert [os.path.basename(i.path) for i in result.images] == ["2.png"]
    assert result.folders == (str(tmp_path),)


def test_a_cached_vector_with_the_wrong_length_is_recomputed(tmp_path):
    from dataset_studio.project.duplicate_scan import scan_folders
    from dataset_studio.project.embedding_cache import EmbeddingCache
    from dataset_studio.project.image_quality import file_sha256 as sha

    _pattern().save(tmp_path / "1.png")
    _pattern(seed=4).save(tmp_path / "2.png")
    with EmbeddingCache(str(tmp_path / "cache.sqlite")) as cache:
        cache.put_many("m", {sha(str(tmp_path / "1.png")): np.ones(3, dtype=np.float32)})   # vettore rovinato
        result = scan_folders([str(tmp_path)], lambda imgs: np.ones((len(imgs), 4), np.float32) / 2, cache, "m",
                              lambda *a: None, lambda: False)

    assert result.vectors is not None and result.vectors.shape == (2, 4)
