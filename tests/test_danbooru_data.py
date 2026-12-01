# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Dati Danbooru: costruzione del vocabolario dai CSV e cache JSON (senza rete)."""
import csv
import os

import pytest

from dataset_studio.danbooru import data
from dataset_studio.danbooru.vocab import TagSection

ALIASES = [("old_name", "new_name", "active"), ("gone", "other", "deleted")]
IMPLICATIONS = [("very_long_hair", "long_hair", "active")]
WIKI = [
    ("tag_group:eyes_tags", "h4. Iris\n\n* [[blue eyes]]\n", "False"),
    ("tag_group:glasses", "See [[Tag group:Eyewear]].", "False"),
    ("tag_group:old_group", "* [[red]]\n", "True"),
    ("blue_eyes", "A wiki page, not a tag group.", "False"),
]


def _write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _write_sources(folder):
    _write_csv(os.path.join(folder, "tag_aliases.csv"), ["antecedent_name", "consequent_name", "status"], ALIASES)
    _write_csv(os.path.join(folder, "tag_implications.csv"),
               ["antecedent_name", "consequent_name", "status"], IMPLICATIONS)
    _write_csv(os.path.join(folder, "wiki_pages.csv"), ["title", "body", "is_deleted"], WIKI)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    folder = tmp_path / "danbooru"
    monkeypatch.setattr(data, "VOCAB_DIR", str(folder))
    return folder


def test_build_vocabulary_reads_the_three_csv_files(tmp_path):
    _write_sources(tmp_path)
    vocab = data.build_vocabulary(str(tmp_path))
    assert vocab.aliases == {"old name": "new_name"}
    assert vocab.implications == {"very long hair": ("long_hair",)}
    # Pagine di rimando, cancellate o che non sono tag group restano fuori
    assert [g.id for g in vocab.groups] == ["eyes_tags"]
    assert vocab.groups[0].sections == (TagSection("Iris", ("blue_eyes",)),)


def _fake_download(calls):
    def ensure(url, path, file_desc, *args):
        calls.append(file_desc)
        source = os.path.join(os.path.dirname(path), "src")
        with open(os.path.join(source, file_desc), encoding="utf-8") as f, open(path, "w", encoding="utf-8") as out:
            out.write(f.read())
    return ensure


def test_load_vocabulary_downloads_builds_and_then_uses_the_cache(cache_dir, monkeypatch):
    os.makedirs(cache_dir / "src")
    _write_sources(cache_dir / "src")
    calls: list = []
    monkeypatch.setattr(data, "ensure_cached_file", _fake_download(calls))

    first = data.load_vocabulary(lambda *a: None, lambda m: None, lambda: False)
    assert sorted(calls) == ["tag_aliases.csv", "tag_implications.csv", "wiki_pages.csv"]
    # I CSV scaricati non servono più: resta solo il vocabolario (2 MB invece di 75)
    assert not os.path.exists(cache_dir / "wiki_pages.csv")

    calls.clear()
    second = data.load_vocabulary(lambda *a: None, lambda m: None, lambda: False)
    assert calls == []
    assert second == first


def test_load_vocabulary_rebuilds_a_corrupt_cache(cache_dir, monkeypatch):
    os.makedirs(cache_dir / "src")
    _write_sources(cache_dir / "src")
    (cache_dir / data.vocab_file_name()).write_text("{not json", encoding="utf-8")
    calls: list = []
    monkeypatch.setattr(data, "ensure_cached_file", _fake_download(calls))

    vocab = data.load_vocabulary(lambda *a: None, lambda m: None, lambda: False)
    assert vocab.aliases == {"old name": "new_name"}
    assert len(calls) == 3


def test_load_vocabulary_stops_between_files(cache_dir, monkeypatch):
    os.makedirs(cache_dir / "src")
    _write_sources(cache_dir / "src")
    calls: list = []
    monkeypatch.setattr(data, "ensure_cached_file", _fake_download(calls))

    with pytest.raises(InterruptedError):
        data.load_vocabulary(lambda *a: None, lambda m: None, lambda: len(calls) == 1)
    assert len(calls) == 1
    assert not os.path.exists(cache_dir / data.vocab_file_name())


def test_vocab_file_name_changes_with_the_dataset_revision():
    assert data.DATASET_REVISION[:12] in data.vocab_file_name()


def test_cached_vocabulary_never_downloads(cache_dir, monkeypatch):
    monkeypatch.setattr(data, "ensure_cached_file", lambda *a: pytest.fail("no download expected"))
    assert data.cached_vocabulary() is None

    os.makedirs(cache_dir / "src")
    _write_sources(cache_dir / "src")
    monkeypatch.setattr(data, "ensure_cached_file", _fake_download([]))
    built = data.load_vocabulary(lambda *a: None, lambda m: None, lambda: False)
    assert data.cached_vocabulary() == built


def test_a_failed_build_removes_the_sources_so_the_next_try_downloads_again(cache_dir, monkeypatch):
    os.makedirs(cache_dir / "src")
    _write_sources(cache_dir / "src")
    monkeypatch.setattr(data, "ensure_cached_file", _fake_download([]))
    monkeypatch.setattr(data, "build_vocabulary", lambda folder: (_ for _ in ()).throw(KeyError("title")))

    with pytest.raises(KeyError):
        data.load_vocabulary(lambda *a: None, lambda m: None, lambda: False)
    assert not os.path.exists(cache_dir / "wiki_pages.csv")
