# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Elenco dei tagger WD: i v3 hanno un commit fisso e i file si scaricano da quel commit."""
import re

from dataset_studio.config import AVAILABLE_MODELS
from dataset_studio.engines import wd14

V3_REPOS = {
    "SmilingWolf/wd-swinv2-tagger-v3",
    "SmilingWolf/wd-vit-large-tagger-v3",
    "SmilingWolf/wd-eva02-large-tagger-v3",
}


def test_v3_taggers_are_listed_with_a_pinned_commit():
    by_repo = {info["repo"]: info for info in AVAILABLE_MODELS.values()}
    assert V3_REPOS <= set(by_repo)
    for repo in V3_REPOS:
        assert re.fullmatch(r"[0-9a-f]{40}", by_repo[repo]["revision"]), repo
        assert by_repo[repo]["size"] == 448


def test_v2_taggers_keep_their_settings_keys():
    # Le chiavi sono salvate nei settings come "last_model": non vanno rinominate
    assert "WD14 SwinV2 (Ottimo per Anima/Anime)" in AVAILABLE_MODELS
    assert AVAILABLE_MODELS["WD14 MOAT Tagger v2"]["revision"] == "main"


def test_model_files_are_downloaded_from_the_given_revision(tmp_path, monkeypatch):
    urls = []
    monkeypatch.setattr(wd14, "CACHE_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(wd14, "ensure_cached_file", lambda url, *args: urls.append(url))

    wd14.ensure_model_files("SmilingWolf/wd-eva02-large-tagger-v3", lambda *a: None, lambda m: None,
                            lambda: False, revision="abc123")

    assert urls == [
        "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/abc123/model.onnx",
        "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/abc123/selected_tags.csv",
    ]
