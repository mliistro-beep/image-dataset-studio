# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""SigLIP: commit fisso, cache degli embedding per hash del file (senza torch né rete)."""
import re
import sys
import types
from typing import Any

import numpy as np
import pytest

from dataset_studio import config
from dataset_studio.engines import siglip
from dataset_studio.project.embedding_cache import EmbeddingCache


def test_siglip_has_a_pinned_revision_and_is_credited():
    assert re.fullmatch(r"[0-9a-f]{40}", config.SIGLIP_MODEL["revision"])
    credited = {repo for credit in config.MODEL_CREDITS for repo in credit["repos"]}
    assert config.SIGLIP_MODEL["repo"] in credited


def test_siglip_downloads_and_loads_from_the_pinned_revision(monkeypatch):
    calls = []

    class _Pretrained:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            calls.append((cls.__name__, repo, kwargs.get("revision")))
            return cls()

        def to(self, *args):
            return self

        def eval(self):
            return self

    fake: Any = types.ModuleType("transformers")
    fake.AutoModel = type("AutoModel", (_Pretrained,), {})
    fake.AutoProcessor = type("AutoProcessor", (_Pretrained,), {})
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(siglip, "torch", types.SimpleNamespace(float16="f16", float32="f32"))
    snapshots = []
    monkeypatch.setattr(siglip, "download_snapshot", lambda repo, revision, *a: snapshots.append((repo, revision)))

    siglip.SiglipEmbedder("cpu").load(lambda m: None, lambda *a: None, lambda: False)

    pinned = (config.SIGLIP_MODEL["repo"], config.SIGLIP_MODEL["revision"])
    assert snapshots == [pinned]
    assert sorted(calls) == [("AutoModel",) + pinned, ("AutoProcessor",) + pinned]


def test_features_accepts_a_tensor_or_an_output_with_pooler():
    tensor = object()
    assert siglip.pooled(tensor) is tensor
    assert siglip.pooled(types.SimpleNamespace(pooler_output=tensor)) is tensor


@pytest.fixture
def cache(tmp_path):
    with EmbeddingCache(str(tmp_path / "embeddings.sqlite")) as store:
        yield store


def test_embedding_cache_round_trips_vectors_by_model_and_hash(cache):
    vector = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    cache.put_many("model-a", {"sha1": vector})

    found = cache.get_many("model-a", ["sha1", "sha2"])

    assert list(found) == ["sha1"]
    assert np.allclose(found["sha1"], vector, atol=1e-3)
    assert cache.get_many("model-b", ["sha1"]) == {}
