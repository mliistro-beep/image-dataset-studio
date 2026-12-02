# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Punteggio estetico (fase 4b): preparazione delle immagini, calcolo del punteggio, testa del predittore per
foto. I modelli veri si provano a mano con l'installazione reale; qui sessioni e pesi finti."""
import numpy as np
import pytest
from PIL import Image

from dataset_studio.engines import aesthetic
from dataset_studio.engines.aesthetic import (
    AnimeAestheticScorer, anime_input, apply_head, ensure_head, expected_anime_score,
)
from dataset_studio.project.image_quality import file_sha256

META_LABELS = ["masterpiece", "best", "great", "good", "normal", "low", "worst"]


def test_anime_input_is_resized_without_padding_and_scaled_to_minus_one_one():
    img = Image.new("RGB", (300, 100), (255, 0, 0))

    data = anime_input(img, 448)

    assert data.shape == (3, 448, 448) and data.dtype == np.float32
    assert data[0].min() == pytest.approx(1.0) and data[1].max() == pytest.approx(-1.0)


def test_anime_input_puts_transparency_on_white():
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))

    assert anime_input(img, 8).min() == pytest.approx(1.0)


def test_expected_score_follows_the_meta_label_order():
    probs = np.zeros((2, 7), dtype=np.float32)
    probs[0, META_LABELS.index("masterpiece")] = 1.0
    probs[1, META_LABELS.index("worst")] = 0.5
    probs[1, META_LABELS.index("normal")] = 0.5

    assert expected_anime_score(probs, META_LABELS).tolist() == pytest.approx([6.0, 1.0])


def test_logits_are_turned_into_probabilities():
    logits = np.full((1, 7), -20.0, dtype=np.float32)
    logits[0, META_LABELS.index("good")] = 20.0

    assert expected_anime_score(logits, META_LABELS)[0] == pytest.approx(3.0, abs=1e-3)


class _FakeInput:
    def __init__(self, shape):
        self.name, self.shape = "input", shape


class _FakeSession:
    def __init__(self, batch):
        self.batch, self.calls = batch, []

    def get_inputs(self):
        return [_FakeInput([self.batch, 3, 8, 8])]

    def run(self, _outputs, feeds):
        data = feeds["input"]
        self.calls.append(data.shape[0])
        probs = np.zeros((data.shape[0], 7), dtype=np.float32)
        probs[:, META_LABELS.index("great")] = 1.0
        return [probs]


@pytest.mark.parametrize("batch, calls", [("batch", [3]), (1, [1, 1, 1])])
def test_anime_scorer_handles_dynamic_and_fixed_batches(batch, calls):
    scorer = AnimeAestheticScorer()
    scorer.session, scorer.labels, scorer.size = _FakeSession(batch), META_LABELS, 8

    scores = scorer.score_images([Image.new("RGB", (16, 16))] * 3)

    assert scores.tolist() == [4.0, 4.0, 4.0]
    assert scorer.session.calls == calls


def test_the_photo_head_is_a_chain_of_linear_layers():
    layers = [(np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([0.5, 0.0])), (np.array([[2.0, -1.0]]), np.array([1.0]))]
    embeds = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # [1,0] → [1.5, 0] → 2*1.5 + 1 = 4; [0,1] → [2.5, 1] → 5 - 1 + 1 = 5
    assert apply_head(layers, embeds).tolist() == pytest.approx([4.0, 5.0])


def test_the_head_is_downloaded_once_and_checked_against_the_hash(tmp_path, monkeypatch):
    payload = b"head weights"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    expected = file_sha256(str(source))
    downloads = []

    def fake_download(url, dest, *args):
        downloads.append(url)
        with open(dest, "wb") as f:
            f.write(payload)

    monkeypatch.setattr(aesthetic, "download_file", fake_download)
    target = tmp_path / "head.pth"

    ensure_head("https://x/head.pth", str(target), expected, lambda *a: None, lambda *a: None, lambda: False)
    ensure_head("https://x/head.pth", str(target), expected, lambda *a: None, lambda *a: None, lambda: False)

    assert downloads == ["https://x/head.pth"] and target.read_bytes() == payload


def test_a_head_with_the_wrong_hash_is_removed_and_refused(tmp_path, monkeypatch):
    def fake_download(url, dest, *args):
        with open(dest, "wb") as f:
            f.write(b"tampered")

    monkeypatch.setattr(aesthetic, "download_file", fake_download)
    target = tmp_path / "head.pth"

    with pytest.raises(OSError):
        ensure_head("https://x/head.pth", str(target), "0" * 64, lambda *a: None, lambda *a: None, lambda: False)
    assert not target.exists()


def test_a_corrupt_cached_head_is_downloaded_again(tmp_path, monkeypatch):
    payload = b"good weights"
    (tmp_path / "ref.bin").write_bytes(payload)
    expected = file_sha256(str(tmp_path / "ref.bin"))
    target = tmp_path / "head.pth"
    target.write_bytes(b"old and broken")

    def fake_download(url, dest, *args):
        with open(dest, "wb") as f:
            f.write(payload)

    monkeypatch.setattr(aesthetic, "download_file", fake_download)
    ensure_head("https://x/head.pth", str(target), expected, lambda *a: None, lambda *a: None, lambda: False)

    assert target.read_bytes() == payload


def test_a_head_that_fails_the_hash_never_takes_the_final_name(tmp_path, monkeypatch):
    seen = []

    def fake_download(url, dest, *args):
        seen.append(dest)
        with open(dest, "wb") as f:
            f.write(b"tampered")

    monkeypatch.setattr(aesthetic, "download_file", fake_download)
    target = tmp_path / "head.pth"

    with pytest.raises(OSError):
        ensure_head("https://x/head.pth", str(target), "0" * 64, lambda *a: None, lambda *a: None, lambda: False)
    assert seen != [str(target)] and list(tmp_path.iterdir()) == []


def test_an_onnx_output_that_does_not_match_the_labels_is_refused():
    class WrongSession(_FakeSession):
        def run(self, _outputs, feeds):
            return [np.zeros((feeds["input"].shape[0], 3), dtype=np.float32)]

    scorer = AnimeAestheticScorer()
    scorer.session, scorer.labels, scorer.size = WrongSession("batch"), META_LABELS, 8

    with pytest.raises(ValueError):
        scorer.score_images([Image.new("RGB", (16, 16))])
