# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Punteggio estetico facoltativo (modalità avanzata, analisi della qualità). Due modelli, a scelta:

- illustrazioni: deepghs/anime_aesthetic (ONNX, come WD14): sette classi, punteggio atteso da 0 (worst) a 6
  (masterpiece), con la stessa preparazione di imgutils (ridimensionamento a 448 senza bordi, scala −1…1);
- foto: Aesthetic Predictor V2.5, una testa di strati lineari sugli embedding normalizzati di SigLIP so400m,
  punteggio da 1 a 10.

Si usano solo tramite ModelManager (un modello in memoria alla volta). Commit e hash fissi in config.
"""
import json
import os
from typing import Any, Callable, List, Sequence, Tuple

import numpy as np
from PIL import Image

from ..config import ANIME_AESTHETIC_MODEL, CACHE_BASE_DIR, PHOTO_AESTHETIC_MODEL
from ..i18n import tr
from ..images import flatten_to_rgb
from ..project.image_quality import file_sha256
from .vlm import download_snapshot
from .wd14 import create_session, download_file, ensure_cached_file

try:
    import torch
except ImportError:
    torch = None

# Ordine delle classi da cui imgutils calcola il punteggio atteso (indice = valore)
ANIME_ORDER = ("worst", "low", "normal", "good", "great", "best", "masterpiece")
_ANIME_SIZE = 448
PHOTO_HEAD_FILE = os.path.join(CACHE_BASE_DIR, "aesthetic_predictor_v2_5.pth")

HeadLayers = List[Tuple[np.ndarray, np.ndarray]]


def anime_paths() -> Tuple[str, str]:
    stem = os.path.join(CACHE_BASE_DIR, f"deepghs_anime_aesthetic_{ANIME_AESTHETIC_MODEL['subdir']}")
    return stem + "_model.onnx", stem + "_meta.json"


def anime_input(img: Image.Image, size: int) -> np.ndarray:
    """CHW float32 in −1…1, ridimensionata (bilineare) senza aggiungere bordi, come imgutils."""
    rgb = flatten_to_rgb(img).resize((size, size), Image.Resampling.BILINEAR)
    data = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((data - 0.5) / 0.5).astype(np.float32)


def expected_anime_score(output: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Punteggio atteso 0–6 da probabilità (o logit) nell'ordine delle etichette del modello."""
    probs = np.asarray(output, dtype=np.float64)
    if probs.min() < 0 or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        shifted = np.exp(probs - probs.max(axis=1, keepdims=True))
        probs = shifted / shifted.sum(axis=1, keepdims=True)
    weights = np.array([ANIME_ORDER.index(label) for label in labels], dtype=np.float64)
    return (probs @ weights).astype(np.float32)


class AnimeAestheticScorer:
    def __init__(self):
        self.session: Any = None
        self.labels: Sequence[str] = ()
        self.size = _ANIME_SIZE

    def load(self, log_cb: Callable[[str], None], progress_cb: Callable[[str, float], None],
             should_stop: Callable[[], bool] = lambda: False) -> None:
        info = ANIME_AESTHETIC_MODEL
        base_url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['subdir']}/"
        onnx_path, meta_path = anime_paths()
        os.makedirs(CACHE_BASE_DIR, exist_ok=True)
        for name, path in (("model.onnx", onnx_path), ("meta.json", meta_path)):
            ensure_cached_file(base_url + name, path, name, tr("aesthetic.downloading", file=name),
                               tr("aesthetic.cached", file=name), progress_cb, log_cb, should_stop)
            if should_stop():
                raise InterruptedError
        with open(meta_path, encoding="utf-8") as f:
            labels = json.load(f)["labels"]
        if sorted(labels) != sorted(ANIME_ORDER):
            raise ValueError(tr("aesthetic.bad_labels"))
        log_cb(tr("aesthetic.loading", model=info["label"]))
        self.session = create_session(onnx_path)
        self.labels = labels
        height = self.session.get_inputs()[0].shape[2]
        self.size = height if isinstance(height, int) else _ANIME_SIZE

    def score_images(self, images: List[Image.Image]) -> np.ndarray:
        model_input = self.session.get_inputs()[0]
        batch = np.stack([anime_input(img, self.size) for img in images])
        # Alcuni modelli ONNX hanno il lotto fisso a 1: allora un'immagine alla volta
        chunks = [batch] if not isinstance(model_input.shape[0], int) or model_input.shape[0] != 1 \
            else [batch[i:i + 1] for i in range(len(batch))]
        output = np.concatenate([self.session.run(None, {model_input.name: chunk})[0] for chunk in chunks])
        if output.ndim != 2 or output.shape[1] != len(self.labels):
            raise ValueError(tr("aesthetic.bad_labels"))   # le colonne non sono le classi: niente punteggi falsi
        return expected_anime_score(output, self.labels)

    def unload(self) -> None:
        self.session = None


def ensure_head(url: str, path: str, sha256: str, log_cb: Callable[[str], None],
                progress_cb: Callable[[str, float], None], should_stop: Callable[[], bool]) -> None:
    """Scarica la testa del predittore se manca o non corrisponde all'hash fissato. Il download arriva con un
    nome provvisorio e prende il nome finale solo se l'hash corrisponde: un file diverso (forse cambiato) si
    cancella e si rifiuta, e nessuno lo legge nel frattempo."""
    if os.path.exists(path) and file_sha256(path) == sha256:
        log_cb(tr("aesthetic.cached", file=os.path.basename(path)))
        return
    log_cb(tr("aesthetic.downloading", file=os.path.basename(path)))
    pending = path + ".download"
    download_file(url, pending, os.path.basename(path), progress_cb, log_cb, should_stop)
    if file_sha256(pending) != sha256:
        os.remove(pending)
        raise OSError(tr("aesthetic.head_corrupt"))
    os.replace(pending, path)


def load_head(path: str) -> HeadLayers:
    """Pesi degli strati lineari, in ordine. weights_only: il file è un pickle, ma così si leggono solo tensori."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    indexes = sorted({int(key.split(".")[1]) for key in state if key.startswith("scoring_head.")})
    return [(state[f"scoring_head.{i}.weight"].float().numpy(), state[f"scoring_head.{i}.bias"].float().numpy())
            for i in indexes]


def apply_head(layers: HeadLayers, embeds: np.ndarray) -> np.ndarray:
    """La testa non ha attivazioni (solo Linear e Dropout, spento in inferenza): una catena di prodotti."""
    hidden = np.asarray(embeds, dtype=np.float64)
    for weight, bias in layers:
        hidden = hidden @ np.asarray(weight, dtype=np.float64).T + bias
    return hidden[:, 0].astype(np.float32)


class PhotoAestheticScorer:
    def __init__(self, device: str):
        self.device = device
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None
        self.layers: HeadLayers = []

    def load(self, log_cb: Callable[[str], None], progress_cb: Callable[[str, float], None],
             should_stop: Callable[[], bool] = lambda: False) -> None:
        from transformers import AutoImageProcessor, SiglipVisionModel
        from transformers.utils import logging as hf_logging

        info = PHOTO_AESTHETIC_MODEL
        os.makedirs(CACHE_BASE_DIR, exist_ok=True)
        ensure_head(info["head_url"], PHOTO_HEAD_FILE, info["head_sha256"], log_cb, progress_cb, should_stop)
        download_snapshot(info["repo"], info["revision"], log_cb, progress_cb, should_stop)
        log_cb(tr("aesthetic.loading", model=f"{info['label']} [{self.device.upper()}]"))
        self.layers = load_head(PHOTO_HEAD_FILE)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(info["repo"], revision=info["revision"])
        # Solo la parte visiva di SigLIP: la testa lavora sui suoi embedding. I pesi della parte testuale
        # restano inutilizzati e transformers li elencherebbe tutti nel terminale: qui è atteso
        previous = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.model = SiglipVisionModel.from_pretrained(info["repo"], revision=info["revision"],
                                                           dtype=self.dtype).to(self.device).eval()
        finally:
            hf_logging.set_verbosity(previous)

    def score_images(self, images: List[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=[flatten_to_rgb(img) for img in images], return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.device, self.dtype)
        with torch.no_grad():
            embeds = self.model(pixel_values=pixels).pooler_output.float()
        embeds = embeds / embeds.norm(dim=-1, keepdim=True)
        return apply_head(self.layers, embeds.cpu().numpy())

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.layers = []
