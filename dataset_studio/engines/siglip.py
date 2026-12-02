# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""SigLIP 2: embedding delle immagini per confrontarle tra loro (duplicati simili, varietà del dataset).

Si scarica e si carica al commit fisso di config.SIGLIP_MODEL. Va usato solo tramite ModelManager, che tiene in
memoria un modello alla volta. Gli embedding escono normalizzati: il prodotto scalare è la similarità coseno.
"""
from typing import Any, Callable, List

import numpy as np
from PIL import Image

from ..config import SIGLIP_MODEL
from ..i18n import tr
from ..images import flatten_to_rgb
from .vlm import download_snapshot

try:
    import torch
except ImportError:
    torch = None


TEXT_TOKENS = 64   # lunghezza del testo con cui SigLIP è stato addestrato: più lungo si tronca


def prepare_texts(texts: List[str]) -> List[str]:
    """SigLIP 2 è addestrato su testo in minuscolo (scheda del modello): "A Woman" darebbe un ordine peggiore."""
    return [text.lower() for text in texts]


def pooled(output: Any) -> Any:
    """transformers 5 restituisce un oggetto con pooler_output, le versioni precedenti direttamente il tensore."""
    return getattr(output, "pooler_output", output)


class SiglipEmbedder:
    def __init__(self, device: str):
        self.device = device
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None

    def load(self, log_cb: Callable[[str], None], progress_cb: Callable[[str, float], None],
             should_stop: Callable[[], bool] = lambda: False) -> None:
        from transformers import AutoModel, AutoProcessor

        repo, revision = SIGLIP_MODEL["repo"], SIGLIP_MODEL["revision"]
        download_snapshot(repo, revision, log_cb, progress_cb, should_stop)
        log_cb(tr("siglip.loading", device=self.device.upper()))
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_pretrained(repo, revision=revision, dtype=self.dtype).to(self.device).eval()

    def embed_images(self, images: List[Image.Image]) -> np.ndarray:
        """Embedding normalizzati (float32), una riga per immagine."""
        inputs = self.processor(images=[flatten_to_rgb(img) for img in images], return_tensors="pt")
        # I pixel vanno nello stesso tipo del modello (fp16 sulla GPU), gli indici interi restano come sono
        inputs = {k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
                  for k, v in inputs.items()}
        with torch.no_grad():
            features = pooled(self.model.get_image_features(**inputs)).float()
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embedding normalizzati (float32) delle frasi: SigLIP è addestrato con padding fisso a 64 token."""
        inputs = self.processor(text=prepare_texts(texts), padding="max_length", max_length=TEXT_TOKENS,
                                truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = pooled(self.model.get_text_features(**inputs)).float()
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def unload(self) -> None:
        self.model = None
        self.processor = None
