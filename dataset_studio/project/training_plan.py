# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Preparazione del training (modalità avanzata, fase 6): ripetizioni ed epoche suggerite, il comando per
Anima LoRA Studio e un TOML di dataset per sd-scripts.

Letto il 02/12 da Anima LoRA Studio 0.6.0 (solo lettura): i preset danno i campioni da vedere in tutto il
training e le epoche; il dataset è una cartella piatta con un solo subset, shuffle_caption = false e senza
enable_wildcard. sd-scripts senza enable_wildcard legge solo la prima riga del .txt (read_caption).
"""
import json
import math
import os
import re
import shlex
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..dataset.layout import is_image
from .format_profiles import recorded_layout

# Tipo di LoRA del progetto → (preset di Anima LoRA Studio, campioni da vedere, epoche del preset)
STUDIO_PRESETS: Dict[str, Tuple[str, int, int]] = {
    "style": ("Style", 4000, 16),
    "person": ("Person", 6000, 10),
    "character": ("Character", 3600, 12),
    "concept": ("Concept", 2000, 10),
}
STUDIO_COMMAND = "anima-trainer"
DEFAULT_RESOLUTION = 768   # quella di partenza di Anima LoRA Studio
CAPTION_EXTENSION = ".txt"
LAYOUT_SAMPLE = 50   # .txt letti per capire le righe di un'esportazione senza marcatore aggiornato


@dataclass(frozen=True)
class TrainingPlan:
    preset: str
    images: int
    repeats: int
    epochs: int
    batch: int
    steps_per_epoch: int
    total_steps: int


def plan_training(lora_type: str, images: int, batch: int = 1) -> TrainingPlan:
    """Ripetizioni tali che immagini × ripetizioni × epoche si avvicini ai campioni del preset (almeno 1)."""
    if images <= 0:
        raise ValueError("no images to train on")
    preset, samples, epochs = STUDIO_PRESETS[lora_type]
    repeats = max(1, round(samples / (images * epochs)))
    steps = math.ceil(images * repeats / max(batch, 1))
    return TrainingPlan(preset, images, repeats, epochs, batch, steps, steps * epochs)


def project_name(trigger: str, folder_name: str) -> str:
    """Nome del progetto e del file del LoRA: la trigger word o il nome della cartella, senza caratteri strani."""
    for candidate in (trigger, folder_name):
        # Mai un "-" in testa: nel comando sembrerebbe un'opzione
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", candidate.strip()).lstrip("-_").rstrip("_")
        if name:
            return name
    return "lora"


def studio_command(plan: TrainingPlan, name: str, dataset_dir: str, output_dir: str) -> str:
    """Il comando da terminale di Anima LoRA Studio; senza --yes si ferma al riepilogo e chiede conferma."""
    parts = [STUDIO_COMMAND, "train", "--preset", plan.preset, "--project", name, "--dataset", dataset_dir,
             "--output", output_dir, "--epochs", str(plan.epochs), "--repeats", str(plan.repeats)]
    return " ".join(shlex.quote(part) for part in parts)


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = str(value)
    # Un nome di file con byte non UTF-8 (surrogati) non si può scrivere in TOML: errore chiaro, non un TOML rotto
    text.encode("utf-8")
    # Una stringa JSON in ASCII è una stringa base TOML valida: stessi escape, anche \u007f che TOML vuole escapato
    return json.dumps(text, ensure_ascii=True)


def dataset_toml(image_dir: str, plan: TrainingPlan, layout: str, trigger: str,
                 resolution: int = DEFAULT_RESOLUTION) -> str:
    """TOML di dataset per sd-scripts usato direttamente. Due righe → enable_wildcard (una riga a caso per passo);
    solo tag → tag mescolati a ogni passo, con la trigger word sempre in testa (keep_tokens)."""
    subset: Dict[str, object] = {"image_dir": image_dir, "num_repeats": plan.repeats,
                                 "caption_extension": CAPTION_EXTENSION, "shuffle_caption": layout == "tags_only"}
    if layout == "two_lines":
        subset["enable_wildcard"] = True
    trigger_parts = [part for part in trigger.split(",") if part.strip()]
    if layout == "tags_only" and trigger_parts:
        subset["keep_tokens"] = len(trigger_parts)   # "mychar, 1girl" sono due tag da tenere in testa
    lines: List[str] = [
        "# Image Dataset Studio: dataset per sd-scripts (--dataset_config)",
        "[general]",
        "enable_bucket = true",
        "bucket_no_upscale = false",
        "bucket_reso_steps = 64",
        "min_bucket_reso = 256",
        "max_bucket_reso = 4096",
        "",
        "[[datasets]]",
        f"resolution = {resolution}",
        f"batch_size = {plan.batch}",
        "",
        "  [[datasets.subsets]]",
        *(f"  {key} = {_toml_value(value)}" for key, value in subset.items()),
    ]
    return "\n".join(lines) + "\n"


def export_image_count(folder: str) -> int:
    """Le immagini della cartella esportata che hanno il loro .txt (quelle che il trainer userà)."""
    try:
        names = set(os.listdir(folder))
    except OSError:
        return 0
    return sum(1 for name in names if is_image(name) and os.path.splitext(name)[0] + CAPTION_EXTENSION in names)


def exported_layout(folder: str, chosen: str) -> str:
    """Le righe dei .txt davvero esportati: la scelta nella scheda può essere cambiata dopo l'esportazione.
    Prima quella scritta dall'esportazione nel marcatore; per una cartella più vecchia si guardano alcuni .txt
    (più righe → "two_lines"), altrimenti la scelta, se non è "two_lines"."""
    recorded = recorded_layout(folder)
    if recorded:
        return recorded
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(CAPTION_EXTENSION))[:LAYOUT_SAMPLE]
    except OSError:
        names = []
    for name in names:
        try:
            with open(os.path.join(folder, name), encoding="utf-8-sig") as f:
                if sum(1 for line in f if line.strip()) > 1:
                    return "two_lines"
        except (OSError, UnicodeDecodeError):
            continue
    return chosen if chosen != "two_lines" else "one_line"
