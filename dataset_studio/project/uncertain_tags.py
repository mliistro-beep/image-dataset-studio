# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Tag incerti (modalità avanzata, fase 4c): i tag generali che WD14 dà con probabilità tra 0,25 e 0,45, scritti
o no nel .txt, giudicati da JoyCaption con una domanda sì/no.

Il verdetto usa la differenza tra i logit di "yes" e "no" della prima parola della risposta, non il testo:
misure del 02/12 su 30 casi etichettati a mano (foto reali), con soglie asimmetriche perché sulle foto quasi
tutti i tag incerti sono giusti (26 su 30). Sotto −6 c'erano solo tag sbagliati, sopra +2 solo tag giusti; in
mezzo decide l'utente. SigLIP 2 base e moondream2 non distinguevano i casi: non si usano.
"""
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..dataset.layout import list_images, paths_for, txt_name
from .omit_filter import BOM, _split_line_ending, filter_tags_text, normalize_tag

UNCERTAIN_LOW = 0.25
UNCERTAIN_HIGH = 0.45
CONFIRM_MARGIN = 2.0
REJECT_MARGIN = -6.0
# Misurato sulla RTX 3060 (02/12): 1319 domande in 888 s, a gruppi di 4. Serve solo per la stima nel log
SECONDS_PER_QUESTION = 0.7
GENERAL_CATEGORY = "0"   # nel CSV dei tagger WD: 0 generali, 4 personaggi, 9 rating

Edits = Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]   # .txt → (da aggiungere, da togliere)
# Un'immagine illeggibile o troppo grande si salta (UnidentifiedImageError è un OSError)
_IMAGE_ERRORS = (OSError, ValueError, Image.DecompressionBombError)


@dataclass(frozen=True)
class UncertainResult:
    base_dir: str
    images: int                       # immagini lette da WD14
    checks: Tuple["TagCheck", ...]
    errors: Tuple[Tuple[str, str], ...]
    # mtime dei .txt letti: chi li modifica dopo la verifica (Mass Edit, Batch Tag) ha la precedenza
    txt_mtimes: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class UncertainTag:
    image: str      # percorso dell'immagine in original_dataset
    txt: str        # nome del .txt in dataset_tags
    tag: str        # come nel CSV del tagger (con gli underscore)
    prob: float
    written: bool   # già nel testo completo del .txt


@dataclass(frozen=True)
class TagCheck:
    item: UncertainTag
    margin: float   # logit("yes") − logit("no")

    @property
    def verdict(self) -> str:
        return verdict(self.margin)

    @property
    def action(self) -> Optional[str]:
        """"remove" per un tag scritto che non è confermato, "add" per uno non scritto che non è scartato."""
        if self.item.written:
            return "remove" if self.verdict != "yes" else None
        return "add" if self.verdict != "no" else None

    @property
    def preselected(self) -> bool:
        """Le proposte nette arrivano spuntate; i dubbi li decide l'utente."""
        return self.action is not None and self.verdict != "doubt"


def _written_keys(text: str) -> frozenset:
    return frozenset(normalize_tag(t) for line in text.split("\n") for t in line.split(",") if t.strip())


def collect_uncertain(image: str, txt: str, probs: np.ndarray, tags_data: Sequence[Mapping[str, str]],
                      full_text: str, excluded: Iterable[str]) -> Tuple[UncertainTag, ...]:
    """I tag generali nella fascia incerta. `excluded`: concetti da omettere e trigger word, che non si
    verificano (finirebbero tolti dal filtro o sono voluti)."""
    skip = frozenset(normalize_tag(t) for t in excluded if t.strip())
    written = _written_keys(full_text)
    found = []
    for index in np.flatnonzero((probs >= UNCERTAIN_LOW) & (probs <= UNCERTAIN_HIGH)):
        info = tags_data[int(index)]
        key = normalize_tag(info["name"])
        # Senza lettere (kaomoji come ^_^): una domanda su "^ ^" non ha senso per JoyCaption
        if info["category"] != GENERAL_CATEGORY or key in skip or not any(c.isalpha() for c in key):
            continue
        found.append(UncertainTag(image, txt, info["name"], float(probs[index]), key in written))
    return tuple(found)


FileErrors = List[Tuple[str, str]]   # (nome dell'immagine, messaggio)
ProgressCb = Callable[[str, int, int, str], None]   # fase, fatti, totale, nome del file


def collect_dataset(base_dir: str, texts: Mapping[str, str], probs_of: Callable[[str], np.ndarray],
                    tags_data: Sequence[Mapping[str, str]], excluded: Iterable[str], progress_cb: ProgressCb,
                    should_stop: Callable[[], bool]) -> Tuple[Tuple[UncertainTag, ...], int, FileErrors]:
    """Passa WD14 (`probs_of`) sulle immagini di original_dataset che hanno un .txt in dataset_tags (`texts`:
    nome del .txt → testo completo). Le immagini illeggibili si saltano e si elencano."""
    original_dir = paths_for(base_dir)[0]
    images = [name for name in list_images(original_dir) if txt_name(name) in texts]
    excluded = tuple(excluded)
    items: List[UncertainTag] = []
    errors: FileErrors = []
    read = 0
    for done, name in enumerate(images):
        if should_stop():
            raise InterruptedError
        progress_cb("tagger", done, len(images), name)
        path = os.path.join(original_dir, name)
        try:
            probs = probs_of(path)
        except _IMAGE_ERRORS as e:
            errors.append((name, str(e)))
            continue
        read += 1
        items += collect_uncertain(path, txt_name(name), probs, tags_data, texts[txt_name(name)], excluded)
    return tuple(items), read, errors


def judge_items(items: Sequence[UncertainTag], margins_of: Callable[[str, List[str]], List[float]],
                progress_cb: ProgressCb, should_stop: Callable[[], bool]) -> Tuple[Tuple[TagCheck, ...], FileErrors]:
    """Una chiamata a JoyCaption (`margins_of`) per immagine, con tutte le sue domande."""
    by_image: Dict[str, List[UncertainTag]] = {}
    for item in items:
        by_image.setdefault(item.image, []).append(item)
    checks: List[TagCheck] = []
    errors: FileErrors = []
    done = 0
    for path, group in by_image.items():
        if should_stop():
            raise InterruptedError
        progress_cb("judge", done, len(items), os.path.basename(path))
        try:
            margins = margins_of(path, [tag_question(item.tag) for item in group])
        except _IMAGE_ERRORS as e:
            errors.append((os.path.basename(path), str(e)))
        else:
            # Risposte e domande in numero diverso: un difetto del modello, non dell'immagine. Si ferma tutto
            # invece di dare verdetti spostati o di farlo passare per un file illeggibile
            if len(margins) != len(group):
                raise RuntimeError(f"JoyCaption: {len(margins)} answers for {len(group)} questions")
            checks += [TagCheck(item, margin) for item, margin in zip(group, margins, strict=True)]
        done += len(group)
    return tuple(checks), errors


def estimated_minutes(questions: int) -> int:
    """Minuti interi per giudicare `questions` tag, almeno 1: «0 minuti» farebbe pensare a un lavoro finito."""
    return max(1, math.ceil(questions * SECONDS_PER_QUESTION / 60))


def tag_question(tag: str) -> str:
    # In inglese: i VLM lo capiscono meglio (regola del progetto)
    return f"Does this image show {tag.replace('_', ' ')}? Answer yes or no."


def verdict(margin: float) -> str:
    if margin >= CONFIRM_MARGIN:
        return "yes"
    if margin <= REJECT_MARGIN:
        return "no"
    return "doubt"


def plan_edits(checks: Iterable[TagCheck]) -> Edits:
    """Le modifiche per file dei controlli scelti; quelli senza azione si ignorano."""
    adds: Dict[str, List[str]] = {}
    removes: Dict[str, List[str]] = {}
    for check in checks:
        if check.action is None:
            continue
        adds.setdefault(check.item.txt, [])
        removes.setdefault(check.item.txt, [])
        (adds if check.action == "add" else removes)[check.item.txt].append(check.item.tag)
    return {txt: (tuple(adds[txt]), tuple(removes[txt])) for txt in adds}


def _style(tag: str, line_tags: Sequence[str]) -> str:
    """Il tag scritto come gli altri della riga: con gli underscore solo se la riga li usa (e niente spazi)."""
    underscores = any("_" in t for t in line_tags) and not any(" " in t for t in line_tags)
    return tag.replace(" ", "_") if underscores else tag.replace("_", " ")


def _add_to_line(line: str, add: Sequence[str]) -> str:
    body, ending = _split_line_ending(line)
    tags = [t.strip() for t in body.split(",") if t.strip()]
    present = {normalize_tag(t) for t in tags}
    new = [_style(t, tags) for t in add if normalize_tag(t) not in present]
    if not new:
        return line
    return ", ".join(tags + list(dict.fromkeys(new))) + ending


def edit_tags_text(text: str, add: Sequence[str], remove: Sequence[str], keep: Iterable[str] = ()) -> str:
    """Toglie `remove` da ogni riga (mai i tag in `keep`, la trigger word) e aggiunge `add` in fondo alla prima
    riga di tag. BOM e a capo restano com'erano; senza modifiche ritorna lo stesso testo."""
    result = filter_tags_text(text, remove, keep=keep) if remove else text
    if not add:
        return result
    bom = BOM if result.startswith(BOM) else ""
    lines = result[len(bom):].split("\n")
    for index, line in enumerate(lines):
        if line.strip():
            lines[index] = _add_to_line(line, add)
            break
    else:
        lines[0] = _add_to_line(lines[0], add)
    edited = bom + "\n".join(lines)
    return result if edited == result else edited
