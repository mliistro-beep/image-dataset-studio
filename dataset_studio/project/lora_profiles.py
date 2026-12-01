# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Comportamento per tipo di LoRA: quali tag costanti proporre da omettere (finiscono nella trigger word).

- personaggio e persona: i tratti d'identità (capelli, occhi, pelle; orecchie, coda e ali solo per il personaggio);
- stile: i tag di stile e tecnica, più un avviso se lo stile è legato a un solo soggetto;
- concetto: i tag costanti che non sono tratti d'identità né generici (1girl, solo): di solito il concetto stesso.
Le proposte sono solo proposte: le applica l'utente.
"""
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Tuple

from ..danbooru.vocab import TagVocabulary, group_tags
from .concepts import with_group_tags
from .consistency import Contradiction, TagStat, count_images, find_contradictions, isolated_tags, tag_stats
from .omit_filter import normalize_tag
from .project_file import Project

CONSTANT_SHARE = 0.8
SUBJECT_SHARE = 0.5

_HUMAN_TRAITS = (
    "hair_color/Specific colors", "hair_color/Multiple colors", "hair_styles",
    "eyes_tags/Individual colors of the iris", "eyes_tags/Multiple colors of the iris",
    "skin_color/Normal colors", "hair/Facial hair",
)
_ANIMAL_TRAITS = ("ears_tags/Animal ears", "tail", "wings")
_STYLE_TAGS = ("image_composition/Styles", "image_composition/Techniques", "colors")
# Tag che descrivono quante persone ci sono, non il soggetto: non sono mai la parte "nuova" di un concetto
GENERIC_TAGS = frozenset(normalize_tag(t) for t in (
    "1girl", "1boy", "1other", "2girls", "2boys", "multiple_girls", "multiple_boys", "solo", "solo_focus",
    "no_humans", "male_focus", "female_focus",
))

_PROFILE_REFS = {
    "character": _HUMAN_TRAITS + _ANIMAL_TRAITS,
    "person": _HUMAN_TRAITS,
    "style": _STYLE_TAGS,
}


def _keys(refs: Iterable[str], vocab: TagVocabulary) -> frozenset:
    return frozenset(normalize_tag(t) for t in group_tags(refs, vocab))


def _constant(stats: Tuple[TagStat, ...], images: int, share: float) -> Tuple[TagStat, ...]:
    return tuple(s for s in stats if images and s.count >= share * images)


def propose_omissions(stats: Tuple[TagStat, ...], images: int, lora_type: str, vocab: TagVocabulary,
                      keep: Iterable[str] = ()) -> Tuple[str, ...]:
    """Tag costanti (almeno l'80% delle immagini) da proporre come concetti da omettere, in ordine alfabetico.
    `keep`: trigger word e concetti già omessi, che non si ripropongono."""
    skip = frozenset(normalize_tag(k) for k in keep)
    constant = [s for s in _constant(stats, images, CONSTANT_SHARE) if normalize_tag(s.tag) not in skip]
    if lora_type == "concept":
        excluded = _keys(_HUMAN_TRAITS + _ANIMAL_TRAITS, vocab) | GENERIC_TAGS
        chosen = [s.tag for s in constant if normalize_tag(s.tag) not in excluded]
    else:
        wanted = _keys(_PROFILE_REFS.get(lora_type, ()), vocab)
        chosen = [s.tag for s in constant if normalize_tag(s.tag) in wanted]
    return tuple(sorted(chosen, key=normalize_tag))


def single_subject_traits(stats: Tuple[TagStat, ...], images: int, vocab: TagVocabulary) -> Tuple[str, ...]:
    """Per lo stile: tratti d'identità in più della metà delle immagini. Lo stile rischia di imparare il soggetto."""
    traits = _keys(_HUMAN_TRAITS + _ANIMAL_TRAITS, vocab)
    found = [s.tag for s in stats if normalize_tag(s.tag) in traits and s.count > SUBJECT_SHARE * images]
    return tuple(sorted(found, key=normalize_tag))


@dataclass(frozen=True)
class DatasetAnalysis:
    images: int
    stats: Tuple[TagStat, ...]
    isolated: Tuple[TagStat, ...]
    contradictions: Tuple[Contradiction, ...]
    proposals: Tuple[str, ...]
    subject_traits: Tuple[str, ...]   # solo per lo stile


def analyze_texts(files: Mapping[str, str], project: Project,
                  vocab: Optional[TagVocabulary]) -> DatasetAnalysis:
    """Analisi completa dei testi di dataset_tags. Senza vocabolario restano frequenze e tag isolati."""
    images = count_images(files)
    stats = tag_stats(files)
    if vocab is None:
        return DatasetAnalysis(images, stats, isolated_tags(stats, images), (), (), ())
    keep = (project.trigger_word,) + with_group_tags(project, vocab).omit_concepts
    subject = single_subject_traits(stats, images, vocab) if project.lora_type == "style" else ()
    return DatasetAnalysis(images, stats, isolated_tags(stats, images), find_contradictions(stats, images, vocab),
                           propose_omissions(stats, images, project.lora_type, vocab, keep), subject)
