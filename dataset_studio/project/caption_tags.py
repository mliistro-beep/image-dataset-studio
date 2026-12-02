# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Dalla caption ai tag (modalità avanzata, fase 5): i tag di WD14 nominati in una caption in linguaggio naturale,
e il confronto con i tag del .txt.

Misura del 02/12 su 48 caption reali di JoyCaption: la ricerca di frasi trova 22 tag per caption, ma molti sono
falsi ("orange details" → orange_(fruit), "aimed at the camera" → camera). Per questo i tag estratti servono solo
a trovare contraddizioni nelle famiglie esclusive (colore dei capelli, …) e come proposte non spuntate.
La ricerca per somiglianza (difflib, rapidfuzz) avrebbe aggiunto altri falsi: non si usa.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..config import CAPTIONS_DIR
from ..danbooru.vocab import TagVocabulary, redundant_tags
from ..dataset.layout import list_images, paths_for, txt_name
from .omit_filter import normalize_tag
from .uncertain_tags import GENERAL_CATEGORY

MAX_PHRASE_WORDS = 4
ADJECTIVE_LOOKBACK = 3   # "very long black hair": fino a 3 parole prima del nome
# Da sole sono quasi sempre altro: "light" (luce), "aimed at the camera", "from the back", "black and white accents",
# "facial expression" (facial è un tag esplicito). Le parti del corpo nominate in una descrizione non dicono
# l'inquadratura, che è quello che i loro tag significano su Danbooru
AMBIGUOUS = frozenset({"light", "dark", "back", "camera", "expression", "expressions", "black and white",
                       "colorful", "lighting", "shadow", "floor", "wood", "facial", "lips", "legs", "knees", "thighs",
                       "feet", "hands", "arms", "pulling", "gold", "silver", "head", "body"})
NEGATIONS = frozenset({"no", "not", "without", "none"})
# Tra gli aggettivi di un nome ("black and brown hair") si salta; le altre parole fermano la ricerca all'indietro
_CONJUNCTIONS = frozenset({"and", "or"})
_STOP_LOOKBACK = frozenset({"a", "an", "the", "with", "of", "in", "on", "at", "her", "his", "their", "is", "are",
                            "has", "have", "wears", "wearing"}) | NEGATIONS
_CLAUSES = re.compile(r"[.,;:!?()\n\[\]]+")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

COLORS = ("aqua", "black", "blonde", "blue", "brown", "green", "grey", "light brown", "orange", "pink", "purple",
          "red", "silver", "white")
# Famiglie in cui due tag diversi, senza nulla in comune, sono una contraddizione
FAMILIES: Tuple[FrozenSet[str], ...] = (
    frozenset(f"{c} hair" for c in COLORS),
    frozenset(f"{c} eyes" for c in COLORS),
    frozenset({"very short hair", "short hair", "medium hair", "long hair", "very long hair", "absurdly long hair"}),
    frozenset({"dark skin", "pale skin"}),
)


@dataclass(frozen=True)
class CaptionVocab:
    phrases: Mapping[str, str]   # frase (parole minuscole separate da spazi) → tag come nel CSV del tagger


def _words(text: str) -> List[str]:
    return _WORD.findall(text.lower().replace("-", " ").replace("_", " ").replace("’", "'"))


def _phrase(tag: str) -> str:
    return " ".join(_words(tag))


def build_caption_vocab(tags_data: Sequence[Mapping[str, str]], vocab: Optional[TagVocabulary]) -> CaptionVocab:
    """Tag generali del tagger e alias di Danbooru che portano a uno di essi. I tag con parentesi
    (orange_(fruit)) non si scrivono così in una frase, e un alias verso di loro è quasi sempre un falso."""
    general = {row["name"] for row in tags_data if row["category"] == GENERAL_CATEGORY}
    phrases: Dict[str, str] = {}
    for name in general:
        key = _phrase(name)
        if "(" not in name and key and any(c.isalpha() for c in key):
            phrases.setdefault(key, name)
    by_key = {normalize_tag(name): name for name in general}
    for alias, target in (vocab.aliases.items() if vocab else ()):
        canonical = by_key.get(normalize_tag(target))
        key = _phrase(alias)
        if canonical and "(" not in canonical and "(" not in alias and key:
            phrases.setdefault(key, canonical)
    # Anche gli alias verso un tag ambiguo: "right thigh" porterebbe a thighs
    return CaptionVocab({k: v for k, v in phrases.items() if k not in AMBIGUOUS and _phrase(v) not in AMBIGUOUS})


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _lookup(words: Sequence[str], cvocab: CaptionVocab) -> Optional[str]:
    """Il tag della frase com'è o con l'ultima parola al singolare (nel testo "tattoos", nel CSV tattoo)."""
    key = " ".join(words)
    if key in AMBIGUOUS:
        return None
    found = cvocab.phrases.get(key)
    if found is None and words:
        singular = " ".join([*words[:-1], _singular(words[-1])])
        if singular not in AMBIGUOUS:
            found = cvocab.phrases.get(singular)
    return found


def _negated(words: Sequence[str]) -> List[bool]:
    """Le parole dentro un gruppo negato: in "no long black hair" la negazione vale anche per black hair."""
    result = []
    for index in range(len(words)):
        negated = False
        for back in range(index - 1, max(index - 1 - ADJECTIVE_LOOKBACK, -1), -1):
            if words[back] in NEGATIONS:
                negated = True
                break
            if words[back] in _STOP_LOOKBACK:
                break
        result.append(negated)
    return result


def _clause_tags(words: Sequence[str], cvocab: CaptionVocab) -> List[Tuple[int, str]]:
    found: List[Tuple[int, str]] = []
    used = [False] * len(words)
    negated = _negated(words)
    # Prima le frasi lunghe: "sports bra" non deve diventare anche "bra"
    for size in range(MAX_PHRASE_WORDS, 0, -1):
        for start in range(len(words) - size + 1):
            if any(used[start:start + size]):
                continue
            tag = _lookup(words[start:start + size], cvocab)
            if tag is None or negated[start]:
                continue
            used[start:start + size] = [True] * size
            found.append((start, tag))
    # Aggettivi in fila sullo stesso nome: "long black hair" → long hair (black hair l'ha già trovato sopra)
    for end, noun in enumerate(words):
        for start in range(end - 1, max(end - 1 - ADJECTIVE_LOOKBACK, -1), -1):
            word = words[start]
            if word in _CONJUNCTIONS:
                continue
            if word in _STOP_LOOKBACK:
                break
            tag = _lookup([word, noun], cvocab)
            if tag is not None and not negated[start]:
                found.append((start, tag))
    return found


def extract_tags(text: str, cvocab: CaptionVocab) -> Tuple[str, ...]:
    """I tag nominati nel testo, una volta sola, nell'ordine in cui compaiono."""
    found: List[Tuple[int, int, str]] = []
    for clause_index, clause in enumerate(_CLAUSES.split(text)):
        found += [(clause_index, start, tag) for start, tag in _clause_tags(_words(clause), cvocab)]
    return tuple(dict.fromkeys(tag for _c, _s, tag in sorted(found)))


@dataclass(frozen=True)
class Comparison:
    caption_tags: Tuple[str, ...]
    # (tag della caption, tag scritti) per ogni famiglia in disaccordo
    contradictions: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...]
    missing: Tuple[str, ...]   # nominati dalla caption, assenti dai tag: proposte da aggiungere


def _written(text: str) -> List[str]:
    return [t.strip() for line in text.split("\n") for t in line.split(",") if t.strip()]


def compare_texts(caption: str, tags_text: str, cvocab: CaptionVocab, vocab: Optional[TagVocabulary],
                  excluded: Iterable[str]) -> Comparison:
    """Confronta una caption con il testo completo del suo .txt di tag. `excluded`: concetti da omettere e
    trigger word, che non si propongono mai."""
    caption_tags = extract_tags(caption, cvocab)
    written = _written(tags_text)
    written_keys = {normalize_tag(t) for t in written}
    skip = {normalize_tag(t) for t in excluded if t.strip()}
    contradictions = []
    family_of: Dict[str, FrozenSet[str]] = {}
    for family in FAMILIES:
        from_caption = tuple(t for t in caption_tags if normalize_tag(t) in family)
        from_tags = tuple(t for t in written if normalize_tag(t) in family)
        for tag in from_caption:
            family_of[normalize_tag(tag)] = family
        if from_caption and from_tags and not ({normalize_tag(t) for t in from_caption} & written_keys):
            contradictions.append((from_caption, from_tags))
    implied = {normalize_tag(t) for t in redundant_tags([*written, *caption_tags], vocab)} if vocab else set()
    missing = []
    for tag in caption_tags:
        key = normalize_tag(tag)
        tag_family = family_of.get(key)
        if key in written_keys or key in skip or key in implied:
            continue
        # In una famiglia già presente nei tag decide la contraddizione (o va bene così), non una proposta
        if tag_family is not None and tag_family & written_keys:
            continue
        missing.append(tag)
    return Comparison(caption_tags, tuple(contradictions), tuple(missing))


@dataclass(frozen=True)
class CaptionCheck:
    image: str   # percorso in original_dataset
    txt: str     # nome del .txt (uguale in dataset_tags e dataset_captions)
    caption: str
    comparison: Comparison


@dataclass(frozen=True)
class CaptionResult:
    base_dir: str
    checks: Tuple[CaptionCheck, ...]
    without_caption: int                      # immagini con i tag ma senza caption
    errors: Tuple[Tuple[str, str], ...]
    txt_mtimes: Mapping[str, int] = field(default_factory=dict)


def read_caption(path: str) -> str:
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def compare_dataset(base_dir: str, tag_texts: Mapping[str, str], cvocab: CaptionVocab,
                    vocab: Optional[TagVocabulary], excluded: Iterable[str],
                    should_stop: Callable[[], bool]) -> CaptionResult:
    """Ogni immagine di original_dataset con un .txt sia di tag (`tag_texts`, testo completo) sia di caption."""
    original_dir = paths_for(base_dir)[0]
    captions_dir = os.path.join(base_dir, CAPTIONS_DIR)
    excluded = tuple(excluded)
    checks: List[CaptionCheck] = []
    errors: List[Tuple[str, str]] = []
    without = 0
    seen: Set[str] = set()
    for name in list_images(original_dir):
        if should_stop():
            raise InterruptedError
        txt = txt_name(name)
        if txt not in tag_texts or txt in seen:
            continue
        seen.add(txt)
        path = os.path.join(captions_dir, txt)
        if not os.path.isfile(path):
            without += 1
            continue
        try:
            caption = read_caption(path)
        except (OSError, UnicodeDecodeError) as e:
            errors.append((txt, str(e)))
            continue
        checks.append(CaptionCheck(os.path.join(original_dir, name), txt, caption,
                                   compare_texts(caption, tag_texts[txt], cvocab, vocab, excluded)))
    return CaptionResult(base_dir, tuple(checks), without, tuple(errors))
