# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vocabolario Danbooru, logica pura: alias, implicazioni e tag group.

I dati vengono da deepghs/danbooru_wikis_full (CSV di Danbooru). Le chiavi dei dizionari sono nella forma di
confronto di normalize_tag ("blue eyes"); i valori restano nomi Danbooru ("blue_eyes").
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from ..project.omit_filter import normalize_tag

ACTIVE = "active"
GROUP_PREFIX = "tag_group:"
_HEADING = re.compile(r"^h[1-6](?:#[\w-]+)?\.\s*(.*)$")
_LINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")


@dataclass(frozen=True)
class TagSection:
    title: str
    tags: Tuple[str, ...]


@dataclass(frozen=True)
class TagGroup:
    id: str
    title: str
    sections: Tuple[TagSection, ...]


@dataclass(frozen=True)
class TagVocabulary:
    aliases: Mapping[str, str] = field(default_factory=dict)
    implications: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    groups: Tuple[TagGroup, ...] = ()


# ---------------------------------------------------------------------------
# Lettura dei CSV di Danbooru
# ---------------------------------------------------------------------------

def _active_pairs(rows: Iterable[Mapping[str, str]]) -> Iterable[Tuple[str, str]]:
    for row in rows:
        if row.get("status") == ACTIVE and row.get("antecedent_name") and row.get("consequent_name"):
            yield row["antecedent_name"], row["consequent_name"]


def parse_aliases(rows: Iterable[Mapping[str, str]]) -> Dict[str, str]:
    """Alias attivi: nome vecchio (forma di confronto) → nome Danbooru attuale."""
    return {normalize_tag(old): new for old, new in _active_pairs(rows)}


def parse_implications(rows: Iterable[Mapping[str, str]]) -> Dict[str, Tuple[str, ...]]:
    """Implicazioni attive: tag (forma di confronto) → tag che implica direttamente."""
    implied: Dict[str, List[str]] = {}
    for tag, consequent in _active_pairs(rows):
        implied.setdefault(normalize_tag(tag), []).append(consequent)
    return {tag: tuple(items) for tag, items in implied.items()}


def group_title(wiki_title: str) -> str:
    name = wiki_title.removeprefix(GROUP_PREFIX).replace("_", " ").strip()
    return name[:1].upper() + name[1:]


def _link_tag(target: str) -> str:
    """Un link della wiki diventa un tag; i link ad altre pagine (tag group, liste) no."""
    target = target.strip()
    if ":" in target or target.lower().startswith(("list of", "tag group")):
        return ""
    return target.lower().replace(" ", "_")


def parse_tag_group(wiki_title: str, body: str) -> TagGroup:
    """Sezioni (titoli h4–h6) con i tag delle loro voci di elenco; le sezioni senza tag si saltano. Le sezioni
    con lo stesso titolo si uniscono, così il titolo identifica la sezione nel riferimento salvato nel progetto."""
    by_title: Dict[str, List[str]] = {}
    title, tags = "", []   # type: Tuple[str, List[str]]

    def close() -> None:
        if tags:
            merged = by_title.setdefault(title, [])
            merged += [tag for tag in tags if tag not in merged]

    for raw in body.splitlines():
        line = raw.strip()
        heading = _HEADING.match(line)
        if heading:
            close()
            title, tags = heading.group(1).strip(), []
        elif line.startswith("*"):
            for match in _LINK.finditer(line):
                tag = _link_tag(match.group(1))
                if tag and tag not in tags:
                    tags.append(tag)
    close()
    sections = tuple(TagSection(name, tuple(items)) for name, items in by_title.items())
    return TagGroup(wiki_title.removeprefix(GROUP_PREFIX), group_title(wiki_title), sections)


# ---------------------------------------------------------------------------
# Uso del vocabolario
# ---------------------------------------------------------------------------

def canonical_tag(tag: str, vocab: TagVocabulary, spaces: Optional[bool] = None) -> str:
    """Il tag attuale al posto di un alias, con gli spazi o i trattini bassi: come dice `spaces` (lo stile della
    riga) o, se non è dato, come il tag originale."""
    new = vocab.aliases.get(normalize_tag(tag))
    if new is None:
        return tag
    if spaces is None:
        spaces = " " in tag.strip()
    return new.replace("_", " ") if spaces else new


def with_aliases(tags: Iterable[str], vocab: TagVocabulary) -> Tuple[str, ...]:
    """I tag dati più il loro nome attuale e i nomi vecchi che vi rimandano, per riconoscerli in ogni forma.
    I tag dati restano per primi e com'erano; gli altri sono nella forma di confronto."""
    tags = list(tags)
    old_names: Dict[str, List[str]] = {}
    for old, new in vocab.aliases.items():
        old_names.setdefault(normalize_tag(new), []).append(old)
    result = list(dict.fromkeys(tags))
    seen = {normalize_tag(tag) for tag in result}
    for tag in tags:
        current = normalize_tag(canonical_tag(tag, vocab))
        for name in [current] + old_names.get(current, []):
            if name not in seen:
                seen.add(name)
                result.append(name)
    return tuple(result)


GROUP_REF_SEPARATOR = "/"


def group_ref(group: TagGroup, section: Optional[TagSection] = None) -> str:
    """Riferimento salvato nel progetto: "hair_color" (gruppo intero) o "eyes_tags/Pupils" (una sezione)."""
    return group.id if section is None else f"{group.id}{GROUP_REF_SEPARATOR}{section.title}"


def group_tags(refs: Iterable[str], vocab: TagVocabulary) -> Tuple[str, ...]:
    """I tag dei gruppi o delle sezioni indicati, senza ripetizioni; i riferimenti sconosciuti si ignorano.
    "id/" è la sezione senza titolo, non il gruppo intero."""
    by_id = {group.id: group for group in vocab.groups}
    tags: List[str] = []
    for ref in refs:
        group_id, separator, section_title = ref.partition(GROUP_REF_SEPARATOR)
        group = by_id.get(group_id)
        if group is None:
            continue
        for section in group.sections:
            if not separator or section.title == section_title:
                tags += [tag for tag in section.tags if tag not in tags]
    return tuple(tags)


def unknown_group_refs(refs: Iterable[str], vocab: TagVocabulary) -> Tuple[str, ...]:
    """Riferimenti che il vocabolario non conosce (progetto scritto con altri dati): da segnalare all'utente."""
    return tuple(ref for ref in refs if not group_tags((ref,), vocab))


def _implied_by(key: str, vocab: TagVocabulary) -> Set[str]:
    """Tutti i tag implicati da `key`, anche indirettamente (le implicazioni circolari non bloccano)."""
    found: Set[str] = set()
    pending = [key]
    while pending:
        for consequent in vocab.implications.get(pending.pop(), ()):
            implied = normalize_tag(consequent)
            if implied not in found:
                found.add(implied)
                pending.append(implied)
    found.discard(key)
    return found


def redundant_tags(tags: Iterable[str], vocab: TagVocabulary) -> List[str]:
    """Tag già implicati da un altro tag presente (es. long_hair accanto a very_long_hair). Due tag che si
    implicano a vicenda non si tolgono a vicenda: conta solo un tag che non è implicato a sua volta."""
    tags = list(tags)
    closures = {normalize_tag(tag): _implied_by(normalize_tag(tag), vocab) for tag in tags}

    def redundant(key: str) -> bool:
        return any(key in implied and other not in closures[key]
                   for other, implied in closures.items() if other != key)

    return [tag for tag in tags if redundant(normalize_tag(tag))]


# ---------------------------------------------------------------------------
# Salvataggio in cache (JSON)
# ---------------------------------------------------------------------------

def vocabulary_to_dict(vocab: TagVocabulary) -> Dict[str, Any]:
    return {
        "aliases": dict(vocab.aliases),
        "implications": {tag: list(items) for tag, items in vocab.implications.items()},
        "groups": [
            {"id": g.id, "title": g.title,
             "sections": [{"title": s.title, "tags": list(s.tags)} for s in g.sections]}
            for g in vocab.groups
        ],
    }


def vocabulary_from_dict(data: Mapping[str, Any]) -> TagVocabulary:
    """Ricostruisce il vocabolario; un file malformato solleva KeyError/TypeError/AttributeError."""
    return TagVocabulary(
        aliases={str(k): str(v) for k, v in data["aliases"].items()},
        implications={str(k): tuple(str(t) for t in v) for k, v in data["implications"].items()},
        groups=tuple(
            TagGroup(str(g["id"]), str(g["title"]), tuple(
                TagSection(str(s["title"]), tuple(str(t) for t in s["tags"])) for s in g["sections"]))
            for g in data["groups"]
        ),
    )
