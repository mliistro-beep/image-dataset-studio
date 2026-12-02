# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""File di progetto della modalità avanzata: ids_project.json nella cartella base del dataset.

Si sposta con il dataset. La modalità di base non lo legge. Le chiavi sconosciute si ignorano, così un file
scritto da una fase successiva resta leggibile; uno con uno schema più nuovo invece si rifiuta, per non
sovrascriverlo perdendo dati.
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

from ..config import PROJECT_FILE
from ..dataset.layout import write_text_atomic
from ..i18n import tr

# 2: omit_groups (tag group di Danbooru da omettere). Un file di schema 1 si legge senza gruppi.
SCHEMA_VERSION = 3   # 3: serie e artista (profili di formato, fase 5)
LORA_TYPES = ("style", "character", "concept", "person")
_CONCEPT_SEPARATORS = re.compile(r"[,\n]")


class ProjectFileError(Exception):
    """File di progetto illeggibile o non valido: il messaggio è già tradotto."""


@dataclass(frozen=True)
class Project:
    lora_type: str = "character"
    trigger_word: str = ""
    omit_concepts: Tuple[str, ...] = ()
    omit_groups: Tuple[str, ...] = ()   # riferimenti di danbooru.vocab.group_ref
    series: str = ""    # per i profili di formato (Anima): non sono nel CSV di WD14
    artist: str = ""    # senza la @, che aggiunge il profilo; si usa solo nelle LoRA di stile


def project_path(base_dir: str) -> str:
    return os.path.join(base_dir, PROJECT_FILE)


def _clean_concepts(items: Iterable[str]) -> Tuple[str, ...]:
    """Toglie spazi, voci vuote e ripetizioni (senza distinguere maiuscole), nell'ordine dato."""
    seen = set()
    result = []
    for item in items:
        concept = item.strip()
        if concept and concept.casefold() not in seen:
            seen.add(concept.casefold())
            result.append(concept)
    return tuple(result)


def _clean_groups(items: Iterable[str]) -> Tuple[str, ...]:
    """I riferimenti ai gruppi distinguono maiuscole (sono titoli della wiki): si tolgono solo vuoti e doppioni."""
    return tuple(dict.fromkeys(item.strip() for item in items if item.strip()))


def clean_artist(name: str) -> str:
    """Il nome dell'artista senza spazi ai lati né la @ che l'utente scrive per abitudine (la mette il profilo)."""
    return name.strip().lstrip("@").strip()


def parse_concepts(text: str) -> Tuple[str, ...]:
    """Concetti scritti dall'utente separati da virgole o a capo."""
    return _clean_concepts(_CONCEPT_SEPARATORS.split(text))


def _from_dict(data: Any, path: str) -> Project:
    def invalid(detail: str) -> ProjectFileError:
        return ProjectFileError(tr("project.file_invalid", path=path, detail=detail))

    if not isinstance(data, dict):
        raise invalid("not a JSON object")
    version = data.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise invalid("schema_version")
    if version > SCHEMA_VERSION:
        raise ProjectFileError(tr("project.file_newer", path=path))
    lora_type = data.get("lora_type", Project.lora_type)
    if lora_type not in LORA_TYPES:
        raise invalid("lora_type")
    trigger = data.get("trigger_word", "")
    if not isinstance(trigger, str):
        raise invalid("trigger_word")
    concepts = data.get("omit_concepts", [])
    if not isinstance(concepts, list) or not all(isinstance(c, str) for c in concepts):
        raise invalid("omit_concepts")
    groups = data.get("omit_groups", [])
    if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
        raise invalid("omit_groups")
    texts = {}
    for key in ("series", "artist"):
        value = data.get(key, "")
        if not isinstance(value, str):
            raise invalid(key)
        texts[key] = value
    return Project(lora_type=lora_type, trigger_word=trigger.strip(), omit_concepts=_clean_concepts(concepts),
                   omit_groups=_clean_groups(groups), series=texts["series"].strip(),
                   artist=clean_artist(texts["artist"]))


def load_project(base_dir: str) -> Optional[Project]:
    """Il progetto del dataset, o None se il dataset non ne ha uno."""
    path = project_path(base_dir)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProjectFileError(tr("project.file_invalid", path=path, detail=str(e))) from e
    return _from_dict(data, path)


def save_project(base_dir: str, project: Project) -> None:
    if project.lora_type not in LORA_TYPES:
        raise ValueError(f"unknown LoRA type: {project.lora_type}")
    data = {
        "schema_version": SCHEMA_VERSION,
        "lora_type": project.lora_type,
        "trigger_word": project.trigger_word.strip(),
        "omit_concepts": list(_clean_concepts(project.omit_concepts)),
        "omit_groups": list(_clean_groups(project.omit_groups)),
        "series": project.series.strip(),
        "artist": clean_artist(project.artist),
    }
    write_text_atomic(project_path(base_dir), json.dumps(data, ensure_ascii=False, indent=2) + "\n")
