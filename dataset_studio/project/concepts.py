# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Concetti da omettere effettivi: quelli scritti dall'utente più i tag dei tag group scelti."""
import dataclasses
from typing import Optional

from ..danbooru.vocab import TagVocabulary, group_tags, with_aliases
from .project_file import Project


def with_group_tags(project: Project, vocab: Optional[TagVocabulary]) -> Project:
    """Il progetto con i tag dei gruppi aggiunti ai concetti, per il filtro e il controllo; ogni concetto vale
    anche col nome attuale e con i nomi vecchi (alias), così un .txt non ancora corretto viene filtrato lo stesso.
    Senza vocabolario (non ancora scaricato) restano solo i concetti scritti dall'utente."""
    if vocab is None:
        return project
    concepts = with_aliases(project.omit_concepts + group_tags(project.omit_groups, vocab), vocab)
    return dataclasses.replace(project, omit_concepts=concepts)
