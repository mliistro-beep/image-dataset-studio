# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""File di progetto della modalità avanzata (ids_project.json nella cartella del dataset)."""
import json

import pytest

from dataset_studio.config import PROJECT_FILE
from dataset_studio.project.project_file import (
    LORA_TYPES, Project, ProjectFileError, load_project, parse_concepts, save_project
)


def test_load_returns_none_when_dataset_has_no_project(tmp_path):
    assert load_project(str(tmp_path)) is None


def test_save_then_load_round_trips_the_project(tmp_path):
    project = Project(lora_type="style", trigger_word="ohwx style", omit_concepts=("watercolor", "red hair"),
                      omit_groups=("eyes_tags/Pupils", "hair_color"), series="Vocaloid", artist="big chungus")

    save_project(str(tmp_path), project)

    assert load_project(str(tmp_path)) == project
    saved = json.loads((tmp_path / PROJECT_FILE).read_text(encoding="utf-8"))
    assert saved["schema_version"] == 3


def test_a_schema_1_project_loads_without_tag_groups(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({
        "schema_version": 1, "lora_type": "style", "omit_concepts": ["smile"]}), encoding="utf-8")

    assert load_project(str(tmp_path)) == Project(lora_type="style", omit_concepts=("smile",))


def test_default_project_is_a_character_lora_without_trigger_or_concepts():
    assert Project() == Project(lora_type="character", trigger_word="", omit_concepts=(), omit_groups=())
    assert set(LORA_TYPES) == {"style", "character", "concept", "person"}


def test_load_strips_trigger_and_drops_blank_or_repeated_concepts(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({
        "schema_version": 1, "lora_type": "person", "trigger_word": "  ohwx  ",
        "omit_concepts": [" blue eyes", "", "Blue Eyes", "smile "],
    }), encoding="utf-8")

    project = load_project(str(tmp_path))

    assert project == Project(lora_type="person", trigger_word="ohwx", omit_concepts=("blue eyes", "smile"))


def test_load_ignores_unknown_keys_written_by_later_phases(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({
        "schema_version": 1, "lora_type": "concept", "format_profile": "anima",
    }), encoding="utf-8")

    assert load_project(str(tmp_path)) == Project(lora_type="concept")


@pytest.mark.parametrize("content", [
    "{not json",
    "[]",
    json.dumps({"schema_version": 1, "lora_type": "landscape"}),
    json.dumps({"schema_version": 1, "trigger_word": 3}),
    json.dumps({"schema_version": 1, "omit_concepts": "smile"}),
    json.dumps({"schema_version": 1, "omit_concepts": ["smile", 2]}),
    json.dumps({"schema_version": 2, "omit_groups": "hair_color"}),
    json.dumps({"lora_type": "style"}),
])
def test_load_rejects_malformed_project_files(tmp_path, content):
    (tmp_path / PROJECT_FILE).write_text(content, encoding="utf-8")

    with pytest.raises(ProjectFileError):
        load_project(str(tmp_path))


def test_load_rejects_a_project_written_by_a_newer_version(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({"schema_version": 4}), encoding="utf-8")

    with pytest.raises(ProjectFileError):
        load_project(str(tmp_path))


def test_save_rejects_an_unknown_lora_type(tmp_path):
    with pytest.raises(ValueError):
        save_project(str(tmp_path), Project(lora_type="landscape"))
    assert not (tmp_path / PROJECT_FILE).exists()


def test_parse_concepts_accepts_commas_and_new_lines():
    assert parse_concepts("blue eyes, smile\n\nred_hair ,, Smile") == ("blue eyes", "smile", "red_hair")


def test_a_schema_2_project_loads_without_series_or_artist(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({
        "schema_version": 2, "lora_type": "style", "trigger_word": "ohwx", "omit_groups": ["hair_color"]}),
        encoding="utf-8")

    assert load_project(str(tmp_path)) == Project(lora_type="style", trigger_word="ohwx", omit_groups=("hair_color",))


def test_series_and_artist_are_stripped_and_the_artist_loses_a_typed_at_sign(tmp_path):
    save_project(str(tmp_path), Project(series="  Vocaloid ", artist=" @big chungus "))

    loaded = load_project(str(tmp_path))

    assert loaded is not None and (loaded.series, loaded.artist) == ("Vocaloid", "big chungus")


@pytest.mark.parametrize("key", ["series", "artist"])
def test_a_non_text_series_or_artist_is_reported(tmp_path, key):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({"schema_version": 3, key: 3}), encoding="utf-8")

    with pytest.raises(ProjectFileError):
        load_project(str(tmp_path))
