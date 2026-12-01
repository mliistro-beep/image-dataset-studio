# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Analisi di coerenza dei tag di un dataset e proposte per tipo di LoRA (logica pura)."""
from dataset_studio.danbooru.vocab import TagGroup, TagSection, TagVocabulary
from dataset_studio.project.consistency import (
    TagStat, find_contradictions, isolated_tags, tag_stats,
)
from dataset_studio.project.lora_profiles import propose_omissions, single_subject_traits

VOCAB = TagVocabulary(
    implications={"very long hair": ("long_hair",)},
    groups=(
        TagGroup("hair_color", "Hair color", (TagSection("Specific colors", ("blonde_hair", "black_hair")),)),
        TagGroup("eyes_tags", "Eyes tags", (
            TagSection("Individual colors of the iris", ("blue_eyes", "green_eyes", "red_eyes")),)),
        TagGroup("hair_styles", "Hair styles", (
            TagSection("Length and volume", ("short_hair", "long_hair", "very_long_hair")),)),
        TagGroup("ears_tags", "Ears tags", (TagSection("Animal ears", ("cat_ears",)),)),
        TagGroup("image_composition", "Image composition", (TagSection("Styles", ("sketch", "realistic")),)),
    ),
)


def _files(n, text, **overrides):
    files = {f"{i:03d}.txt": text for i in range(n)}
    files.update(overrides)
    return files


def test_tag_stats_count_images_not_lines_and_keep_the_written_form():
    files = {"000.txt": "ohwx, blue_eyes\nblue eyes, smile", "001.txt": "ohwx, Blue_Eyes", "002.txt": ""}

    stats = tag_stats(files)

    assert stats[0] == TagStat("blue_eyes", 2, ("000.txt", "001.txt"))
    assert [(s.tag, s.count) for s in stats] == [("blue_eyes", 2), ("ohwx", 2), ("smile", 1)]


def test_isolated_tags_need_a_dataset_of_at_least_ten_images():
    big = tag_stats(_files(10, "ohwx, solo", **{"009.txt": "ohwx, solo, hat"}))
    small = tag_stats(_files(9, "ohwx, solo", **{"008.txt": "ohwx, solo, hat"}))

    assert [s.tag for s in isolated_tags(big, 10)] == ["hat"]
    assert isolated_tags(small, 9) == ()


def test_a_minority_value_in_a_single_value_section_is_a_contradiction():
    files = _files(10, "ohwx, blue_eyes, long_hair", **{"003.txt": "ohwx, green_eyes, long_hair"})

    found = find_contradictions(tag_stats(files), 10, VOCAB)

    assert len(found) == 1
    assert (found[0].section, found[0].dominant, found[0].dominant_count) == (
        "eyes_tags/Individual colors of the iris", "blue_eyes", 9)
    assert found[0].minority == (("green_eyes", ("003.txt",)),)


def test_tags_linked_by_an_implication_are_not_a_contradiction():
    files = _files(10, "ohwx, long_hair", **{"001.txt": "ohwx, long_hair, very_long_hair"})

    assert find_contradictions(tag_stats(files), 10, VOCAB) == ()


def test_no_contradiction_without_a_clearly_dominant_value():
    files = _files(10, "ohwx, blue_eyes", **{f"00{i}.txt": "ohwx, red_eyes" for i in range(5)})

    assert find_contradictions(tag_stats(files), 10, VOCAB) == ()


def test_character_proposals_are_constant_identity_traits():
    files = _files(10, "ohwx, 1girl, solo, blonde_hair, blue_eyes, cat_ears, smile",
                   **{"000.txt": "ohwx, 1girl, solo, blonde_hair, cat_ears", "001.txt": "ohwx, 1girl, solo, cat_ears"})

    proposals = propose_omissions(tag_stats(files), 10, "character", VOCAB, keep=("ohwx",))

    # blonde_hair 9/10, cat_ears 10/10; blue_eyes 8/10 (soglia 80%) entra, smile no: non è un tratto d'identità
    assert proposals == ("blonde_hair", "blue_eyes", "cat_ears")


def test_person_proposals_skip_animal_traits_and_already_omitted_tags():
    files = _files(10, "ohwx, blonde_hair, blue_eyes, cat_ears")

    proposals = propose_omissions(tag_stats(files), 10, "person", VOCAB, keep=("ohwx", "blue eyes"))

    assert proposals == ("blonde_hair",)


def test_style_proposals_are_constant_style_tags():
    files = _files(10, "ohwx, sketch, 1girl, blonde_hair")

    assert propose_omissions(tag_stats(files), 10, "style", VOCAB, keep=("ohwx",)) == ("sketch",)


def test_concept_proposals_skip_identity_and_generic_tags():
    files = _files(10, "ohwx, 1girl, solo, blonde_hair, umbrella, rain")

    assert propose_omissions(tag_stats(files), 10, "concept", VOCAB, keep=("ohwx",)) == ("rain", "umbrella")


def test_style_dataset_tied_to_one_subject_is_reported():
    files = _files(10, "sketch, blonde_hair, blue_eyes", **{"000.txt": "sketch, black_hair"})

    assert single_subject_traits(tag_stats(files), 10, VOCAB) == ("blonde_hair", "blue_eyes")


def test_read_tag_texts_uses_the_full_text_from_before_the_filter(tmp_path):
    from dataset_studio.config import TAGS_DIR
    from dataset_studio.project.consistency import read_tag_texts
    from dataset_studio.project.operations import apply_omit_filter
    from dataset_studio.project.project_file import Project

    folder = tmp_path / TAGS_DIR
    folder.mkdir()
    (folder / "000.txt").write_text("ohwx, blue_eyes, smile", encoding="utf-8")
    (folder / "001.txt").write_bytes(b"\xff\xfe not utf-8")
    apply_omit_filter(str(tmp_path), Project(omit_concepts=("blue eyes",)), lambda: False)

    assert read_tag_texts(str(tmp_path), lambda: False) == {"000.txt": "ohwx, blue_eyes, smile"}


def test_a_bom_is_not_part_of_the_tag():
    assert tag_stats({"000.txt": "﻿ohwx, smile"})[0].tag == "ohwx"


def test_analyze_dataset_puts_everything_together():
    from dataset_studio.project.lora_profiles import analyze_texts
    from dataset_studio.project.project_file import Project

    files = _files(10, "ohwx, blonde_hair, blue_eyes", **{"009.txt": "ohwx, blonde_hair, green_eyes, hat"})
    project = Project(lora_type="character", trigger_word="ohwx", omit_concepts=("blonde hair",))

    result = analyze_texts(files, project, VOCAB)

    assert result.images == 10
    assert [s.tag for s in result.isolated] == ["green_eyes", "hat"]
    assert [c.dominant for c in result.contradictions] == ["blue_eyes"]
    assert result.proposals == ("blue_eyes",)
    assert result.subject_traits == ()


def test_analyze_without_vocabulary_keeps_only_frequencies_and_isolated_tags():
    from dataset_studio.project.lora_profiles import analyze_texts
    from dataset_studio.project.project_file import Project

    result = analyze_texts(_files(3, "ohwx, smile"), Project(lora_type="style"), None)

    assert [(s.tag, s.count) for s in result.stats] == [("ohwx", 3), ("smile", 3)]
    assert (result.contradictions, result.proposals, result.subject_traits) == ((), (), ())


def test_analysing_an_unfiltered_dataset_does_not_create_the_database(tmp_path):
    from dataset_studio.config import PROJECT_DB_FILE, TAGS_DIR
    from dataset_studio.project.consistency import read_tag_texts

    (tmp_path / TAGS_DIR).mkdir()
    (tmp_path / TAGS_DIR / "000.txt").write_text("ohwx, smile", encoding="utf-8")

    assert read_tag_texts(str(tmp_path), lambda: False) == {"000.txt": "ohwx, smile"}
    assert not (tmp_path / PROJECT_DB_FILE).exists()


def test_files_without_tags_are_not_counted_as_images():
    from dataset_studio.project.lora_profiles import analyze_texts
    from dataset_studio.project.project_file import Project

    files = _files(4, "ohwx, blonde_hair", **{"002.txt": "﻿", "003.txt": " , \n"})

    assert analyze_texts(files, Project(), None).images == 2
