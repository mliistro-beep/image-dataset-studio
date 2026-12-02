# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Preparazione del training (fase 6): ripetizioni ed epoche, comando per Anima LoRA Studio, TOML di sd-scripts."""
import shlex
import tomllib

import pytest

from dataset_studio.project.training_plan import (
    STUDIO_PRESETS, dataset_toml, export_image_count, plan_training, project_name, studio_command,
)


def test_a_59_image_person_dataset_gets_the_real_training_of_october():
    plan = plan_training("person", 59)

    assert (plan.preset, plan.repeats, plan.epochs, plan.total_steps) == ("Person", 10, 10, 5900)


@pytest.mark.parametrize("lora_type, images, repeats", [
    ("style", 250, 1), ("character", 30, 10), ("concept", 100, 2), ("person", 5000, 1),
])
def test_repeats_reach_the_preset_samples_and_never_drop_below_one(lora_type, images, repeats):
    assert plan_training(lora_type, images).repeats == repeats


def test_steps_follow_the_batch_size():
    plan = plan_training("concept", 50, batch=4)

    assert (plan.repeats, plan.steps_per_epoch, plan.total_steps) == (4, 50, 500)


def test_no_images_is_refused():
    with pytest.raises(ValueError):
        plan_training("person", 0)


def test_presets_cover_every_lora_type():
    from dataset_studio.project.project_file import LORA_TYPES
    assert set(STUDIO_PRESETS) == set(LORA_TYPES)


@pytest.mark.parametrize("trigger, folder, expected", [
    ("ohwx woman", "ds", "ohwx_woman"), ("", "My Data-set!", "My_Data-set"), ("@@@", "", "lora"),
])
def test_project_name_is_safe_for_a_file_name(trigger, folder, expected):
    assert project_name(trigger, folder) == expected


def test_studio_command_quotes_paths_with_spaces():
    command = studio_command(plan_training("person", 59), "ohwx", "/data/Patricia Alamo/dataset_anima",
                             "/home/u/LoRA")

    assert shlex.split(command) == [
        "anima-trainer", "train", "--preset", "Person", "--project", "ohwx",
        "--dataset", "/data/Patricia Alamo/dataset_anima", "--output", "/home/u/LoRA",
        "--epochs", "10", "--repeats", "10"]


def test_dataset_toml_for_two_lines_enables_the_wildcard():
    data = tomllib.loads(dataset_toml('/d/x "y"/dataset_anima', plan_training("person", 59), "two_lines", "ohwx"))

    subset = data["datasets"][0]["subsets"][0]
    assert subset == {"image_dir": '/d/x "y"/dataset_anima', "num_repeats": 10, "caption_extension": ".txt",
                      "shuffle_caption": False, "enable_wildcard": True}
    assert data["general"]["enable_bucket"] is True and data["datasets"][0]["resolution"] == 768


def test_dataset_toml_for_tags_only_shuffles_but_keeps_the_trigger_first():
    data = tomllib.loads(dataset_toml("/d", plan_training("person", 59), "tags_only", "ohwx"))

    subset = data["datasets"][0]["subsets"][0]
    assert subset["shuffle_caption"] is True and subset["keep_tokens"] == 1 and "enable_wildcard" not in subset


def test_dataset_toml_without_trigger_has_no_keep_tokens():
    data = tomllib.loads(dataset_toml("/d", plan_training("person", 59), "tags_only", ""))

    assert "keep_tokens" not in data["datasets"][0]["subsets"][0]


def test_export_image_count_counts_images_with_their_txt(tmp_path):
    for name in ("000.png", "000.txt", "001.jpg", "002.webp", "002.txt", "notes.txt"):
        (tmp_path / name).write_text("x")

    assert export_image_count(str(tmp_path)) == 2
    assert export_image_count(str(tmp_path / "missing")) == 0


def test_exported_layout_is_read_from_the_files_not_from_the_combo(tmp_path):
    from dataset_studio.project.training_plan import exported_layout
    (tmp_path / "000.txt").write_text("ohwx, smile\n", encoding="utf-8")
    assert exported_layout(str(tmp_path), "two_lines") == "one_line"
    assert exported_layout(str(tmp_path), "tags_only") == "tags_only"
    (tmp_path / "001.txt").write_text("ohwx, smile\nohwx, A woman.", encoding="utf-8")
    assert exported_layout(str(tmp_path), "tags_only") == "two_lines"


def test_toml_stays_valid_with_control_and_non_ascii_characters_in_the_path():
    path = "/d/caf\x7f é 写真/dataset_anima"

    text = dataset_toml(path, plan_training("person", 59), "one_line", "")

    assert text.isascii() and tomllib.loads(text)["datasets"][0]["subsets"][0]["image_dir"] == path


def test_a_path_that_is_not_utf8_cannot_go_into_a_toml():
    # Un nome di file con byte non UTF-8 arriva da Python come surrogato: TOML non lo può rappresentare
    with pytest.raises(UnicodeError):
        dataset_toml("/d/caf\udcff", plan_training("person", 59), "one_line", "")


def test_keep_tokens_counts_every_part_of_the_trigger():
    data = tomllib.loads(dataset_toml("/d", plan_training("person", 59), "tags_only", "mychar, 1girl"))

    assert data["datasets"][0]["subsets"][0]["keep_tokens"] == 2


def test_project_name_never_starts_with_a_dash():
    assert project_name("-x", "") == "x"


def test_the_layout_recorded_by_the_export_wins_over_the_combo(tmp_path):
    from dataset_studio.project.format_profiles import export_dataset
    from dataset_studio.project.project_file import Project
    from dataset_studio.project.training_plan import exported_layout
    from PIL import Image
    (tmp_path / "original_dataset").mkdir()
    (tmp_path / "dataset_tags").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "original_dataset" / "000.png")
    (tmp_path / "dataset_tags" / "000.txt").write_text("smile", encoding="utf-8")
    result = export_dataset(str(tmp_path), "anima", "one_line", Project(), frozenset(), lambda: False)

    assert exported_layout(result.folder, "tags_only") == "one_line"
