# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Profili di formato (fase 5): ordine dei tag per Anima, righe di tag e caption, esportazione in una cartella."""
import os

import pytest

from dataset_studio.project.project_file import Project

CHARACTERS = frozenset({"hatsune miku"})
DEFAULT = Project()


def _entry(tags, caption="", project=DEFAULT, layout="two_lines", profile="anima"):
    from dataset_studio.project.format_profiles import format_entry
    return format_entry(profile, layout, tags, caption, project, CHARACTERS)


def test_anima_orders_trigger_count_character_series_artist_then_general_tags():
    project = Project(lora_type="style", trigger_word="ohwx", series="Vocaloid", artist="big chungus")

    line = _entry("smile, hatsune_miku, 1girl, long_hair, masterpiece", project=project)

    assert line == "ohwx, 1girl, hatsune miku, vocaloid, @big chungus, smile, long hair"


def test_anima_uses_the_artist_only_for_style_loras():
    project = Project(lora_type="character", trigger_word="ohwx", artist="someone")

    assert _entry("1girl, smile", project=project) == "ohwx, 1girl, smile"


@pytest.mark.parametrize("quality", ["masterpiece", "best_quality", "worst quality", "score_7", "score_8_up"])
def test_anima_drops_quality_tags(quality):
    assert _entry(f"{quality}, smile") == "smile"


def test_anima_reads_every_line_and_drops_duplicates_and_the_trigger_in_any_spelling():
    project = Project(trigger_word="OhWx")

    assert _entry("ohwx, smile\nSmile, 2girls\n", project=project) == "OhWx, 2girls, smile"


def test_two_lines_puts_each_caption_line_under_the_tags_with_the_trigger():
    project = Project(trigger_word="ohwx")

    text = _entry("1girl, smile", "A woman smiling.\nohwx, A portrait.\n", project=project)

    assert text == "ohwx, 1girl, smile\nohwx, A woman smiling.\nohwx, A portrait."


def test_one_line_joins_the_tags_and_the_first_caption_without_repeating_the_trigger():
    project = Project(trigger_word="ohwx")

    text = _entry("1girl, smile", "ohwx, A woman smiling.\nA portrait.", project=project, layout="one_line")

    assert text == "ohwx, 1girl, smile. A woman smiling."


def test_tags_only_ignores_the_caption_and_no_caption_gives_the_tags_alone():
    assert _entry("smile", "A woman.", layout="tags_only") == "smile"
    assert _entry("smile", "", layout="two_lines") == "smile"


def test_generic_profile_keeps_the_tags_as_written():
    text = _entry("ohwx, Long_Hair, masterpiece", "A woman.", project=Project(trigger_word="ohwx"), profile="generic")

    assert text == "ohwx, Long_Hair, masterpiece\nohwx, A woman."


def _dataset(tmp_path, tags, captions=None):
    from PIL import Image

    from dataset_studio.config import CAPTIONS_DIR, TAGS_DIR
    (tmp_path / "original_dataset").mkdir()
    (tmp_path / TAGS_DIR).mkdir()
    (tmp_path / CAPTIONS_DIR).mkdir()
    for name, text in tags.items():
        Image.new("RGB", (8, 8)).save(tmp_path / "original_dataset" / name)
        if text is not None:
            (tmp_path / TAGS_DIR / (name[:-4] + ".txt")).write_text(text, encoding="utf-8")
    for name, text in (captions or {}).items():
        (tmp_path / CAPTIONS_DIR / name).write_text(text, encoding="utf-8")
    return str(tmp_path)


def _export(base, layout="two_lines", project=DEFAULT, should_stop=lambda: False):
    from dataset_studio.project.format_profiles import export_dataset
    return export_dataset(base, "anima", layout, project, CHARACTERS, should_stop)


def test_export_copies_images_and_writes_formatted_txt_leaving_sources_alone(tmp_path):
    base = _dataset(tmp_path, {"000.png": "smile, 1girl", "001.png": "smile", "002.png": None},
                    {"000.txt": "A woman."})
    before = {p: (tmp_path / "dataset_tags" / p).read_text() for p in ("000.txt", "001.txt")}

    result = _export(base)

    out = tmp_path / "dataset_anima"
    assert result.written == 2 and result.without_tags == 1 and result.errors == ()
    assert sorted(p for p in os.listdir(out) if not p.startswith(".")) == ["000.png", "000.txt", "001.png", "001.txt"]
    assert (out / "000.txt").read_text(encoding="utf-8") == "1girl, smile\nA woman."
    assert {p: (tmp_path / "dataset_tags" / p).read_text() for p in before} == before


def test_export_again_removes_what_is_no_longer_in_the_dataset(tmp_path):
    base = _dataset(tmp_path, {"000.png": "smile", "001.png": "smile"})
    _export(base)
    os.remove(tmp_path / "dataset_tags" / "001.txt")

    result = _export(base)

    assert not (tmp_path / "dataset_anima" / "001.png").exists() and result.removed == 2


def test_export_refuses_a_folder_it_did_not_create(tmp_path):
    from dataset_studio.project.format_profiles import ExportFolderError
    base = _dataset(tmp_path, {"000.png": "smile"})
    (tmp_path / "dataset_anima").mkdir()
    (tmp_path / "dataset_anima" / "mine.txt").write_text("keep me")

    with pytest.raises(ExportFolderError):
        _export(base)

    assert (tmp_path / "dataset_anima" / "mine.txt").read_text() == "keep me"


def test_export_stops_on_request(tmp_path):
    base = _dataset(tmp_path, {"000.png": "smile"})

    with pytest.raises(InterruptedError):
        _export(base, should_stop=lambda: True)


def test_anima_does_not_double_an_at_sign_typed_by_the_user():
    project = Project(lora_type="style", artist=" @big chungus")

    assert _entry("smile", project=project) == "@big chungus, smile"


def test_a_trigger_that_starts_a_longer_word_is_not_cut_from_the_caption():
    project = Project(trigger_word="ann")

    assert _entry("smile", "Annabelle stands here.", project=project) == "ann, smile\nann, Annabelle stands here."
    assert _entry("smile", "ann, A woman.", project=project, layout="one_line") == "ann, smile. A woman."


def test_export_replaces_a_symlink_instead_of_writing_through_it(tmp_path):
    base = _dataset(tmp_path, {"000.png": "smile"})
    _export(base)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep")
    out = tmp_path / "dataset_anima"
    os.remove(out / "000.png")
    os.symlink(outside, out / "000.png")
    os.utime(tmp_path / "original_dataset" / "000.png", (1, 1))

    _export(base)

    assert outside.read_bytes() == b"keep" and not os.path.islink(out / "000.png")


def test_export_removes_only_what_it_wrote_before(tmp_path):
    base = _dataset(tmp_path, {"000.png": "smile", "001.png": "smile"})
    _export(base)
    (tmp_path / "dataset_anima" / "notes.md").write_text("mine")
    os.remove(tmp_path / "dataset_tags" / "001.txt")

    result = _export(base)

    assert (tmp_path / "dataset_anima" / "notes.md").read_text() == "mine" and result.removed == 2


def test_only_a_folder_created_by_the_export_counts_as_an_export(tmp_path):
    from dataset_studio.project.format_profiles import is_export_folder
    base = _dataset(tmp_path, {"000.png": "smile"})
    assert not is_export_folder(str(tmp_path / "dataset_anima"))
    _export(base)
    assert is_export_folder(str(tmp_path / "dataset_anima"))
