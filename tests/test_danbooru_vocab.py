# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Vocabolario Danbooru: alias, implicazioni e tag group (logica pura)."""
from dataset_studio.danbooru.vocab import (
    TagGroup, TagSection, TagVocabulary, canonical_tag, group_tags, group_title, parse_aliases, parse_implications,
    parse_tag_group, redundant_tags, unknown_group_refs, vocabulary_from_dict, vocabulary_to_dict,
)


def _vocab(**kwargs) -> TagVocabulary:
    return TagVocabulary(**kwargs)


def test_parse_aliases_keeps_only_active_rows():
    rows = [
        {"antecedent_name": "old_name", "consequent_name": "new_name", "status": "active"},
        {"antecedent_name": "gone", "consequent_name": "other", "status": "deleted"},
    ]
    assert parse_aliases(rows) == {"old name": "new_name"}


def test_parse_implications_groups_consequents_by_antecedent():
    rows = [
        {"antecedent_name": "very_long_hair", "consequent_name": "long_hair", "status": "active"},
        {"antecedent_name": "absurdly_long_hair", "consequent_name": "very_long_hair", "status": "active"},
        {"antecedent_name": "x", "consequent_name": "y", "status": "retired"},
    ]
    assert parse_implications(rows) == {
        "very long hair": ("long_hair",),
        "absurdly long hair": ("very_long_hair",),
    }


def test_canonical_tag_keeps_the_written_style():
    vocab = _vocab(aliases={"old name": "new_name"})
    assert canonical_tag("old_name", vocab) == "new_name"
    assert canonical_tag("Old Name", vocab) == "new name"
    assert canonical_tag("unknown tag", vocab) == "unknown tag"


def test_redundant_tags_follow_implications_transitively():
    vocab = _vocab(implications={
        "absurdly long hair": ("very_long_hair",),
        "very long hair": ("long_hair",),
    })
    tags = ["1girl", "long hair", "absurdly_long_hair", "blue eyes"]
    assert redundant_tags(tags, vocab) == ["long hair"]


def test_redundant_tags_survive_implication_cycles():
    vocab = _vocab(implications={"a": ("b",), "b": ("a",)})
    assert redundant_tags(["c"], vocab) == []


def test_group_title_from_wiki_title():
    assert group_title("tag_group:eyes_tags") == "Eyes tags"
    assert group_title("tag_group:hair_color") == "Hair color"


EYES_PAGE = """[See [[tag groups]].]

h4#iris. Iris

h6#icolor. Individual colors of the iris

* [[aqua eyes]]
* [[Blue Eyes|blue]]

h6#pupils. Pupils

* [[slit pupils]] (cat-like)
** [[heart-shaped pupils]]

h4#also. See also

* [[tag group:face tags]]
* [[List of eye colors]]
"""


def test_parse_tag_group_collects_tags_by_section():
    group = parse_tag_group("tag_group:eyes_tags", EYES_PAGE)
    assert group == TagGroup("eyes_tags", "Eyes tags", (
        TagSection("Individual colors of the iris", ("aqua_eyes", "blue_eyes")),
        TagSection("Pupils", ("slit_pupils", "heart-shaped_pupils")),
    ))


def test_parse_tag_group_puts_tags_before_any_heading_in_an_untitled_section():
    group = parse_tag_group("tag_group:colors", "* [[red]]\n* [[blue]]\n")
    assert group.sections == (TagSection("", ("red", "blue")),)


def test_vocabulary_round_trips_through_a_dict():
    vocab = _vocab(
        aliases={"old": "new"},
        implications={"a": ("b",)},
        groups=(TagGroup("eyes_tags", "Eyes tags", (TagSection("Iris", ("blue_eyes",)),)),),
    )
    assert vocabulary_from_dict(vocabulary_to_dict(vocab)) == vocab


def test_group_tags_expands_whole_groups_and_single_sections():
    vocab = _vocab(groups=(
        TagGroup("eyes_tags", "Eyes tags", (
            TagSection("Iris", ("blue_eyes", "red_eyes")),
            TagSection("Pupils", ("slit_pupils",)),
        )),
        TagGroup("hair_color", "Hair color", (TagSection("", ("red_hair",)),)),
    ))
    assert group_tags(("eyes_tags/Pupils", "hair_color"), vocab) == ("slit_pupils", "red_hair")
    assert group_tags(("eyes_tags",), vocab) == ("blue_eyes", "red_eyes", "slit_pupils")
    # Un riferimento che il vocabolario non conosce più si ignora
    assert group_tags(("missing", "eyes_tags/Gone"), vocab) == ()


def test_an_untitled_section_is_not_the_whole_group():
    vocab = _vocab(groups=(TagGroup("g", "G", (TagSection("", ("a",)), TagSection("Other", ("b",)))),))
    assert group_tags(("g/",), vocab) == ("a",)


def test_sections_with_the_same_title_are_merged():
    group = parse_tag_group("tag_group:g", "h4. Misc\n* [[a]]\nh4. Misc\n* [[b]]\n* [[a]]\n")
    assert group.sections == (TagSection("Misc", ("a", "b")),)


def test_tags_that_imply_each_other_are_not_both_redundant():
    vocab = _vocab(implications={"a": ("b",), "b": ("a",), "c": ("a",)})
    assert redundant_tags(["a", "b"], vocab) == []
    assert redundant_tags(["a", "b", "c"], vocab) == ["a", "b"]


def test_canonical_tag_can_follow_the_style_of_the_line():
    vocab = _vocab(aliases={"longhair": "long_hair"})
    assert canonical_tag("longhair", vocab, spaces=True) == "long hair"
    assert canonical_tag("longhair", vocab, spaces=False) == "long_hair"


def test_unknown_group_refs_are_listed():
    vocab = _vocab(groups=(TagGroup("g", "G", (TagSection("S", ("a",)),)),))
    assert unknown_group_refs(("g", "g/S", "g/Gone", "missing"), vocab) == ("g/Gone", "missing")
