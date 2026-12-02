# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Dalla caption ai tag (fase 5): estrazione dal testo e confronto con i tag di WD14.
I casi vengono dalla misura del 02/12 su 48 caption reali di JoyCaption."""
import pytest

from dataset_studio.danbooru.vocab import TagVocabulary

TAGS = [{"name": n, "category": c} for n, c in [
    ("long_hair", "0"), ("black_hair", "0"), ("blonde_hair", "0"), ("brown_hair", "0"), ("short_hair", "0"),
    ("blue_eyes", "0"), ("green_eyes", "0"), ("sports_bra", "0"), ("sneakers", "0"), ("tattoo", "0"),
    ("arm_tattoo", "0"), ("orange_(fruit)", "0"), ("camera", "0"), ("overalls", "0"), ("light", "0"),
    ("greyscale", "0"), ("muscular", "0"), ("t-shirt", "0"), ("earrings", "0"), ("glasses", "0"),
    ("makeup", "0"), ("red_dress", "0"), ("standing", "0"), ("dark_skin", "0"), ("pale_skin", "0"),
    ("hatsune_miku", "4"), ("general", "9"), ("^_^", "0"), ("smile", "0"),
]]
VOCAB = TagVocabulary(
    aliases={"yellow hair": "blonde_hair", "orange": "orange_(fruit)", "black and white": "greyscale",
             "sport bra": "sports_bra", "unknown alias": "not_in_the_tagger"},
    implications={"arm tattoo": ("tattoo",)})


@pytest.fixture
def cvocab():
    from dataset_studio.project.caption_tags import build_caption_vocab
    return build_caption_vocab(TAGS, VOCAB)


def _extract(text, cvocab):
    from dataset_studio.project.caption_tags import extract_tags
    return extract_tags(text, cvocab)


def test_longest_phrase_wins_and_tags_keep_the_csv_spelling(cvocab):
    assert _extract("She wears a sports bra and sneakers.", cvocab) == ("sports_bra", "sneakers")


def test_aliases_lead_to_the_tagger_tag(cvocab):
    assert _extract("A woman with yellow hair in a sport bra.", cvocab) == ("blonde_hair", "sports_bra")


def test_adjectives_in_a_row_go_to_the_noun(cvocab):
    assert set(_extract("She has long black hair.", cvocab)) == {"long_hair", "black_hair"}


def test_plural_in_the_text_finds_the_singular_tag_but_not_the_reverse(cvocab):
    assert _extract("Two tattoos on her legs.", cvocab) == ("tattoo",)
    assert _extract("The overall look is casual.", cvocab) == ()


@pytest.mark.parametrize("text", [
    "a stationary bike with orange details",       # alias verso un tag con parentesi
    "her gaze is aimed at the camera",              # parola ambigua da sola
    "soft light from the window",
    "sneaker soles in black and white accents",     # tranne sneakers, che è giusto
])
def test_measured_false_positives_are_not_extracted(text, cvocab):
    assert set(_extract(text, cvocab)) <= {"sneakers"}


def test_hyphens_and_case_do_not_matter(cvocab):
    assert _extract("A Black T-Shirt.", cvocab) == ("t-shirt",)


def test_negated_phrases_are_skipped(cvocab):
    assert _extract("She wears no makeup and no glasses, without earrings.", cvocab) == ()


def test_character_and_rating_tags_are_not_extracted(cvocab):
    assert _extract("Hatsune Miku in general.", cvocab) == ()


def test_each_tag_once_in_order_of_appearance(cvocab):
    assert _extract("Sneakers. A tattoo. More sneakers and another tattoo.", cvocab) == ("sneakers", "tattoo")


def test_a_lowercase_trigger_prefix_is_ignored_like_any_unknown_word(cvocab):
    assert _extract("ptrl, a muscular woman standing", cvocab) == ("muscular", "standing")


def _compare(caption, tags, cvocab, excluded=()):
    from dataset_studio.project.caption_tags import compare_texts
    return compare_texts(caption, tags, cvocab, VOCAB, excluded)


def test_hair_colour_disagreement_is_a_contradiction_not_a_proposal(cvocab):
    result = _compare("A woman with black hair.", "1girl, blonde hair", cvocab)

    assert result.contradictions == ((("black_hair",), ("blonde hair",)),)
    assert result.missing == ()


def test_overlapping_colours_are_not_a_contradiction(cvocab):
    result = _compare("Black and brown hair.", "black_hair", cvocab)

    assert result.contradictions == () and result.missing == ()


def test_a_family_missing_from_the_tags_is_proposed(cvocab):
    assert _compare("long blonde hair", "1girl, long hair", cvocab).missing == ("blonde_hair",)


def test_tags_already_written_or_implied_are_not_proposed(cvocab):
    result = _compare("A muscular woman with a tattoo, sneakers.", "Muscular, arm_tattoo", cvocab)

    assert result.missing == ("sneakers",)


def test_excluded_concepts_are_never_proposed(cvocab):
    assert _compare("muscular, sneakers", "1girl", cvocab, excluded=("Sneakers",)).missing == ("muscular",)


def test_written_tags_are_read_from_every_line(cvocab):
    assert _compare("sneakers, smile", "1girl, smile\nsneakers\n", cvocab).missing == ()


@pytest.mark.parametrize("text", ["her facial expression is calm", "full lips", "long legs and thighs",
                                  "a tattoo on her right thigh"])
def test_body_words_from_a_description_are_not_tags(text):
    from dataset_studio.project.caption_tags import build_caption_vocab, extract_tags
    tags = TAGS + [{"name": n, "category": "0"} for n in ("facial", "lips", "legs", "thighs")]
    cvocab = build_caption_vocab(tags, TagVocabulary(aliases={"thigh": "thighs"}))

    assert set(extract_tags(text, cvocab)) <= {"tattoo"}


@pytest.mark.parametrize("text", ["She has no long hair.", "She has no blue eyes.", "without black hair"])
def test_negation_also_stops_two_word_tags(text, cvocab):
    assert _extract(text, cvocab) == ()
