"""Model id shortening: the fleet token registry and its collision algebra."""

from __future__ import annotations

from llama_packer import ids
from llama_packer.utils import slugify


def test_longest_match_wins():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"dt": ["davidau-turbo"], "t": ["turbo"]}})
    assert ids.shorten("davidau-turbo-9b") == "dt-9b"


def test_match_is_position_independent():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"hh": ["huihui"], "hcs": ["hauhaucs"]}})
    assert ids.shorten("huihui-qwen3-9b") == "hh-qwen3-9b"
    assert ids.shorten("qwen35-9b-hauhaucs") == "qwen35-9b-hcs"


def test_composed_real_cases():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"mcpv": ["minicpm-v"]}})
    assert (ids.shorten(slugify("NousResearch_Nous-Hermes-2-Vision"))
            == "nousresearch_nous-hermes-2-vision")
    assert (ids.shorten(slugify("Qwen3-Embedding-0.6B-Q8_0"))
            == "qwen3-embedding-06b-q8_0")
    assert ids.shorten(slugify("MiniCPM-V-4.7-35B-A3B")) == "mcpv-47-35b-a3b"


def test_unknown_passes_through():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"hh": ["huihui"]}})
    assert ids.shorten("acme-7b") == "acme-7b"


def test_drop_removes_only_listed_phrases():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"drop": ["gguf"]})
    assert ids.shorten("q4-gguf") == "q4"
    assert ids.shorten("q4-q8") == "q4-q8"


def test_synonyms_share_one_code():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"m": ["ministral", "minstral"]}})
    assert ids.shorten("ministral-3b") == "m-3b"
    assert ids.shorten("minstral-3b") == "m-3b"


def test_phrase_under_two_codes_is_an_error():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    problems = ids.validate({"short": {"a": ["foo"], "b": ["foo"]}})
    assert len(problems) == 1
    assert "'a'" in problems[0] and "'b'" in problems[0]


def test_code_that_is_a_phrase_is_an_error():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    problems = ids.validate({"short": {"q4": ["qwen4"], "x": ["q4"]}})
    assert problems


def test_phrase_in_short_and_drop_is_an_error():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    problems = ids.validate({"short": {"g": ["gguf"]}, "drop": ["gguf"]})
    assert problems


def test_bad_code_and_phrase_are_errors():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    problems = ids.validate({"short": {"Bad.Code": ["acme"],
                                       "ok": ["not valid"]}})
    assert len(problems) == 2


def test_non_bool_legacy_aliases_is_an_error():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    assert ids.validate({"legacy_aliases": "yes"})


def test_unknown_id_tokens_key_is_an_error():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    assert ids.validate({"shorten": {}})


def test_idempotent_over_a_stem_derived_fixture():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"hh": ["huihui"], "b": ["abliterated"]},
                   "drop": ["gguf"]})
    for stem in ("huihui-qwen3-4b-abliterated", "acme-7b-gguf",
                 "nousresearch_nous-hermes-2-vision"):
        once = ids.shorten(slugify(stem))
        assert ids.shorten(once) == once


def test_drop_can_empty_a_unit():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"drop": ["gguf"]})
    assert ids.shorten("gguf") == ""


def test_collapsing_codes_reports_the_single_cause():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"mcpv": ["minicpm-v"]}})
    assert ids.collapsing_codes("minicpm-v-47", "mcpv-47") == ("mcpv",)


def test_collapsing_codes_reports_every_cause():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"a": ["x", "z"], "b": ["y", "w"]}})
    assert ids.collapsing_codes("x-y", "z-w") == ("a", "b")


def test_collapsing_codes_never_blames_an_explicit_side():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    ids.configure({"short": {"mcpv": ["minicpm-v"]}})
    assert (ids.collapsing_codes("minicpm-v-47", "mcpv-47",
                                 right_shortenable=False) == ("mcpv",))
    assert (ids.collapsing_codes("mcpv-47", "minicpm-v-47",
                                 left_shortenable=False) == ("mcpv",))
    assert (ids.collapsing_codes("mcpv-47", "mcpv-47",
                                 left_shortenable=False,
                                 right_shortenable=False) == ())


def test_legacy_aliases_defaults_false_and_follows_configure():  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    assert ids.legacy_aliases() is False
    ids.configure({"legacy_aliases": True})
    assert ids.legacy_aliases() is True
    ids.reset()
    assert ids.legacy_aliases() is False
