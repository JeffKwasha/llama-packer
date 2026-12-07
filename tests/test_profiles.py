"""profiles.yaml key validation."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from llama_packer.profiles import check_profiles, validate_profiles_keys


def test_unknown_profiles_key_warns_with_a_hint(caplog):  # §PROFILES_AUTHORING_PROFILES_YAML
    # nothing reads warns (with a near-miss hint) instead of doing nothing.
    log = logging.getLogger("t")
    with caplog.at_level(logging.WARNING):
        validate_profiles_keys({"override": [], "taks": {}}, log)
    msgs = [r.message for r in caplog.records]
    assert any("unknown key 'override'" in m
               and "did you mean 'overrides'" in m for m in msgs)
    assert any("unknown key 'taks'" in m and "did you mean 'tasks'" in m
               for m in msgs)


def test_check_profiles_names_every_nested_error():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {"temperatur": 0.5}},
        "tasks": {"chat": {"role": "chat"}},
        "matrix": {"auto_paralel": False, "sets": ["x"]},
        "pools": {"default": {"resserve_extra": "4G"}, "ram": "2G"},
        "hardware": {"basline_mb": "512m"},
        "dirs": {"ocr": "ocr"},
    })
    text = "\n".join(problems)
    assert "profiles.default: unknown key 'temperatur'" in text
    assert "tasks.chat: endpoint is required" in text
    assert "matrix: unknown key 'auto_paralel'" in text
    assert "matrix.sets: must be a mapping" in text
    assert "pools.default: unknown key 'resserve_extra'" in text
    assert "pools.ram: must be a mapping" in text
    assert "hardware: unknown key 'basline_mb'" in text
    assert "dirs: retired" in text


def test_check_profiles_accepts_llama_server_bin():  # §LLAMA_SERVER_BACKEND_PROFILES_YAML
    # llama_server.bin is the first tier for the llama.cpp binary.
    problems = check_profiles({
        "profiles": {"default": {}},
        "llama_server": {"bin": "/opt/llama/tools/llama-server"},
    })
    assert "bin" not in "\n".join(problems), problems


def test_check_profiles_validates_sets_and_retired_routing():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {}},
        "routing": {"use": "turbo"},
        "matrix": {"sets": {"rag": 1}},
    })
    text = "\n".join(problems)
    assert "routing: retired" in text
    assert "matrix.sets.rag: must be an expression string" in text


def test_matrix_sets_are_accepted_and_select_the_router():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {}},
        "matrix": {"sets": {"rag": "chat & embeddings"}},
    })
    assert problems == []


def test_matrix_sets_expand_roles_to_entry_ids():  # §PROFILES_AUTHORING_PROFILES_YAML
    from llama_packer.__main__ import _expand_matrix_sets

    got = _expand_matrix_sets(
        {"rag": "chat & embeddings", "solo": "chat"},
        {"c1": "chat", "c2": "chat", "e1": "embeddings"},
        {"c1": ["c1"], "c2": ["c2"], "e1": ["e1"]})
    assert got["rag"] == "(c1 | c2) & e1"
    assert got["solo"] == "(c1 | c2)"
    assert _expand_matrix_sets({}, {}, {}) == {}


def test_check_profiles_accepts_the_example():  # §PROFILES_AUTHORING_PROFILES_YAML
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / "profiles.yaml.example").read_text())
    assert check_profiles(cfg) == []


def test_check_mode_exits_before_discovery(tmp_path):  # §PROFILES_AUTHORING_PROFILES_YAML
    from llama_packer.__main__ import main

    good = tmp_path / "good.yaml"
    good.write_text("profiles:\n  default:\n")
    main(["llama-packer", "--check", "--profiles", str(good)])

    bad = tmp_path / "bad.yaml"
    bad.write_text("profiles:\n  default:\n    temperatur: 0.5\n")
    with pytest.raises(SystemExit) as exc:
        main(["llama-packer", "--check", "--profiles", str(bad)])
    assert exc.value.code == 1


def test_retired_set_placeholders_error():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    # __CHAT_VARS__/__COLOAD_VARS__ placeholders are retired.
    problems = check_profiles({
        "profiles": {"default": {}},
        "matrix": {"sets": {"rag": "__CHAT_VARS__ & emb",
                            "voice": "chat & __COLOAD_VARS__"}},
    })
    text = "\n".join(problems)
    assert text.count("are retired") == 2


def test_task_intent_is_accepted():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    # The parser reads intent; the validator must mirror it.
    problems = check_profiles({
        "profiles": {"default": {}},
        "tasks": {"chat": {"endpoint": "openai.chat.completions",
                           "intent": "converse"}},
    })
    assert problems == []


def test_retired_and_invalid_keys_are_reported_once():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {}},
        "matrix": {"sets": "not-a-map", "embed_context": 4096},
        "routing": {"use": "turbo"},
    })
    text = "\n".join(problems)
    assert text.count("matrix.sets: must be a mapping") == 1
    assert text.count("routing: retired") == 1
    assert "unknown top-level key 'routing'" not in text
    assert "matrix.embed_context: retired" in text
    assert "routing.use" not in text


def test_task_device_is_validated():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    problems = check_profiles({
        "profiles": {"default": {}},
        "tasks": {"chat": {"endpoint": "openai.chat.completions",
                           "device": "gpu"}},
    })
    assert any("tasks.chat.device" in p for p in problems)


def test_check_profiles_accepts_short_and_id_tokens():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {}},
        "tasks": {"chat": {"endpoint": "openai.chat.completions",
                           "short": "c"}},
        "id_tokens": {"short": {"hh": ["huihui"]}, "drop": ["gguf"],
                      "legacy_aliases": False},
    })
    assert problems == []


def test_check_profiles_reports_bad_short_and_id_tokens():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {}},
        "tasks": {"chat": {"endpoint": "openai.chat.completions",
                           "short": "c"},
                  "coding": {"endpoint": "openai.chat.completions",
                             "short": "c"}},
        "id_tokens": {"short": {"a": ["foo"], "b": ["foo"]},
                      "legacy_aliases": "yes"},
    })
    text = "\n".join(problems)
    assert "short" in text and "'c'" in text
    assert "foo" in text
    assert "legacy_aliases" in text


def test_memory_margin_accepts_units():  # §PROFILES_AUTHORING_PROFILES_YAML
    from llama_packer.profiles import Profiles
    for raw, want in (("256m", 256), ("1G", 1024)):
        assert (Profiles({"hardware": {"memory_margin": raw}})
                .memory_margin_mib) == want
    for bad in (256, "0", "lots"):
        with pytest.raises(ValueError):
            Profiles({"hardware": {"memory_margin": bad}}).memory_margin_mib


def test_check_profiles_memory_margin_forms():  # §PROFILES_AUTHORING_PROFILES_YAML
    ok = check_profiles({"profiles": {"default": {}},
                         "hardware": {"memory_margin": "512m"}})
    assert not [p for p in ok if "memory_margin" in p]
    for bad in ("lots", -5, 1.5, True, 256, "0"):
        problems = check_profiles({"profiles": {"default": {}},
                                   "hardware": {"memory_margin": bad}})
        assert any("memory_margin" in p for p in problems), bad


def test_check_profiles_rejects_bare_memory_values():  # §PROFILES_AUTHORING_PROFILES_YAML
    problems = check_profiles({
        "profiles": {"default": {"spare": 4096}},
        "defaults": {"spare": 512},
        "hardware": {"vram": 32768, "baseline": 512,
                     "unified_system": 8192, "host_pressure": 2048},
        "pools": {"default": {"spare": 512}},
    })
    text = "\n".join(problems)
    for label in ("profiles.default.spare", "defaults.spare", "hardware.vram",
                  "hardware.baseline", "hardware.unified_system",
                  "hardware.host_pressure", "pools.default.spare"):
        assert label in text, label


def test_check_profiles_rejects_bad_host_pool():  # §PROFILES_AUTHORING_PROFILES_YAML
    for bad in ("abc%", "101%", "2048"):
        problems = check_profiles({"profiles": {"default": {}},
                                   "hardware": {"host_pool": bad}})
        assert any("host_pool" in p for p in problems), bad
    ok = check_profiles({"profiles": {"default": {}},
                         "hardware": {"host_pool": "50%"}})
    assert not [p for p in ok if "host_pool" in p]
    stale = check_profiles({"profiles": {"default": {}},
                            "pools": {"default": {"vram": "8G"}}})
    assert any("unknown key 'vram'" in p for p in stale)


def test_parse_mem_mb_requires_a_unit_on_demand():  # §SPEC_SPECIFICATION_ALLOCATION
    from llama_packer.utils import parse_mem_mb
    with pytest.raises(ValueError, match="needs a unit suffix"):
        parse_mem_mb("512", require_unit=True)
    with pytest.raises(ValueError, match="invalid memory value"):
        parse_mem_mb("lots", require_unit=True)
    assert parse_mem_mb("512", 30000) == 512
