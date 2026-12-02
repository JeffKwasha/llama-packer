"""Pattern-scoped override rules: matching, last-wins, path resolution."""

from __future__ import annotations

import pytest

from llama_packer.overrides import rule_matches, resolve_setting_paths
from llama_packer.scope import ScopeStack


def _run(models, profiles_cfg=None, avail=None):
    """Push *profiles_cfg* override rules and run the full model pipeline."""
    stack = ScopeStack(avail=avail)
    stack.push(profiles_cfg or {}, origin="profiles.yaml")
    for m in models:
        stack.apply_rules(m)
        m.resolve_companions()
        stack.finalize(m)
    return models


def test_rule_matches_regex_on_base_model(make_model):  # §SPEC_SPECIFICATION_RULES
    m = make_model("q", base_model="qwen3.8")
    assert rule_matches({"base_model": "qwen3\\.[68]"}, m)
    assert not rule_matches({"base_model": "llama"}, m)


def test_rule_matches_requires_all_fields(make_model):  # §SPEC_SPECIFICATION_RULES
    m = make_model("q", base_model="qwen3.6", parameters="35B-A3B")
    # both fields must match
    assert rule_matches({"base_model": "qwen3\\.6", "parameters": "35B"}, m)
    # one misses
    assert not rule_matches({"base_model": "qwen3\\.6", "parameters": "70B"}, m)


def test_rule_matches_invalid_regex(make_model, caplog):  # §SPEC_SPECIFICATION_RULES
    import logging
    m = make_model("q", base_model="qwen3.6")
    with caplog.at_level(logging.WARNING):
        assert not rule_matches({"base_model": "[unclosed"}, m)
    assert any("invalid regex" in r.message for r in caplog.records)


def test_apply_overrides_last_wins_per_key(make_model, tmp_path):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_OVERRIDES
    profiles = {
        "overrides": [
            {"when": {"base_model": "qwen3\\.6"}, "backend": "vllm-docker",
             "hf_repo": "org/old"},
            {"when": {"name": "qwen3-27b"}, "hf_repo": "org/new"},
        ],
    }
    m = make_model("qwen3-27b", base_model="qwen3.6", name="qwen3-27b")
    _run([m], profiles)
    assert m.backend == "vllm-docker"          # first rule set it
    assert m.hf_repo == "org/new"             # last-wins per key (name rule)


def test_apply_overrides_sidecar_seed(make_model, tmp_path):  # §SPEC_SPECIFICATION_RULES
    # A sidecar-declared setting survives when no rule overrides it.
    profiles = {"overrides": [{"when": {"base_model": "qwen"}, "backend": "vllm"}]}
    m = make_model("q", base_model="qwen3.8", name="qwen3-8", cli_args="--seed 1")
    _run([m], profiles)
    assert m.backend == "vllm"
    assert m.frontmatter["cli_args"] == "--seed 1"


def test_apply_overrides_backend_is_alien(make_model, caplog):  # §SPEC_SPECIFICATION_BACKEND
    import logging
    profiles = {"overrides": [{"when": {"base_model": "qwen"}, "backend": "bogus"}]}
    m = make_model("qwen3-8", base_model="qwen3.8", name="qwen3-8")
    with caplog.at_level(logging.WARNING):
        _run([m], profiles, avail={"llama_bin": "/opt/llama-server"})
    assert any("not a sidecar key" in r.message for r in caplog.records)
    assert m.backend == "llama-server"


def test_rule_matches_when_true_matches_all(make_model):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_OVERRIDES
    assert rule_matches(True, make_model("a"))
    assert rule_matches(True, make_model("b", base_model="whatever"))


def test_missing_when_stops_run(make_model, tmp_path):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_OVERRIDES
    # A rule without 'when' is a config error that must abort the run —
    # silently ignoring it would compound the misconfiguration.
    for bad in (
        {"backend": "vllm"},                       # no when at all
        {"when": None, "backend": "vllm"},         # null when
        {"when": {}, "backend": "vllm"},           # empty when
    ):
        with pytest.raises(SystemExit, match="missing 'when'"):
            _run([make_model("q")], {"overrides": [bad]})


def test_non_mapping_when_stops_run(make_model):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_OVERRIDES
    with pytest.raises(SystemExit, match="'when' must be a mapping"):
        _run(
        [make_model("q")],
        {"overrides": [{"when": "qwen", "backend": "vllm"}]},
        )


def test_infer_backend_gguf_defaults_llama_server(make_model, tmp_path):  # §SPEC_SPECIFICATION_BACKEND
    m = make_model("g")
    _run([m], avail={"llama_bin": "/opt/llama-server"})
    assert m.backend == "llama-server"
    assert m.frontmatter["backend"] == "llama-server"


def test_infer_backend_safetensors_prefers_podman(make_model, tmp_path):  # §SPEC_SPECIFICATION_BACKEND
    # Transport preference host > podman > docker: with only an image
    # configured, podman wins (no runtime probed in this unit avail).
    m = make_model("s", hf_repo="org/model")
    m.gguf_path = m.gguf_path.with_suffix(".safetensors")
    _run([m], avail={"vllm_image": "img:1"})
    assert m.backend == "vllm-podman"


def test_infer_backend_safetensors_falls_back_to_host(make_model, tmp_path):  # §SPEC_SPECIFICATION_BACKEND
    m = make_model("s", hf_repo="org/model")
    m.gguf_path = m.gguf_path.with_suffix(".safetensors")
    _run([m], avail={"vllm_bin": "vllm"})
    assert m.backend == "vllm"


def test_infer_backend_no_available_backend_skips(make_model, tmp_path, caplog):  # §SPEC_SPECIFICATION_BACKEND
    import logging
    m = make_model("s", hf_repo="org/model")
    m.gguf_path = m.gguf_path.with_suffix(".onnx")
    with caplog.at_level(logging.INFO):
        _run([m])
    assert getattr(m, "_override_error", None) is not None
    # Expected as info when engine unconfigured: ordinary fleets without a
    # backend should not warn/error. Wording: “No backend supports … in …”
    assert any("No backend supports" in r.message for r in caplog.records)
    assert not any(r.levelno >= logging.WARNING
                   and "No backend supports" in r.message
                   for r in caplog.records)


def test_declared_backend_beats_inference(make_model, tmp_path):  # §SPEC_SPECIFICATION_BACKEND
    profiles = {"overrides": [{"when": True, "backend": "vllm",
                               "hf_repo": "org/m"}]}
    m = make_model("g")  # local gguf would infer llama-server
    _run([m], profiles)
    assert m.backend == "vllm"


def test_resolve_setting_paths_missing_file(make_model, tmp_path):  # §SPEC_SPECIFICATION_RULES
    m = make_model("q", chat_template="does-not-exist.jinja")
    errors = resolve_setting_paths(m)
    assert any("chat_template" in e for e in errors)
    assert getattr(m, "_resolved_chat_template", None) is None


def test_resolve_setting_paths_finds_files(make_model, tmp_path):  # §SPEC_SPECIFICATION_RULES
    tpl = tmp_path / "qwen.jinja"
    tpl.write_text("x")
    lora = tmp_path / "lora.gguf"
    lora.write_bytes(b"x")
    m = make_model("q", chat_template="qwen.jinja", loras=["lora.gguf"])
    errors = resolve_setting_paths(m)
    assert errors == []
    assert m._resolved_chat_template == tpl.resolve()
    assert m._resolved_loras == [lora.resolve()]


def test_invalid_reasoning_format_ignored(make_model, caplog):  # §SPEC_SPECIFICATION_REASONING
    import logging
    from llama_packer.writer import _filter_supported
    m = make_model("q", backend="llama-server", capabilities=["reasoning"],
                   **{"reasoning-format": "bogus"})
    with caplog.at_level(logging.ERROR):
        out = _filter_supported([m])
    assert m.stem in [x.stem for x in out]          # model survives
    assert "reasoning-format" not in m.frontmatter  # option dropped
    assert any("unknown reasoning-format" in r.message for r in caplog.records)


def test_reasoning_flags_ignored_on_non_reasoning_model(make_model, caplog):  # §SPEC_SPECIFICATION_REASONING
    import logging
    from llama_packer.writer import _filter_supported
    # embeddings role is never reasoning-capable
    m = make_model("e", backend="llama-server", role="embeddings",
                   **{"reasoning-format": "deepseek"})
    with caplog.at_level(logging.ERROR):
        _filter_supported([m])
    assert "reasoning-format" not in m.frontmatter
    assert any("non-reasoning" in r.message for r in caplog.records)


def test_reasoning_flags_ignored_on_chat_without_capability(make_model, caplog):  # §SPEC_SPECIFICATION_REASONING
    import logging
    from llama_packer.writer import _filter_supported
    # a chat model that does not advertise reasoning support
    m = make_model("c", backend="llama-server", capabilities=["tools"],
                   **{"reasoning-format": "deepseek", "reasoning-preserve": True})
    with caplog.at_level(logging.ERROR):
        _filter_supported([m])
    assert "reasoning-format" not in m.frontmatter
    assert "reasoning-preserve" not in m.frontmatter


def test_reasoning_flags_kept_on_reasoning_model(make_model):  # §SPEC_SPECIFICATION_REASONING
    from llama_packer.writer import _filter_supported
    m = make_model("q", backend="llama-server", capabilities=["tools", "reasoning"],
                   **{"reasoning-format": "deepseek", "reasoning-preserve": True})
    out = _filter_supported([m])
    assert m.stem in [x.stem for x in out]
    assert m.frontmatter["reasoning-format"] == "deepseek"
    assert m.frontmatter["reasoning-preserve"] is True


def test_unknown_cache_type_skips_model(make_model, caplog):  # §SPEC_SPECIFICATION_CACHETYPE
    import logging
    from llama_packer.writer import _filter_supported
    m = make_model("q", backend="llama-server", cache_type="q9_0")
    with caplog.at_level(logging.ERROR):
        out = _filter_supported([m])
    assert out == []
    assert any("unknown cache_type" in r.message for r in caplog.records)


def test_known_cache_type_kept(make_model):  # §SPEC_SPECIFICATION_CACHETYPE
    from llama_packer.writer import _filter_supported
    m = make_model("q", backend="llama-server", cache_type="f16")
    assert [x.stem for x in _filter_supported([m])] == ["q"]


def test_infer_backend_respects_allowed_list(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    m = make_model("g")
    # gguf + only llama-server enabled -> served
    assert infer_backend(m, {"llama_bin": "/opt/ls"}, allowed=["llama-server"]) == "llama-server"
    # llama-server disabled -> nothing can serve a gguf
    assert infer_backend(m, {"llama_bin": "/opt/ls"}, allowed=["vllm"]) is None


def test_vllm_recipe_keys_settable_by_override_rule(make_model):  # §SPEC_SPECIFICATION_RULES
    # The vLLM recipe keys are *serving choices*: they must be settable by an
    # override rule (not just a sidecar), and must not be rejected as unknown
    # keys by compile_rule_list.
    from llama_packer.backends.base import SETTING_KEYS
    recipe_keys = {"vllm_quantization", "moe_backend", "mamba",
                   "tool_call_parser", "reasoning_parser"}
    assert recipe_keys <= SETTING_KEYS

    profiles = {"overrides": [
        {"when": {"base_model": "nemotron"},
         "backend": "vllm-docker",
         "vllm_quantization": "modelopt_mixed",
         "moe_backend": "marlin",
         "tool_call_parser": "qwen3_coder",
         "reasoning_parser": "nemotron_v3",
         "mamba": {"backend": "flashinfer", "stochastic_rounding": True}},
    ]}
    m = make_model("nemotron-3.5", base_model="nemotron")
    _run([m], profiles)
    assert m.backend == "vllm-docker"
    assert m.vllm_quantization == "modelopt_mixed"
    assert m.moe_backend == "marlin"
    assert m.tool_call_parser == "qwen3_coder"
    assert m.reasoning_parser == "nemotron_v3"
    assert m.mamba == {"backend": "flashinfer", "stochastic_rounding": True}
