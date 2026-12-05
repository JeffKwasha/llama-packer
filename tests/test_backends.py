"""Backend support matrix and command composition."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_packer.backends import (
    FRAMEWORK_CONSUMED,
    METADATA_ONLY,
    SETTING_KEYS,
    VLLM_BACKENDS,
    BaseBackend,
    get_backend,
)
from llama_packer import endpoints
from llama_packer.backends.llama_server import LlamaServerBackend


def _tvars():
    return {
        "llama_bin": "/opt/llama-server",
        "vllm_bin": "vllm",
        "vllm_image": "vllm/vllm-openai:latest",
        "gpu_mem_util": "0.9",
        "container_port": 8000,
        "docker_args": "--runtime=nvidia --gpus all --shm-size=16g",
        "models_dir": "/models",
        "hf_cache": "",
    }


def test_registry_names():  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    for name in ("llama-server", "vllm", "vllm-docker"):
        assert get_backend(name).name == name


def test_registry_unknown_raises():  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    import pytest
    with pytest.raises(KeyError):
        get_backend("nope")


def test_llama_server_roles_and_formats():  # §LLAMA_SERVER_BACKEND
    b = LlamaServerBackend()
    assert b.formats == {".gguf"}
    assert b.endpoints == {endpoints.CHAT, endpoints.EMBEDDINGS,
                           endpoints.RERANK}


def test_llama_server_serves_its_endpoints(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    b = LlamaServerBackend()
    assert b.unsupported_reason(make_model("m")) is None
    assert b.unsupported_reason(make_model("e", role="embeddings")) is None
    assert b.unsupported_reason(make_model("r", role="rerank")) is None


def test_llama_server_rejects_safetensors(make_model):  # §LLAMA_SERVER_BACKEND
    b = LlamaServerBackend()
    # A model with no local .gguf and no hf_repo cannot be served by llama-server.
    m = make_model("x", hf_repo="org/some-safetensors-model")
    # simulate safetensors: gguf_path is a .safetensors file
    m.gguf_path = Path("/models/x.safetensors")
    assert "safetensors" in b.unsupported_reason(m)


def test_vllm_requires_safetensors_or_hf_repo(make_model):  # §VLLM_BACKEND
    b = get_backend("vllm")
    # local .gguf only -> unsupported by vllm
    assert b.unsupported_reason(make_model("m")) is not None
    # hf_repo -> supported
    assert b.unsupported_reason(make_model("v", hf_repo="org/model")) is None


def test_vllm_rejects_embeddings_role(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    b = get_backend("vllm")
    assert b.unsupported_reason(make_model("e", role="embeddings")) is not None


def test_llama_server_mtp_args(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("m", mtp=True, mtp_draft_n_max=4)
    b = LlamaServerBackend()
    args, meta = b._mtp_args(m)
    assert "--spec-type" in args and "--spec-draft-n-max" in args
    assert "--draft-p-min" in args
    assert meta == {"mtp_enabled": True, "mtp_draft_max": 4,
                    "mtp_draft_p_min": 0.75}


def test_llama_server_single_slot_draft_engine_survives_multi_slot(make_model):  # §SPEC_SPECIFICATION_DECODING_ENGINES
    # guard is gone after concurrent-request tests on build 12600.
    b = LlamaServerBackend()
    m = make_model("m", mtp=True, mtp_spec_type="draft-dspark")
    for parallel in (1, 4, 6):
        cmd, meta = b.build_cmd(m, 32768, parallel, "q8_0", _tvars())
        assert "--spec-type draft-dspark" in cmd
        assert meta["mtp_enabled"] is True


def test_llama_server_multi_slot_keeps_batchable_draft_engine(make_model):  # §SPEC_SPECIFICATION_DECODING_ENGINES
    m = make_model("m", mtp=True)
    cmd, meta = LlamaServerBackend().build_cmd(m, 32768, 4, "q8_0", _tvars())
    assert "--spec-type draft-mtp" in cmd
    assert meta["mtp_enabled"] is True


def test_llama_server_mtp_draft_p_min_override(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("m", mtp=True, mtp_draft_p_min=0.9)
    args, meta = LlamaServerBackend()._mtp_args(m)
    assert "--draft-p-min" in args
    assert args[args.index("--draft-p-min") + 1] == "0.9"
    assert meta["mtp_draft_p_min"] == 0.9


def test_llama_server_mtp_draft_p_min_invalid_falls_back(make_model, caplog):  # §SPEC_SPECIFICATION_DECODING_MTP
    import logging
    m = make_model("m", mtp=True, mtp_draft_p_min=1.5)
    with caplog.at_level(logging.WARNING):
        args, meta = LlamaServerBackend()._mtp_args(m)
    assert args[args.index("--draft-p-min") + 1] == "0.75"
    assert meta["mtp_draft_p_min"] == 0.75
    assert any("mtp_draft_p_min" in r.message for r in caplog.records)


def test_llama_server_cmd_has_mmap_layers_and_cache(make_model):  # §LLAMA_SERVER_BACKEND_SHAPE
    m = make_model("m")
    b = LlamaServerBackend()
    cmd, meta = b.build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert cmd.startswith("/opt/llama-server --port ${PORT} -m ")
    # GPU-served models rely on llama-server's "auto" default.
    assert "--n-gpu-layers" not in cmd
    assert "--cache-type-k q8_0 --cache-type-v q8_0" in cmd
    assert meta == {"mtp_enabled": False}


def test_vllm_host_cmd(make_model):  # §VLLM_BACKEND_SHAPE
    m = make_model("v", hf_repo="org/model")
    cmd, meta = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert cmd.startswith("vllm serve")
    assert "--model org/model" in cmd
    assert "--max-model-len 65536" in cmd
    assert meta == {"mtp_enabled": False}


def test_vllm_baked_in_mtp_emits_speculative_config(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("v", hf_repo="org/model", mtp=True)
    cmd, meta = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert '--speculative-config {"method":"mtp","num_speculative_tokens":2}' in cmd
    # Same default depth as the llama-server path — one config, one meaning.
    assert meta == {"mtp_enabled": True, "mtp_draft_max": 2}


def test_vllm_mtp_depth_override(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("v", hf_repo="org/model", mtp=True, **{"mtp_draft_n_max": 3})
    cmd, meta = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert '"num_speculative_tokens":3' in cmd
    assert meta["mtp_draft_max"] == 3


def test_vllm_explicit_speculative_config_wins(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    cfg = {"method": "eagle3", "model": "org/eagle-head",
           "num_speculative_tokens": 4}
    m = make_model("v", hf_repo="org/model", mtp=True,
                   **{"speculative_config": cfg})
    cmd, meta = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--speculative-config" in cmd
    # JSON emitted verbatim (key order preserved), not the derived mtp config
    assert '"method":"eagle3"' in cmd and '"num_speculative_tokens":4' in cmd
    assert "mtp" not in cmd.split("--speculative-config")[1].split()
    assert meta == {"mtp_enabled": True, "mtp_draft_max": 4}


def test_vllm_gguf_speculative_companion_warned_and_skipped(make_model, caplog):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("v", hf_repo="org/model", speculative="v.mtp.gguf",
                   backend="vllm")
    with caplog.at_level(logging.WARNING):
        cmd, meta = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--speculative-config" not in cmd
    assert meta == {"mtp_enabled": False}
    assert any("cannot be loaded by vLLM" in r.message for r in caplog.records)


def test_vllm_docker_mtp_flag(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    m = make_model("v", hf_repo="org/model", mtp=True)
    cmd, meta = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--speculative-config" in cmd
    assert meta["mtp_enabled"] is True


def test_vllm_cache_type_maps_to_kv_cache_dtype(make_model):  # §SPEC_SPECIFICATION_CACHETYPE
    # q8_* -> fp8 (single configuration: same precision decision both backends)
    m = make_model("v", hf_repo="org/model")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--kv-cache-dtype fp8" in cmd
    # f16/bf16/f32 -> vLLM auto; no flag
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "f16", _tvars())
    assert "--kv-cache-dtype" not in cmd


def test_vllm_sub_byte_cache_type_warned_and_skipped(make_model, caplog):  # §SPEC_SPECIFICATION_CACHETYPE
    m = make_model("v", hf_repo="org/model")
    with caplog.at_level(logging.WARNING):
        cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q4_0", _tvars())
    assert "--kv-cache-dtype" not in cmd
    assert any("no --kv-cache-dtype equivalent" in r.message
               for r in caplog.records)


def test_vllm_nvfp4_flag_emitted_and_sized(make_model):  # §SPEC_SPECIFICATION_CACHETYPE
    # nvfp4 is a valid --kv-cache-dtype value; whether the serving build
    # supports it (experimental, hardware-gated) is the operator's call —
    # we translate and size, we don't police.

    from llama_packer.consts import _KV_CACHE_BYTES
    assert _KV_CACHE_BYTES["nvfp4"] == pytest.approx(0.5625)
    m = make_model("v", hf_repo="org/model")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "nvfp4", _tvars())
    assert "--kv-cache-dtype nvfp4" in cmd


def test_vllm_parallel_maps_to_max_num_seqs(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    m = make_model("v", hf_repo="org/model")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 4, "q8_0", _tvars())
    assert "--max-num-seqs 4" in cmd
    docker_cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 4, "q8_0", _tvars())
    assert "--max-num-seqs 4" in docker_cmd


def test_vllm_uncapped_omits_max_num_seqs(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    # parallel 0 = uncapped: vLLM owns admission (elastic queueing), so the
    # cap flag is omitted entirely.
    m = make_model("v", hf_repo="org/model", parallel=0)
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 0, "q8_0", _tvars())
    assert "--max-num-seqs" not in cmd
    assert "--max-model-len 65536" in cmd


def test_vllm_batch_flag_and_llama_only_strip(make_model):  # §VLLM_BACKEND_SHAPE
    # --max-num-batched-tokens renders from the batch key; llama.cpp-only
    # flags leaking via sidecar cli_args are stripped with their values.
    m = make_model("v", hf_repo="org/model",
                   cli_args="--flash-attn on -b 2048 -ub 512 "
                            "--reasoning-format deepseek")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 4, "q8_0", _tvars(),
                                         batch=2048)
    assert "--max-num-batched-tokens 2048" in cmd
    assert "--max-num-seqs 4" in cmd
    toks = cmd.split()
    for gone in ("--flash-attn", "-b", "-ub", "--reasoning-format"):
        assert gone not in toks
    assert "deepseek" not in cmd
    assert " 512" not in cmd


def test_vllm_docker_cmd_and_mounts(make_model, tmp_path):  # §VLLM_BACKEND_DOCKER_PODMAN
    tpl = tmp_path / "qwen.jinja"
    tpl.write_text("x")
    m = make_model("v", hf_repo="org/model")
    m._resolved_chat_template = tpl.resolve()
    cmd, meta = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert cmd.startswith("docker run")
    assert "--chat-template" in cmd
    assert "/models" in cmd  # models_dir bind mount


def test_warn_unhandled(caplog):  # §ARCHITECTURE_ARCHITECTURE_OWNERSHIP
    import logging
    b = get_backend("vllm")
    with caplog.at_level(logging.WARNING):
        b.warn_unhandled({"loras", "cli_args", "chat_template"})
    # vllm handles cli_args/chat_template/hf_repo, not loras -> warning
    assert any("loras" in r.message for r in caplog.records)


def test_warn_unhandled_names_the_sidecar(caplog):  # §DEVELOPMENT_CODEBASE_CLAIMS
    import logging
    b = get_backend("vllm")
    with caplog.at_level(logging.WARNING):
        b.warn_unhandled({"loras"}, stem="s1")
    warned = [r.message for r in caplog.records if "loras" in r.message]
    assert warned, "expected the unhandled loras setting to warn"
    assert all(m.startswith("s1:") for m in warned), warned


def test_setting_keys_partition():  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS_ARE
    # framework-consumed and metadata-only keys are disjoint from each other
    # and from what a backend would render.
    assert FRAMEWORK_CONSUMED == {"backend", "hf_repo"}
    assert METADATA_ONLY == {"chat_template_kwargs"}
    assert VLLM_BACKENDS == {"vllm", "vllm-podman", "vllm-docker"}
    assert "backend" in SETTING_KEYS and "chat_template" in SETTING_KEYS
    assert "audio_cpp" in SETTING_KEYS


def test_audio_cpp_handles_its_block(caplog):  # §AUDIO_CPP_BACKEND
    import logging
    with caplog.at_level(logging.WARNING):
        get_backend("audio-cpp").warn_unhandled({"audio_cpp"})
    assert not [r for r in caplog.records if "audio_cpp" in r.message]
    # ... but a backend that ignores it warns (misrouted sidecar signal)
    with caplog.at_level(logging.WARNING):
        get_backend("llama-server").warn_unhandled({"audio_cpp"})
    assert any("audio_cpp" in r.message for r in caplog.records)


def test_basebackend_is_abstract():  # §ARCHITECTURE_ARCHITECTURE_OWNERSHIP
    import pytest
    with pytest.raises(TypeError):
        BaseBackend()  # type: ignore[abstract]


def test_filter_supported_skips_bad_format(make_model):  # §ARCHITECTURE_ARCHITECTURE_OWNERSHIP
    from llama_packer.writer import _filter_supported

    # a local .gguf under vLLM is unsupported -> skipped
    vllm_gguf = make_model("v", backend="vllm")
    llama = make_model("l")
    out = _filter_supported([vllm_gguf, llama])
    assert [m.stem for m in out] == ["l"]


def test_filter_supported_skips_flagged_override(make_model):  # §ARCHITECTURE_ARCHITECTURE_OWNERSHIP
    from llama_packer.writer import _filter_supported

    m = make_model("q", backend="vllm", hf_repo="org/model")
    m._override_error = "unknown backend"  # simulate finalize() flag
    assert _filter_supported([m]) == []


def test_filter_supported_warn_unhandled(make_model, caplog):  # §ARCHITECTURE_ARCHITECTURE_OWNERSHIP
    import logging
    from llama_packer.writer import _filter_supported

    m = make_model("v", backend="vllm", hf_repo="org/model", loras=["x.gguf"])
    with caplog.at_level(logging.WARNING):
        _filter_supported([m])
    assert any("loras" in r.message for r in caplog.records)




def test_infer_backend_gguf_prefers_llama_server(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    assert infer_backend(make_model("g"), {"llama_bin": "/opt/llama-server"}) == "llama-server"


def test_infer_backend_gguf_image_goes_to_sd_server(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    from llama_packer.backends import infer_backend
    m = make_model("img", role="image")
    assert infer_backend(m, {"llama_bin": "/opt/llama-server",
                             "sd_bin": "/opt/sd-server"}) == "sd-server"


def test_infer_backend_safetensors_prefers_host_then_container(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    m = make_model("s", hf_repo="org/model")
    m.gguf_path = Path("/models/s.safetensors")
    # Transport preference is host > podman > docker: the host binary wins
    # when present, then the containers in that order.
    assert infer_backend(m, {"vllm_image": "img", "vllm_bin": "vllm"}) == "vllm"
    assert infer_backend(m, {"vllm_image": "img"}) == "vllm-podman"
    # A probed-absent runtime is skipped (podman: False -> docker next).
    assert infer_backend(m, {"vllm_image": "img", "podman": False}) == "vllm-docker"
    # neither configured -> no backend
    assert infer_backend(m, {}) is None


def test_infer_backend_hf_repo_only(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    m = make_model("h", hf_repo="org/model")
    m.gguf_path = None  # no local file
    assert infer_backend(m, {"vllm_image": "img"}) == "vllm-podman"


def test_docker_cmd_uses_per_model_image(make_model):  # §VLLM_BACKEND_DOCKER_PODMAN
    m = make_model("d", hf_repo="org/model", vllm_image="custom/img:v2")
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 8192, 1, "q8_0", _tvars())
    assert "custom/img:v2" in cmd
    assert "vllm/vllm-openai:latest" not in cmd


def test_docker_cmd_in_tree_template_maps_under_models(make_model, tmp_path):  # §DOCKER_TRANSPORT
    tpl = tmp_path / "qwen.jinja"
    tpl.write_text("x")
    tvars = {**_tvars(), "models_dir": str(tmp_path)}
    m = make_model("d", hf_repo="org/model")
    m._resolved_chat_template = tpl.resolve()
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 8192, 1, "q8_0", tvars)
    assert "--chat-template /models/qwen.jinja" in cmd



def test_vllm_podman_pair_cmd(make_model):  # §PODMAN_TRANSPORT
    b = get_backend("vllm-podman")
    assert b.endpoints == {endpoints.CHAT, endpoints.EMBEDDINGS,
                           endpoints.RERANK}
    assert b.stop_cmd == "podman stop ${MODEL_ID}"
    assert b.unload_timeout == 30
    m = make_model("p", hf_repo="org/model")
    tv = {**_tvars(), "container_vendor": "nvidia"}
    cmd, _ = b.build_cmd(m, 65536, 1, "q8_0", tv)
    assert cmd.startswith("podman run --init --rm")
    assert "--device nvidia.com/gpu=all" in cmd
    assert "-p ${PORT}:8000" in cmd
    assert "vllm serve" in cmd and "--port 8000" in cmd
    # No --served-model-name duplication: the engine command rides after the
    # container image, exactly once.
    assert cmd.count("vllm serve") == 1


def test_vllm_container_runtime_gating(make_model):  # §VLLM_BACKEND_DOCKER_PODMAN
    b = get_backend("vllm-podman")
    assert b.is_available({"vllm_image": "img"})          # not probed -> ok
    assert b.is_available({"vllm_image": "img", "podman": True})
    assert not b.is_available({"vllm_image": "img", "podman": False})
    assert not b.is_available({"podman": True})            # no image




def test_llama_server_reasoning_format(make_model):  # §SPEC_SPECIFICATION_REASONING
    m = make_model("m", **{"reasoning-format": "deepseek"})
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert "--reasoning-format deepseek" in cmd


def test_llama_server_reasoning_preserve(make_model):  # §SPEC_SPECIFICATION_REASONING
    m = make_model("m", **{"reasoning-preserve": True})
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert "--reasoning-preserve" in cmd


def test_llama_server_reasoning_flags_chat_only(make_model):  # §SPEC_SPECIFICATION_REASONING
    # embeddings/rerank never get reasoning flags (gated to the chat role).
    m = make_model("e", role="embeddings", **{"reasoning-format": "deepseek"})
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert "--reasoning-format" not in cmd


def test_cli_args_duplicate_flag_collapses(make_model):  # §LLAMA_SERVER_BACKEND_SHAPE
    # A flag set both structurally and in cli_args is emitted exactly once
    # (the flag dict refuses duplicate keys); cli_args wins on value.
    m = make_model("m", cli_args="--reasoning-format none",
                   **{"reasoning-format": "deepseek"})
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert cmd.count("--reasoning-format") == 1
    assert "--reasoning-format none" in cmd
    assert "deepseek" not in cmd



def test_llama_server_global_args_chat(make_model):  # §LLAMA_SERVER_BACKEND
    # Chat models get the fleet-wide performance flags as-is.
    tv = {**_tvars(), "llama_args": "--flash-attn on -b 512 -ub 512"}
    cmd, _ = LlamaServerBackend().build_cmd(make_model("m"), 32768, 1, "q8_0", tv)
    assert "--flash-attn on -b 512 -ub 512" in cmd


def test_llama_server_global_args_role_flags_win(make_model):  # §LLAMA_SERVER_BACKEND_PROFILES_YAML
    # Global args render BEFORE the per-role slot, and the resolved batch
    # keys ride in that slot: named -b/-ub win over conflicting fleet args;
    # non-conflicting flags still apply.
    tv = {**_tvars(), "llama_args": "--flash-attn on -b 512 -ub 512"}
    cmd, _ = LlamaServerBackend().build_cmd(
        make_model("e", role="embeddings"), 32768, 1, "q8_0", tv,
        batch=4096, ubatch=512)
    assert cmd.count("-b ") == 1 and cmd.count("-ub ") == 1
    assert "-b 4096 -ub 512" in cmd
    assert "-b 512" not in cmd
    assert "--flash-attn on" in cmd


def test_llama_server_batch_ubatch_render_and_defaults(make_model, caplog):  # §LLAMA_SERVER_BACKEND
    # The resolved batch keys render explicitly in the per-role slot: they
    # win over conflicting fleet args, lose to cli_args.
    be = LlamaServerBackend()
    tv = {**_tvars(), "llama_args": "--flash-attn on -b 512 -ub 512"}
    cmd, _ = be.build_cmd(make_model("c"), 32768, 1, "q8_0", tv,
                          batch=2048, ubatch=512)
    assert "-b 2048 -ub 512" in cmd
    assert "-b 512" not in cmd and "-ub 512" in cmd
    assert "--flash-attn on" in cmd
    # cli_args -b is harmless to the estimate, so it stays quiet.
    with caplog.at_level(logging.WARNING,
                         logger="llama_packer.backends.llama_server"):
        cmd2, _ = be.build_cmd(make_model("w", cli_args="-b 4096"), 32768, 1,
                               "q8_0", tv, batch=2048, ubatch=512)
    assert "-b 4096 -ub 512" in cmd2  # named flags win per-flag
    assert not [r for r in caplog.records if "cli_args" in r.message]


def test_llama_server_cli_args_ub_warning_names_the_fix(make_model, caplog):  # §DEVELOPMENT_CODEBASE_CLAIMS
    # warned about because the VRAM estimate never sees it; -b is not.
    be = LlamaServerBackend()
    with caplog.at_level(logging.WARNING,
                         logger="llama_packer.backends.llama_server"):
        be.build_cmd(make_model("w", cli_args="-ub 999"), 32768, 1, "q8_0",
                     _tvars(), batch=2048, ubatch=512)
    msgs = [r.message for r in caplog.records
            if "cli_args contains -ub" in r.message]
    assert len(msgs) == 1
    assert msgs[0] == (
        "w: cli_args contains -ub, but the VRAM probe uses the sidecar "
        "'ubatch:' key; move -ub to 'ubatch: N' in the sidecar "
        "frontmatter (and -b to 'batch: N' if present)")


def test_llama_server_cli_args_b_warns_only_for_pooling(make_model, caplog):  # §LLAMA_SERVER_BACKEND
    be = LlamaServerBackend()
    with caplog.at_level(logging.WARNING,
                         logger="llama_packer.backends.llama_server"):
        be.build_cmd(make_model("pool-b", role="embeddings", cli_args="-b 512"),
                     32768, 1, "q8_0", _tvars())
        be.build_cmd(make_model("chat-b", role="chat", cli_args="-b 512"),
                     32768, 1, "q8_0", _tvars())
    msgs = [r.message for r in caplog.records
            if "cli_args contains -b" in r.message]
    assert len(msgs) == 1
    assert "pool-b" in msgs[0]


def test_llama_server_unset_batch_ubatch_renders_no_flag(make_model):  # §LLAMA_SERVER_BACKEND
    # The whole point of the None tier: with nothing configured the command
    # carries no -b/-ub at all, so llama.cpp's own defaults (-b 2048,
    # -ub 512) stand and a future upstream default change is picked up free.
    be = LlamaServerBackend()
    cmd, _ = be.build_cmd(make_model("c"), 32768, 1, "q8_0", _tvars())
    assert " -b " not in cmd and "-ub " not in cmd
    # Either half may be set independently.
    cmd, _ = be.build_cmd(make_model("c"), 32768, 1, "q8_0", _tvars(),
                          batch=None, ubatch=256)
    assert "-ub 256" in cmd and "-b " not in cmd
    cmd, _ = be.build_cmd(make_model("c"), 32768, 1, "q8_0", _tvars(),
                          batch=4096, ubatch=None)
    assert "-b 4096" in cmd and "-ub " not in cmd


def test_llama_server_batch_ubatch_resolution_cascade(make_model):  # §LLAMA_SERVER_BACKEND
    from llama_packer.profiles import Profiles
    from llama_packer.writer import measurement_args, resolve_batch_ubatch
    profiles = Profiles({"defaults": {"cache_type": "q8_0"},
                         "llama_server": {"args": "--flash-attn on",
                                          "batch": 2048, "ubatch": 1024}})
    m = make_model("c", role="chat")
    # fleet tier wins over the role default
    assert resolve_batch_ubatch(profiles, m) == (2048, 1024)
    # sidecar tier wins over the fleet tier
    m2 = make_model("c2", role="chat", batch=4096, ubatch=2048)
    assert resolve_batch_ubatch(profiles, m2) == (4096, 2048)
    # profile tier sits between sidecar and fleet
    m3 = make_model("c3", role="chat")
    assert resolve_batch_ubatch(profiles, m3, profile={"batch": 8192}) \
        == (8192, 1024)
    # measurement shape: global args + -ub only (batch has no VRAM effect)
    assert measurement_args(profiles, m, "--flash-attn on") == \
        "--flash-attn on -ub 1024"
    assert measurement_args(profiles, m2, "--flash-attn on") == \
        "--flash-attn on -ub 2048"


def test_measurement_shape_stamps_builtin_ubatch(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    # Nothing configured anywhere: the serve command renders no -ub, but the
    # *effective* ubatch is still llama.cpp's 512, so the shape must stamp it.
    # Dropping it would change every derived: shape key and force a
    # fleet-wide re-measurement for a flag that never moved.
    from llama_packer.profiles import Profiles
    from llama_packer.writer import measurement_args
    profiles = Profiles({"defaults": {"cache_type": "q8_0"},
                         "llama_server": {"args": "--flash-attn on"}})
    m = make_model("c", role="chat")
    assert measurement_args(profiles, m, "--flash-attn on") == \
        "--flash-attn on -ub 512"


def test_measurement_shape_stamps_cpu_device(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """A CPU-served model's measurement shape carries the device pin:
    fit-params reports host buffers under it, and a later device flip
    (sidecar edit) invalidates the persisted block by shape."""
    from llama_packer.profiles import Profiles
    from llama_packer.writer import measurement_args
    profiles = Profiles({"defaults": {"cache_type": "q8_0"}})
    m = make_model("e", role="rerank", device="cpu")
    assert measurement_args(profiles, m, "--flash-attn on") == \
        "--flash-attn on --n-gpu-layers 0 -ub 512"
    # GPU shapes are untouched — no fleet-wide re-measure
    m2 = make_model("e2", role="rerank")
    assert measurement_args(profiles, m2, "--flash-attn on") == \
        "--flash-attn on -ub 512"


def test_pooling_serve_defaults_batch_ubatch_to_ctx(make_model):  # §LLAMA_SERVER_BACKEND_SHAPE
    from llama_packer.writer import pooling_batch_ubatch
    assert pooling_batch_ubatch(
        make_model("e", role="embeddings"), 4096, None, None) == (4096, 4096)
    assert pooling_batch_ubatch(
        make_model("r", role="rerank"), 4096, None, None) == (4096, 4096)
    assert pooling_batch_ubatch(
        make_model("c", role="chat"), 4096, None, None) == (None, None)
    assert pooling_batch_ubatch(
        make_model("v", role="embeddings", backend="vllm"),
        4096, None, None) == (None, None)


def test_pooling_serve_explicit_values_kept_and_warned(make_model, caplog):  # §LLAMA_SERVER_BACKEND_SHAPE
    from llama_packer.writer import pooling_batch_ubatch
    m = make_model("pool-warn", role="embeddings")
    with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
        assert pooling_batch_ubatch(m, 4096, 8192, 512) == (8192, 512)
        assert pooling_batch_ubatch(m, 4096, None, 512) == (4096, 512)
    text = " ".join(r.message for r in caplog.records)
    assert "-b 8192 != -ub 512" in text
    assert "below the served context 4096" in text
    assert "exceeds the served context 4096" in text


def test_pooling_estimation_uses_widest_shape(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    from llama_packer.profiles import Profiles
    from llama_packer.writer import measurement_args
    profiles = Profiles({"defaults": {"cache_type": "q8_0"}})
    m = make_model("pool-est", role="embeddings", device="cpu")
    assert measurement_args(profiles, m, "--flash-attn on",
                            ctx_size=4096) == \
        "--flash-attn on --n-gpu-layers 0 -ub 4096"
    wide = make_model("pool-est-wide", role="embeddings",
                      batch=8192, ubatch=512)
    assert measurement_args(profiles, wide, "--flash-attn on",
                            ctx_size=4096) == "--flash-attn on -ub 8192"
    chat = make_model("chat-ctx", role="chat")
    assert measurement_args(profiles, chat, "--flash-attn on",
                            ctx_size=4096) == "--flash-attn on -ub 512"


def test_batch_ubatch_malformed_falls_through_to_builtin(make_model, caplog):  # §LLAMA_SERVER_BACKEND
    # A garbage value is warned about and falls through to the next tier —
    # which for an unset fleet is None (emit nothing), not a magic number.
    from llama_packer.profiles import Profiles
    from llama_packer.writer import resolve_batch_ubatch
    profiles = Profiles({"defaults": {"cache_type": "q8_0"},
                         "llama_server": {"batch": 2048}})
    m = make_model("c", role="chat", ubatch="wide")
    assert resolve_batch_ubatch(profiles, m) == (2048, None)
    assert any("ubatch" in r.message for r in caplog.records)


def test_llama_server_global_args_per_model_cli_args_win(make_model):  # §LLAMA_SERVER_BACKEND
    # Per-model cli_args beat the global args per flag, emitted once.
    tv = {**_tvars(), "llama_args": "--flash-attn on -b 512"}
    m = make_model("m", cli_args="-b 2048")
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", tv)
    assert cmd.count("-b ") == 1
    assert "-b 2048" in cmd
    assert "--flash-attn on" in cmd


def test_llama_server_global_args_absent_no_leak(make_model):  # §LLAMA_SERVER_BACKEND
    # No llama_args configured -> nothing changes.
    cmd, _ = LlamaServerBackend().build_cmd(make_model("m"), 32768, 1, "q8_0", _tvars())
    assert "--flash-attn" not in cmd


def test_vllm_global_args_host_and_docker(make_model):  # §VLLM_BACKEND_SHAPE
    tv = {**_tvars(), "vllm_args": "--max-num-batched-tokens 512"}
    m = make_model("v", hf_repo="org/model")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", tv)
    assert "--max-num-batched-tokens 512" in cmd
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    assert "--max-num-batched-tokens 512" in cmd


def test_vllm_global_args_per_model_cli_args_win(make_model):  # §VLLM_BACKEND_SHAPE
    tv = {**_tvars(), "vllm_args": "--max-num-batched-tokens 512"}
    m = make_model("v", hf_repo="org/model", cli_args="--max-num-batched-tokens 1024")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", tv)
    assert cmd.count("--max-num-batched-tokens") == 1
    assert "--max-num-batched-tokens 1024" in cmd


def test_whisper_server_global_args(make_model):  # §WHISPER_SERVER_BACKEND_SHAPE
    tv = {"whisper_bin": "/opt/whisper-server", "whisper_args": "--flash-attn on"}
    m = make_model("w", role="s2t")
    m.gguf_path = Path("/models/s2t/ggml-large-v3.bin")
    cmd, _ = get_backend("whisper-server").build_cmd(m, 32768, 1, "q8_0", tv)
    assert "--flash-attn on" in cmd


def test_sd_server_global_args(make_model):  # §SD_SERVER_BACKEND_SHAPE
    tv = {"sd_bin": "/opt/sd-server", "sd_args": "--diffusion-fa"}
    m = make_model("i", role="image")
    m.gguf_path = Path("/models/img/flux-4b.gguf")
    cmd, _ = get_backend("sd-server").build_cmd(m, 4096, 1, "q8_0", tv)
    assert "--diffusion-fa" in cmd


def test_whisper_global_args_per_model_cli_args_win(make_model):  # §WHISPER_SERVER_BACKEND_PROFILES_YAML
    # Parity with llama/vllm: per-model cli_args beat the global args per flag.
    tv = {"whisper_bin": "/opt/whisper-server", "whisper_args": "--flash-attn on"}
    m = make_model("w", role="s2t", cli_args="--flash-attn off")
    m.gguf_path = Path("/models/s2t/ggml-large-v3.bin")
    cmd, _ = get_backend("whisper-server").build_cmd(m, 32768, 1, "q8_0", tv)
    assert cmd.count("--flash-attn") == 1
    assert "--flash-attn off" in cmd


def test_sd_global_args_per_model_cli_args_win(make_model):  # §SD_SERVER_BACKEND_PROFILES_YAML
    tv = {"sd_bin": "/opt/sd-server", "sd_args": "--diffusion-fa --steps 20"}
    m = make_model("i", role="image", cli_args="--steps 30")
    m.gguf_path = Path("/models/img/flux-4b.gguf")
    cmd, _ = get_backend("sd-server").build_cmd(m, 4096, 1, "q8_0", tv)
    assert cmd.count("--steps") == 1
    assert "--steps 30" in cmd
    assert "--diffusion-fa" in cmd



def test_render_command_precedence_order():  # §LLAMA_SERVER_BACKEND_SHAPE
    # Later sources overwrite earlier ones per flag; each flag emitted once.
    from llama_packer.utils import render_command
    # Later sources overwrite earlier values per flag; each flag emitted once
    # (at its first-seen position).
    cmd = render_command(
        ["srv"], ["-c", "4096", "--parallel", "1"],
        global_args="-b 512 --flash-attn on",
        role_flags="-b 4096 -ub 4096",
        cli_args="-c 8192",
    )
    assert cmd == "srv -c 8192 --parallel 1 -b 4096 --flash-attn on -ub 4096"


def test_render_command_empty_sources():  # §LLAMA_SERVER_BACKEND_SHAPE
    from llama_packer.utils import render_command
    assert render_command(["srv"], []) == "srv"
    assert render_command(["srv"], ["-x"], global_args="", role_flags="") == "srv -x"


def test_render_command_flag_order_preserved_within_source():  # §LLAMA_SERVER_BACKEND_SHAPE
    from llama_packer.utils import render_command
    cmd = render_command(["srv"], ["--z-last", "1", "--a-first", "2"])
    assert cmd == "srv --z-last 1 --a-first 2"


def test_llama_server_multiple_loras_comma_joined(make_model):  # §LLAMA_SERVER_BACKEND
    m = make_model("m")
    m._resolved_loras = [Path("/a/x.gguf"), Path("/a/y.gguf")]
    cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert cmd.count("--lora") == 1
    assert "--lora /a/x.gguf,/a/y.gguf" in cmd



def test_llama_server_image_token_flags(make_model, tmp_path):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    # Declared image token bounds on a vision model are emitted as CLI flags.
    (tmp_path / "v-mmproj.gguf").write_bytes(b"mm")
    m = make_model("v", mmproj={"file": "v-mmproj.gguf",
                                "capabilities": ["image"],
                                "image_min_tokens": 1024,
                                "image_max_tokens": 4096})
    cmd, _ = LlamaServerBackend().build_cmd(m.view_for(True), 32768, 1,
                                            "q8_0", _tvars())
    assert "--mmproj" in cmd
    assert "--image-min-tokens 1024" in cmd
    assert "--image-max-tokens 4096" in cmd


def test_llama_server_no_image_flags_without_declaration(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    # No sidecar declaration -> no flags (defaults come from the model).
    cmd, _ = LlamaServerBackend().build_cmd(make_model("m"), 32768, 1, "q8_0", _tvars())
    assert "--image-min-tokens" not in cmd
    assert "--image-max-tokens" not in cmd


def test_llama_server_image_tokens_without_mmproj_warned(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    m = make_model("m", **{"image_min_tokens": 1024})
    with caplog.at_level(logging.WARNING):
        cmd, _ = LlamaServerBackend().build_cmd(m, 32768, 1, "q8_0", _tvars())
    assert "--image-min-tokens" not in cmd
    assert any("no mmproj companion" in r.message for r in caplog.records)


def test_llama_server_image_tokens_static_arch_skipped(make_model, tmp_path,  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
                                                       monkeypatch, caplog):
    # Static-resolution vision archs (Gemma/SigLIP, ~256 tokens/image fixed)
    # ignore the flags — declared bounds are warned about and skipped.
    (tmp_path / "g-mmproj.gguf").write_bytes(b"mm")
    m = make_model("g", mmproj={"file": "g-mmproj.gguf",
                                "capabilities": ["image"],
                                "image_min_tokens": 1024})
    monkeypatch.setattr("llama_packer.utils.gguf_header_probe",
                        lambda p: ("gemma4", True))
    with caplog.at_level(logging.WARNING):
        cmd, _ = LlamaServerBackend().build_cmd(m.view_for(True), 32768, 1,
                                                "q8_0", _tvars())
    assert "--image-min-tokens" not in cmd
    assert any("static-resolution" in r.message for r in caplog.records)


def test_llama_server_image_tokens_text_variant_skipped(make_model, tmp_path):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    # The -text variant serves no vision: flags dropped without a warning.
    (tmp_path / "v-mmproj.gguf").write_bytes(b"mm")
    m = make_model("v", mmproj={"file": "v-mmproj.gguf",
                                "capabilities": ["image"],
                                "image_min_tokens": 1024})
    cmd, _ = LlamaServerBackend().build_cmd(m.view_for(False), 32768, 1,
                                            "q8_0", _tvars(),
                                            include_mmproj=False)
    assert "--image-min-tokens" not in cmd
    assert "--mmproj" not in cmd


def test_vllm_warns_on_reasoning_format(make_model, caplog):  # §SPEC_SPECIFICATION_REASONING
    import logging
    m = make_model("v", hf_repo="org/model", **{"reasoning-format": "deepseek"})
    with caplog.at_level(logging.WARNING):
        get_backend("vllm").warn_unhandled(
            {k for k in SETTING_KEYS if k in m.frontmatter} - FRAMEWORK_CONSUMED - METADATA_ONLY
        )
    assert any("reasoning-format" in r.message for r in caplog.records)


def test_infer_backend_allowed_reorders_and_disables(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    m = make_model("s", hf_repo="org/model")
    m.gguf_path = Path("/models/s.safetensors")
    avail = {"vllm_image": "img", "vllm_bin": "vllm"}
    # Preference reorder: host binary beats docker when listed first.
    assert infer_backend(m, avail, allowed=["vllm", "vllm-docker"]) == "vllm"
    # Disable: unlisted backends are not usable even with resources present.
    assert infer_backend(m, avail, allowed=["llama-server"]) is None
    # Unknown names in the list are ignored defensively.
    assert infer_backend(m, avail, allowed=["nope", "vllm"]) == "vllm"


def test_apply_overrides_backend_is_alien(make_model, caplog):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.scope import ScopeStack
    m = make_model("p", backend="vllm-docker")
    m.stub = False
    stack = ScopeStack(avail={"llama_bin": "/opt/llama-server",
                              "vllm_image": "img"},
                       allowed=["llama-server"])
    m.resolve_companions()
    stack.finalize(m)
    assert "not a sidecar key" in caplog.text
    assert getattr(m, "_override_error", None) and "engines: required" in m._override_error


def test_vllm_role_task_flags(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    host = get_backend("vllm")
    rerank = make_model("r", hf_repo="org/reranker", role="rerank")
    cmd, _ = host.build_cmd(rerank, 8192, 1, "q8_0", _tvars())
    assert "--task score" in cmd
    embed = make_model("e", hf_repo="org/embedder", role="embeddings")
    cmd, _ = host.build_cmd(embed, 8192, 1, "q8_0", _tvars())
    assert "--task embed" in cmd
    chat = make_model("c", hf_repo="org/chat")
    cmd, _ = host.build_cmd(chat, 8192, 1, "q8_0", _tvars())
    assert "--task" not in cmd


def test_vllm_docker_rerank_task_flag(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    m = make_model("dr", hf_repo="org/reranker", role="rerank")
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 8192, 1, "q8_0", _tvars())
    assert "--task score" in cmd


def test_vllm_speculative_suppressed_off_chat(make_model):  # §SPEC_SPECIFICATION_DECODING_MTP
    # mtp: true must not leak --speculative-config into a pooling model's cmd.
    r = make_model("mr", hf_repo="org/reranker", role="rerank", mtp=True)
    cmd, meta = get_backend("vllm").build_cmd(r, 8192, 1, "q8_0", _tvars())
    assert "--speculative-config" not in cmd
    assert meta["mtp_enabled"] is False
    # ...but chat models keep it.
    c = make_model("mc", hf_repo="org/chat", mtp=True)
    cmd, meta = get_backend("vllm").build_cmd(c, 8192, 1, "q8_0", _tvars())
    assert "--speculative-config" in cmd
    assert meta["mtp_enabled"] is True


def test_unsupported_reason_accepts_vllm_rerank(make_model):  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    from llama_packer.backends import infer_backend
    m = make_model("r3", role="rerank")
    m.gguf_path = None
    m.frontmatter["hf_url"] = "https://huggingface.co/org/R3-rerank"
    assert infer_backend(m, {"vllm_image": "img"}) == "vllm-podman"



def _safetensors_model(tmp_path, stem="st", **fm):
    """A vLLM Model whose local file is a real .safetensors under tmp_path."""
    from llama_packer.model import Model
    f = tmp_path / f"{stem}.safetensors"
    f.write_bytes(b"w")
    from conftest import fake_tasks
    model = Model(tmp_path / f"{stem}.md", {"name": stem, **fm})
    model.gguf_path = f
    model.tasks_resolved = fake_tasks(fm)
    return model


def test_vllm_quantization_flag(make_model):  # §VLLM_BACKEND_VERBATIM
    m = make_model("v", hf_repo="org/model", vllm_quantization="modelopt_mixed")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--quantization modelopt_mixed" in cmd
    dcmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--quantization modelopt_mixed" in dcmd
    # Absent -> not emitted: vLLM auto-detects from the checkpoint config.
    m2 = make_model("v2", hf_repo="org/model")
    cmd2, _ = get_backend("vllm").build_cmd(m2, 65536, 1, "q8_0", _tvars())
    assert "--quantization" not in cmd2


def test_vllm_moe_backend_flag(make_model):  # §VLLM_BACKEND_VERBATIM
    m = make_model("v", hf_repo="org/moe", moe_backend="marlin")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--moe-backend marlin" in cmd
    m2 = make_model("v2", hf_repo="org/dense")
    cmd2, _ = get_backend("vllm").build_cmd(m2, 65536, 1, "q8_0", _tvars())
    assert "--moe-backend" not in cmd2


def test_vllm_mamba_flags(make_model, caplog):  # §VLLM_BACKEND_VERBATIM
    full = {
        "backend": "flashinfer",
        "ssm_cache_dtype": "float16",
        "stochastic_rounding": True,
        "philox_rounds": 5,
        "cache_mode": "align",
    }
    m = make_model("v", hf_repo="org/hybrid", mamba=full)
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    for flag in ("--mamba-backend flashinfer",
                 "--mamba-ssm-cache-dtype float16",
                 "--enable-mamba-cache-stochastic-rounding",
                 "--mamba-cache-philox-rounds 5",
                 "--mamba-cache-mode align"):
        assert flag in cmd, flag
    # Partial mapping -> only the set sub-keys emit.
    m2 = make_model("v2", hf_repo="org/hybrid2", mamba={"backend": "triton"})
    cmd2, _ = get_backend("vllm").build_cmd(m2, 65536, 1, "q8_0", _tvars())
    assert "--mamba-backend triton" in cmd2
    assert "--mamba-ssm-cache-dtype" not in cmd2
    # A bare boolean is malformed: warn + no flags.
    m3 = make_model("v3", hf_repo="org/hybrid3", mamba=True)
    with caplog.at_level(logging.WARNING):
        cmd3, _ = get_backend("vllm").build_cmd(m3, 65536, 1, "q8_0", _tvars())
    assert "--mamba" not in cmd3
    assert any("must be a mapping" in r.message for r in caplog.records)
    # Unknown sub-keys are warned, not silently dropped.
    m4 = make_model("v4", hf_repo="org/hybrid4",
                    mamba={"backend": "auto", "bakend": "oops"})
    with caplog.at_level(logging.WARNING):
        cmd4, _ = get_backend("vllm").build_cmd(m4, 65536, 1, "q8_0", _tvars())
    assert "--mamba-backend auto" in cmd4
    assert any("unknown mamba sub-key" in r.message for r in caplog.records)


def test_vllm_tool_call_parser(make_model):  # §VLLM_BACKEND_VERBATIM
    m = make_model("v", hf_repo="org/chat", tool_call_parser="qwen3_coder")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--enable-auto-tool-choice" in cmd
    assert "--tool-call-parser qwen3_coder" in cmd
    # Non-chat roles get no parser flags (generation-only feature).
    e = make_model("e", hf_repo="org/embedder", role="embeddings",
                   tool_call_parser="qwen3_coder")
    ecmd, _ = get_backend("vllm").build_cmd(e, 8192, 1, "q8_0", _tvars())
    assert "--tool-call-parser" not in ecmd


def test_vllm_reasoning_parser(make_model):  # §VLLM_BACKEND_VERBATIM
    # Distinct from llama.cpp's --reasoning-format (which _strip_llama_only_flags
    # removes from vllm args): --reasoning-parser is a different string and stays.
    m = make_model("v", hf_repo="org/chat", reasoning_parser="nemotron_v3")
    cmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert "--reasoning-parser nemotron_v3" in cmd
    assert "--reasoning-format" not in cmd
    r = make_model("r", hf_repo="org/reranker", role="rerank",
                   reasoning_parser="nemotron_v3")
    rcmd, _ = get_backend("vllm").build_cmd(r, 8192, 1, "q8_0", _tvars())
    assert "--reasoning-parser" not in rcmd



def _hf_snapshot(tmp_path, repo_dir="models--org--draft", snap="d1"):
    """Fake HF hub layout; returns (hf_root, snapshot_dir)."""
    hf = tmp_path / "hf"
    d = hf / "hub" / repo_dir / "snapshots" / snap
    d.mkdir(parents=True)
    (d / "draft.safetensors").write_bytes(b"x")
    return hf, d


def test_vllm_spec_draft_local_path_docker(make_model, tmp_path):  # §VLLM_BACKEND_DOCKER_PODMAN
    hf, snap = _hf_snapshot(tmp_path)
    m = make_model("v", hf_repo="org/model",
                   speculative_config={"method": "draft_model",
                                       "model": str(snap),
                                       "num_speculative_tokens": 3})
    tv = {**_tvars(), "hf_cache": str(hf)}
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    assert f"-v {hf}:/root/.cache/huggingface" in cmd
    ref = "/root/.cache/huggingface/hub/models--org--draft/snapshots/d1"
    assert ref in cmd
    import json as _json
    # JSON is the trailing token of this cmd (no tool/reasoning parser set).
    spec = _json.loads(cmd.split("--speculative-config ", 1)[1].strip())
    assert spec.get("model") == ref
    # Host backend keeps the raw host path.
    hcmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert str(snap) in hcmd
    assert "/root/.cache/huggingface" not in hcmd


def test_vllm_spec_draft_models_dir_docker(make_model, tmp_path):  # §VLLM_BACKEND_DOCKER_PODMAN
    (tmp_path / "draft.safetensors").write_bytes(b"x")
    m = make_model("v", hf_repo="org/model",
                   speculative_config={"method": "draft_model",
                                       "model": str(tmp_path / "draft.safetensors"),
                                       "num_speculative_tokens": 3})
    tv = {**_tvars(), "models_dirs": [str(tmp_path)]}
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    # Under a models_dir the ref rides the existing /models bind — no extra mount.
    assert '"model":"/models/draft.safetensors"' in cmd
    assert "-v" in cmd  # the models_dir bind itself


def test_vllm_spec_draft_elsewhere_docker(make_model, tmp_path):  # §VLLM_BACKEND_DOCKER_PODMAN
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "draft.safetensors").write_bytes(b"x")
    m = make_model("v", hf_repo="org/model",
                   speculative_config={"method": "draft_model",
                                       "model": str(other / "draft.safetensors")})
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert f"-v {other}:/ext0" in cmd
    assert '"model":"/ext0/draft.safetensors"' in cmd


def test_vllm_docker_model_ref_mapped(make_model, tmp_path):  # §DOCKER_TRANSPORT
    # Local safetensors refs are container-path rewritten (the old host-path leak).
    m = _safetensors_model(tmp_path)
    tv = {**_tvars(), "models_dirs": [str(tmp_path)]}
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    assert "--model /models/st.safetensors" in cmd
    # Under the HF cache root -> /root/.cache/huggingface/<rel>.
    hf, snap = _hf_snapshot(tmp_path)
    m2 = _safetensors_model(tmp_path, stem="st2")
    m2.gguf_path = snap / "draft.safetensors"
    tv2 = {**_tvars(), "hf_cache": str(hf)}
    cmd2, _ = get_backend("vllm-docker").build_cmd(m2, 65536, 1, "q8_0", tv2)
    assert "--model /root/.cache/huggingface/hub/models--org--draft/snapshots/d1/draft.safetensors" in cmd2
    # Host backend keeps the raw host path.
    hcmd, _ = get_backend("vllm").build_cmd(m, 65536, 1, "q8_0", _tvars())
    assert f"--model {tmp_path / 'st.safetensors'}" in hcmd


def test_vllm_docker_hf_mount_offline(make_model, caplog):  # §VLLM_BACKEND_DOCKER_PODMAN
    tv = {**_tvars(), "hf_cache": "/nas/hf"}
    m = make_model("v", hf_repo="org/model")
    cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    assert "-v /nas/hf:/root/.cache/huggingface" in cmd
    assert "-e HF_HOME=/root/.cache/huggingface" in cmd
    assert "-e HF_HUB_OFFLINE=1" in cmd
    # Empty hf_cache + repo-id ref -> no hub mount (the offline env vars stay
    # — env is unconditional; the models_dir bind is unrelated); the pack-time
    # warning names the fix.  The hub mount's source is exactly the configured
    # hf_cache path, so its absence is the assertion.
    m2 = make_model("v2", hf_repo="org/model")
    with caplog.at_level(logging.WARNING):
        cmd2, _ = get_backend("vllm-docker").build_cmd(m2, 65536, 1, "q8_0", _tvars())
    assert "-v /nas/hf:" not in cmd2
    assert any("hf_cache is not configured" in r.message for r in caplog.records)


def test_vllm_docker_local_file_no_hf_warning(make_model, tmp_path, caplog):  # §VLLM_BACKEND_DOCKER_PODMAN
    # A local-file model needs no hub; empty hf_cache must not warn.
    m = _safetensors_model(tmp_path)
    tv = {**_tvars(), "models_dirs": [str(tmp_path)]}
    with caplog.at_level(logging.WARNING):
        cmd, _ = get_backend("vllm-docker").build_cmd(m, 65536, 1, "q8_0", tv)
    assert not any("hf_cache is not configured" in r.message
                   for r in caplog.records)
    assert "--model /models/st.safetensors" in cmd



def test_whisper_server_registered():  # §WHISPER_SERVER_BACKEND
    b = get_backend("whisper-server")
    assert b.formats == {".bin"}
    assert b.endpoints == {endpoints.TRANSCRIPTIONS}
    assert b.proxied is True


def test_whisper_server_requires_binary(make_model):  # §WHISPER_SERVER_BACKEND
    b = get_backend("whisper-server")
    assert not b.is_available({})
    assert b.is_available({"whisper_bin": "/opt/whisper-server"})


def test_whisper_server_cmd(make_model):  # §WHISPER_SERVER_BACKEND_SHAPE
    m = make_model("w", role="s2t")
    m.gguf_path = Path("/models/s2t/ggml-large-v3.bin")
    cmd, meta = get_backend("whisper-server").build_cmd(
        m, 32768, 1, "q8_0", {"whisper_bin": "/opt/whisper-server"})
    assert cmd.startswith("/opt/whisper-server --host 0.0.0.0 --port ${PORT}")
    assert "--model /models/s2t/ggml-large-v3.bin" in cmd
    assert "--parallel 1" in cmd
    assert meta == {}


def test_whisper_server_cli_args_pass_through(make_model):  # §WHISPER_SERVER_BACKEND_SHAPE
    m = make_model("w", role="s2t", cli_args="--language en")
    m.gguf_path = Path("/models/s2t/ggml-base.bin")
    cmd, _ = get_backend("whisper-server").build_cmd(
        m, 32768, 1, "q8_0", {"whisper_bin": "whisper-server"})
    assert "--language en" in cmd


def test_infer_backend_whisper(make_model):  # §SPEC_SPECIFICATION_BACKEND
    from llama_packer.backends import infer_backend
    m = make_model("w", role="s2t")
    m.gguf_path = Path("/models/s2t/ggml-base.bin")
    # No whisper binary configured → no inference.
    assert infer_backend(m, {"llama_bin": "/opt/llama"}) is None
    # Configured → whisper-server wins for role s2t (.bin is not .gguf anyway).
    assert infer_backend(m, {"llama_bin": "/opt/llama",
                             "whisper_bin": "/opt/whisper-server"}) == "whisper-server"


def test_fixed_overhead_backends_include_whisper():  # §SPEC_SPECIFICATION_MANAGEMENT
    from llama_packer.backends import FIXED_OVERHEAD_BACKENDS
    assert FIXED_OVERHEAD_BACKENDS == {"sd-server", "whisper-server", "audio-cpp"}



def test_audio_cpp_registered():  # §AUDIO_CPP_BACKEND
    b = get_backend("audio-cpp")
    assert b.formats == {".gguf", ".safetensors", "hf_repo"}
    assert b.endpoints == {endpoints.TRANSCRIPTIONS, endpoints.SPEECH}
    assert b.proxied is True
    assert b.check_endpoint == "/health"
    assert b.stop_cmd is None  # host launch: no container lifecycle


def test_audio_cpp_requires_binary():  # §AUDIO_CPP_BACKEND
    b = get_backend("audio-cpp")
    assert not b.is_available({})
    assert b.is_available({"audio_cpp_bin": "/opt/audiocpp_server"})


def test_audio_cpp_cmd_shape(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("chatterbox", role="t2s", audio_cpp={
        "family": "chatterbox", "task": "tts",
        "options": {"temperature": 0.8, "top_p": 0.8}})
    cmd, meta = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "/opt/audiocpp_server",
        "audio_cpp_backend": "cuda",
        "audio_cpp_voice_dir": "/opt/voices",
    })
    assert cmd.startswith(
        "sh -c 'mkdir -p /tmp/llama-swap && cat > "
        "/tmp/llama-swap/audiocpp-chatterbox-${PORT}.json <<JSON")
    assert cmd.endswith(
        "exec /opt/audiocpp_server --config "
        "/tmp/llama-swap/audiocpp-chatterbox-${PORT}.json'")
    assert '"port":${PORT}' in cmd            # unquoted -> JSON number
    assert "\n" in cmd                            # heredoc newlines are load-bearing
    assert "\nJSON\n" in cmd                      # heredoc terminator on its own line
    assert '"id":"chatterbox"' in cmd             # bare stem: no tail passed here
    assert '"family":"chatterbox"' in cmd
    assert '"task":"tts"' in cmd
    assert '"backend":"cuda"' in cmd
    assert '"voice_dir":"/opt/voices"' in cmd
    assert '"default_request_options":{"temperature":0.8,"top_p":0.8}' in cmd
    assert str(m.gguf_path) in cmd
    assert meta == {}


def test_audio_cpp_embeds_the_entry_id_the_router_uses(make_model):  # §AUDIO_CPP_BACKEND_ENTRY
    """The engine id must be the id llama-swap publishes the entry under.

    audio.cpp validates the requested model against its own `server.json`
    `models[].id` and answers "unknown model id" on a mismatch — so a server
    id that is not the entry id makes every audio request fail at the router.
    Audio entries always carry a flags tail (`.s` speech-out, `.a`
    audio-in), which is why passing the bare stem was never enough.
    """
    m = make_model("chatterbox", role="t2s", audio_cpp={"family": "chatterbox"})
    cmd, _ = get_backend("audio-cpp").build_cmd(
        m, 0, 1, "q8_0", {"audio_cpp_bin": "/opt/audiocpp_server"},
        entry_id="chatterbox.s")
    assert '"id":"chatterbox.s"' in cmd


def test_audio_cpp_task_defaults_by_role(make_model):  # §AUDIO_CPP_BACKEND_ROLES
    tts = make_model("t", role="t2s")
    cmd, _ = get_backend("audio-cpp").build_cmd(tts, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"task":"tts"' in cmd
    asr = make_model("a", role="s2t")
    cmd, _ = get_backend("audio-cpp").build_cmd(asr, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"task":"asr"' in cmd


def test_infer_backend_audio_cpp_vs_whisper(make_model):  # §WHISPER_SERVER_BACKEND_AUDIO_CPP
    from llama_packer.backends import infer_backend
    # audio t2s GGUF -> audio-cpp
    a = make_model("a", role="t2s")
    assert infer_backend(a, {"audio_cpp_bin": "x"}) == "audio-cpp"
    # whisper .bin (s2t) stays on whisper-server — audio.cpp has no whisper
    # family and cannot load GGML .bin models.
    w = make_model("w", role="s2t")
    w.gguf_path = Path("/models/s2t/ggml-large-v3.bin")
    assert (infer_backend(w, {"whisper_bin": "y", "audio_cpp_bin": "x"})
            == "whisper-server")
    # audio s2t GGUF -> audio-cpp
    g = make_model("g", role="s2t")
    assert (infer_backend(g, {"audio_cpp_bin": "x", "whisper_bin": "y"})
            == "audio-cpp")



def _audio_cmd(m, tvars):
    return get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", tvars)


def test_audio_cpp_rocm_alias_and_best_rejected(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={"family": "kokoro_tts"})
    # rocm normalizes to hip
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend": "rocm"})
    assert '"backend":"hip"' in cmd
    # best is CLI-only upstream — rejected, falls back to cpu
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend": "best"})
    assert '"backend":"cpu"' in cmd
    # unknown value falls back to cpu
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend": "tpu"})
    assert '"backend":"cpu"' in cmd


def test_audio_cpp_sidecar_backend_wins_over_tvars(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={
        "family": "kokoro_tts", "backend": "cpu"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend": "cuda",
        "audio_cpp_backend_auto": "vulkan"})
    assert '"backend":"cpu"' in cmd
    # sidecar absent -> explicit tvars (CLI > profiles) beats vendor auto
    m2 = make_model("c2", role="t2s", audio_cpp={"family": "kokoro_tts"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m2, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend": "cuda",
        "audio_cpp_backend_auto": "vulkan"})
    assert '"backend":"cuda"' in cmd
    # nothing explicit -> vendor auto
    cmd, _ = get_backend("audio-cpp").build_cmd(m2, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_backend_auto": "vulkan"})
    assert '"backend":"vulkan"' in cmd


def test_audio_cpp_probe_warning(caplog, make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={"family": "kokoro_tts"})
    with caplog.at_level(logging.WARNING, logger="llama_packer.backends.audio_cpp"):
        cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
            "audio_cpp_bin": "x", "audio_cpp_backend": "cuda",
            "audio_cpp_bin_backends": "vulkan,cpu"})
    assert '"backend":"cuda"' in cmd  # still emitted — warn, not fatal
    assert any("does not report backend" in r.message for r in caplog.records)


def test_audio_cpp_device_threads_sidecar_wins(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={
        "family": "kokoro_tts", "device": 1, "threads": 8})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_device": 3, "audio_cpp_threads": 2})
    assert '"device":1' in cmd
    assert '"threads":8' in cmd
    # sidecar absent -> tvars -> defaults (device 0, threads 4)
    m2 = make_model("c2", role="t2s", audio_cpp={"family": "kokoro_tts"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m2, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"device":0' in cmd
    assert '"threads":4' in cmd


def test_audio_cpp_lazy_load_always(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={"family": "kokoro_tts"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"lazy_load":true' in cmd


def test_audio_cpp_voice_mapping(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    # voice_ref -> object form (reference_text alongside)
    m = make_model("cb", role="t2s", audio_cpp={
        "family": "chatterbox", "voice_ref": "voices/jk.wav",
        "reference_text": "reference transcript"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert ("default_voice_preset\":{\"voice_ref\":\"voices/jk.wav\","
            "\"reference_text\":\"reference transcript\"}") in cmd
    # plain voice -> string preset (preset name / voice_dir wav / voice id)
    m2 = make_model("k", role="t2s", audio_cpp={
        "family": "kokoro_tts", "voice": "af_heart"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m2, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"default_voice_preset":"af_heart"' in cmd
    # voice_ref wins over voice (upstream precedence)
    m3 = make_model("cb2", role="t2s", audio_cpp={
        "family": "chatterbox", "voice": "jk",
        "voice_ref": {"type": "base64", "data": "UklGRg=="}})
    cmd, _ = get_backend("audio-cpp").build_cmd(m3, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"default_voice_preset":{"voice_ref":{"type":"base64","data":"UklGRg=="}}' in cmd
    assert '"jk"' not in cmd.replace('"id":"cb2"', "")


def test_audio_cpp_voice_presets_pass_through(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("cb", role="t2s", audio_cpp={
        "family": "pocket_tts",
        "voice_presets": {"narrator": {"voice_id": "alba"}}})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"voice_presets":{"narrator":{"voice_id":"alba"}}' in cmd


def test_audio_cpp_load_and_session_options(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("p", role="t2s", audio_cpp={
        "family": "pocket_tts",
        "load_options": {"language": "english"},
        "session_options": {"language": "english"}})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"load_options":{"language":"english"}' in cmd
    assert '"session_options":{"language":"english"}' in cmd


def test_audio_cpp_model_spec_override(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    # per-model sidecar key
    m = make_model("m", role="t2s", audio_cpp={
        "family": "qwen3_tts", "model_spec_override": "/specs/qwen3_tts.json"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"model_spec_override":"/specs/qwen3_tts.json"' in cmd
    # profiles.yaml server knob -> top-level key
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x",
        "audio_cpp_model_spec_override": "/specs"})
    assert '"model_spec_override":"/specs"' in cmd


def test_audio_cpp_family_task_defaults_and_warnings(caplog, make_model):  # §AUDIO_CPP_BACKEND_ROLES
    # family default task map (verified 0.8.0 loader table)
    m = make_model("kk", role="t2s", audio_cpp={"family": "kokoro_tts"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"family":"kokoro_tts"' in cmd
    assert '"task":"tts"' in cmd
    cb = make_model("cb", role="t2s", audio_cpp={"family": "chatterbox"})
    cmd, _ = get_backend("audio-cpp").build_cmd(cb, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"task":"clon"' in cmd
    # chatterbox + tts warns clone-only
    cbt = make_model("cbt", role="t2s", audio_cpp={
        "family": "chatterbox", "task": "tts"})
    with caplog.at_level(logging.WARNING,
                         logger="llama_packer.backends.audio_cpp"):
        get_backend("audio-cpp").build_cmd(cbt, 0, 1, "q8_0",
                                           {"audio_cpp_bin": "x"})
    assert any("clone-only" in r.message or "no zero-shot" in r.message
               for r in caplog.records)


def test_audio_cpp_missing_family_warns(caplog, make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("nofam", role="t2s")
    with caplog.at_level(logging.WARNING,
                         logger="llama_packer.backends.audio_cpp"):
        cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                    {"audio_cpp_bin": "x"})
    assert '"family":"nofam"' in cmd  # stem fallback, warned


def test_audio_cpp_tmpdir_env_shield(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("c", role="t2s", audio_cpp={"family": "kokoro_tts"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0", {
        "audio_cpp_bin": "x", "audio_cpp_tmpdir": "/tmp/audiocpp-tmp"})
    assert cmd.endswith(
        "exec env TMPDIR=/tmp/audiocpp-tmp x --config "
        "/tmp/llama-swap/audiocpp-c-${PORT}.json'")
    # absent tmpdir keeps the plain exec
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert cmd.endswith(
        "exec x --config /tmp/llama-swap/audiocpp-c-${PORT}.json'")


def test_audio_cpp_mode_streaming(make_model):  # §AUDIO_CPP_BACKEND_SIDECAR
    m = make_model("nm", role="s2t", audio_cpp={
        "family": "nemotron_asr", "mode": "streaming"})
    cmd, _ = get_backend("audio-cpp").build_cmd(m, 0, 1, "q8_0",
                                                {"audio_cpp_bin": "x"})
    assert '"mode":"streaming"' in cmd
