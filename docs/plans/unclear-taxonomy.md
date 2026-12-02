# Unclear taxonomy references

Working list (NOT canonical docs, NOT taxonomy; docs/plans). Notice patterns.
Tests with unclear/borderline/no appropriate `§ID`. No invented names.

| Test | Reason | Suggested §ID / action |
|---|---|---|
| test_merge_base_expression_missing_below_skipped | `SPEC_SPECIFICATION_MODES` clearer than `..._RULES_RULE` | consider `SPEC_SPECIFICATION_MODES` |
| test_block_denied_keys_error | denial not spelled out in cited OPTIONS | add canonical or keep nearest |
| test_block_missing_file_warns_without_overlay | missing-file-warn/drop not explicit | thin evidence |
| test_merge_does_not_alias_inputs | no canonical req; impl invariant | canonicalize or keep regression guard |
- tests/test_overrides.py::test_infer_backend_safetensors_prefers_podman -> §SPEC_SPECIFICATION_BACKEND (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_infer_backend_safetensors_falls_back_to_host -> §SPEC_SPECIFICATION_BACKEND (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_infer_backend_no_available_backend_skips -> §SPEC_SPECIFICATION_BACKEND (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_infer_backend_respects_allowed_list -> §SPEC_SPECIFICATION_BACKEND (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_resolve_setting_paths_missing_file -> §SPEC_SPECIFICATION_RULES (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_resolve_setting_paths_finds_files -> §SPEC_SPECIFICATION_RULES (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_overrides.py::test_vllm_recipe_keys_settable_by_override_rule -> §SPEC_SPECIFICATION_RULES (unclear/borderline; canonical requirement not explicit for this exact assertion)
- tests/test_tasks.py::test_parse_ctx_size_rejects_junk -> §SPEC_SPECIFICATION_MANAGEMENT_TASKS (unclear; junk handling not explicit)
- tests/test_tasks.py::test_resolve_tasks_accepts_bare_string -> §SPEC_SPECIFICATION_MANAGEMENT_TASKS (thin)
- tests/test_tasks.py::test_catalogue_empty_config_keeps_the_defaults -> §SPEC_SPECIFICATION_MANAGEMENT_TASKS (thin)
- tests/test_tasks.py::test_split_top_respects_parentheses -> §SPEC_SPECIFICATION_ALLOCATION_KEYS (matrix `&`/`|`, no explicit split-top canonical)
- tests/test_tasks.py::test_ctx_label -> §SPEC_SPECIFICATION_FORMAT (ctx_label not explicit in SPEC `### Format`)
- tests/test_tasks.py::test_ctx_label_never_exceeds_four_characters -> §SPEC_SPECIFICATION_FORMAT (four-char limit not explicit)
- tests/test_tasks.py::test_ctx_labels_below_the_mega_threshold_are_unique -> §SPEC_SPECIFICATION_FORMAT (uniqueness not explicit)
- tests/test_tasks.py::test_flags_label_subset_and_order -> §SPEC_SPECIFICATION_FORMAT (flags_label `tivas` not explicit)
- tests/test_tasks.py::test_served_flags_drops_image_and_demoted_tools -> §SPEC_SPECIFICATION_ALLOCATION_DEMOTION (served_flags detail not explicit)
- tests/test_tasks.py::test_none_sacrifice_means_never_degrade -> §SPEC_SPECIFICATION_TIERS (`None` sacrifice not explicit)
- tests/test_backends.py::test_setting_keys_partition -> §ARCHITECTURE_ARCHITECTURE_ENDPOINTS_ARE (SETTING_KEYS partition not explicit)
- tests/test_backends.py::test_render_command_precedence_order -> §LLAMA_SERVER_BACKEND_SHAPE (render_command precedence canonical thin)
- tests/test_backends.py::test_fixed_overhead_backends_include_whisper -> §SPEC_SPECIFICATION_MANAGEMENT (FIXED_OVERHEAD_BACKENDS not explicit)
- tests/test_backends.py::test_llama_server_unset_batch_ubatch_renders_no_flag -> §LLAMA_SERVER_BACKEND (None tier not explicit)
- tests/test_backends.py::test_audio_cpp_* (many) -> §AUDIO_CPP_BACKEND_SIDECAR (audio.cpp recipe keys canonical thin; docs/backends/audio-cpp canonical; no invented)
- tests/test_writer.py::test_emitted_config_plain_is_a_plain_dict -> §ARCHITECTURE_ARCHITECTURE_OWNS (`EmittedConfig.plain`; evidence `SPEC ### write_yaml`; canonical thin)
- tests/test_writer.py::test_chat_models_still_have_no_proxy_fields -> §LLAMA_SWAP_THEM_CAPABILITIES (proxy non-proxied not explicit)
- tests/test_writer.py::test_cache_type_and_parallel_not_in_metadata -> §SPEC_SPECIFICATION_METADATA (exclusion not explicit)
- tests/test_update.py::(many updater CLI/arch/asset/prune specifics) -> §INSTALL_SYSTEMD_ENGINES / §INSTALL_SYSTEMD_LINE (canonical `docs/install.md` covers pipeline but not every test-specific assertion; no invented)
- tests/test_install.py::(systemd install specifics) -> §INSTALL_SYSTEMD (canonical `docs/install.md` `## systemd` broad; test-specific assertions not explicitly named)
- tests/test_fit_params.py::test_vram_mib_affine_prediction -> §SPEC_SPECIFICATION_MANAGEMENT_FORMULA (affine law canonical `SPEC ### llama-fit-params`, formula node chosen)
- tests/test_hardware.py::test_baseline_* + unified -> §SPEC_SPECIFICATION_ALLOCATION (baseline/reserve canonical `SPEC ## Detection` + `## VRAM Allocation`, allocation node chosen)
- tests/test_vram_budget.py::test_vram_mb_pin* + test_whisper_fixed_compute_is_small + test_design_context_sub4k_text_warns -> §SPEC_SPECIFICATION_MANAGEMENT (canonical `### Context Management`, test-specific not explicit)
- tests/test_memory_probe.py::test_probe_does_not_file_companion_draft_as_baked_in -> §SPEC_SPECIFICATION_DECODING_MTP (mtp_baked_in + §SPEC_SPECIFICATION_MANAGEMENT_ACCOUNTING; MTP node chosen)
- tests/test_discovery.py::task_device_* + test_sidecar_device_wins_over_a_task -> §SPEC_SPECIFICATION_MANAGEMENT_TASKS (task `device`, placement canonical `### tasks`, not explicitly named)
- tests/test_profiles.py::test_task_intent_is_accepted + test_task_device_is_validated -> §SPEC_SPECIFICATION_MANAGEMENT_TASKS (intent/device canonical `### tasks`, not explicitly named)
- tests/test_gpu_state.py::* -> §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS (measurement-window guardrails canonical `### llama-fit-params`, not explicitly named)
- tests/test_gpu_vram_monitor.py::fdinfo_* -> §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION (per-process fdinfo canonical `## attribution`, not explicitly named)
- tests/test_model_resolution.py::test_freethought_coercion -> §SPEC_SPECIFICATION_METADATA (`freethought`, not explicitly named; metadata node chosen)
- tests/test_allocation.py::test_floor_mb_from_the_quad -> §ALLOCATION_ALLOCATION_FLOOR (`floor_mb`, not explicitly named)
- tests/test_main.py::health_check_* + host_binary_* + resolve_llama_bin -> §SPEC_SPECIFICATION_MANAGEMENT / §SPEC_SPECIFICATION_SELECTION / §LLAMA_SERVER_BACKEND (CLI helpers not explicitly named in canonical)
- tests/test_edge_branches.py::audio_cpp_* + test_parse_mem_mb_kilobyte_unit -> §AUDIO_CPP_BACKEND / §SPEC_SPECIFICATION_MANAGEMENT (not explicitly named)
- tests/test_capacity.py::test_capacity_unmeasured_cpu_charges_ram + test_int_spare_is_mib_not_gigabytes -> §SPEC_SPECIFICATION_ALLOCATION_CPU / §SPEC_SPECIFICATION_ALLOCATION (not explicitly named)
- tests/test_persist.py::test_persist_* -> §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS (`derived` persistence canonical `### llama-fit-params`, not explicitly named)
- tests/test_planner.py::matrix_knobs + matrix_set + capacity_* + vram_note -> §SPEC_SPECIFICATION_ALLOCATION_KEYS / §SPEC_SPECIFICATION_MANAGEMENT_NOTES / §ALLOCATION_ALLOCATION_AUCTION / §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX (not explicitly named)
- tests/test_transport.py::* -> §ARCHITECTURE_ARCHITECTURE_ENDPOINTS_ARE / §*_TRANSPORT (docs/transports canonical, not explicitly named per test)
- tests/test_build_engine.py::* -> §BUILD_ENGINE_SOURCE* (docs/build-engine `## source`, not explicitly named per test)
- tests/test_macros.py::(macro matching/ordering/idempotent/builtin specifics) -> §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MACROS (canonical `### macros`, not explicitly named per test)
- tests/test_roles.py::* -> §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES (not explicitly named per test)
- tests/test_utils_parsers.py::* -> §SPEC_SPECIFICATION_MANAGEMENT / §SPEC_SPECIFICATION_HFHOME / §SPEC_SPECIFICATION_METADATA / §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS (not explicitly named per test)
- tests/test_utils_paths.py::* -> §SPEC_SPECIFICATION_SELECTION / §INSTALL_SYSTEMD_INSTALLS / §SPEC_SPECIFICATION_MANAGEMENT (not explicitly named per test)
