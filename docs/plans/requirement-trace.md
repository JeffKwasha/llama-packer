# trace: Requirement → test trace

Every traced rule has a named ID, an owner doc section and a test.
See docs/taxonomy.md for the ID scheme; `python extras/check_trace.py`
verifies the registry, citations and generated index.

## declaration: The task is a declaration

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_TASK_DECLARED_ONLY | SPEC.md §Tasks |  | The task comes from the sidecar `tasks:` list; nothing infers or overrides it | `test_task_ids_resolve_to_declared_demands` |
| FLOW_TASK_UNKNOWN_WARNS_IGNORED | SPEC.md §Tasks |  | An unknown task id warns and is ignored — only catalog ids exist | `test_resolve_tasks_ignores_unblessed_tag_with_warning` |
| FLOW_TASK_EMITS_ONE_ENTRY | SPEC.md §Tasks |  | Each satisfiable task emits its own id | `test_every_category_gets_an_entry` |
| FLOW_TASK_UNSERVABLE_EMITS_NOTHING | SPEC.md §Tasks |  | A task that cannot be met at any rung emits **nothing** | `test_rung_is_none_when_the_category_cannot_be_served`, `test_plan_vision_and_text_both_over_budget_disables` |
| FLOW_MODEL_FALLBACK_ENTRY | SPEC.md §Tasks |  | Every model also gets a fallback entry with no task segment | `test_untagged_gets_a_bare_id`, `test_every_model_gets_a_fallback` |
| FLOW_FALLBACK_CAN_EMIT_NOTHING | SPEC.md §Tasks |  | The fallback can itself fail and emit nothing | `test_model_with_no_rung_at_all_emits_nothing` |

## ladder: Vision and the ladder

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_VISION_SHED_BUYS_CONTEXT | SPEC.md §Context Tiers |  | Vision is shed when shedding it buys context | `test_rung_drops_vision_when_it_buys_context`, `test_category_prefers_context_over_capability` |
| FLOW_VISION_KEPT_WHEN_FREE | SPEC.md §Context Tiers |  | Vision is kept when it buys nothing — no capability discarded for no gain | `test_rung_keeps_vision_when_it_is_free` |
| FLOW_INFEASIBLE_RUNG_SKIPPED | SPEC.md §Context Tiers |  | A rung that does not fit is skipped, and the next along the order tried | `test_rung_honours_keep_then_falls_back_to_vision` |
| FLOW_CATEGORY_MAX_CONTEXT_RUNG | SPEC.md §Context Tiers |  | A **category** takes the rung buying the most context | `test_category_prefers_context_over_capability` |
| FLOW_FALLBACK_CAPABILITY_FIRST | SPEC.md §Context Tiers |  | The **fallback** takes the first qualifying rung — capability first | `test_fallback_keeps_capability_until_the_minimum_forces_it` |
| FLOW_FALLBACK_SHEDS_ONLY_WHEN_FORCED | SPEC.md §Context Tiers |  | The fallback sheds only when holding a capability leaves no legal serving | `test_fallback_sheds_when_nothing_else_fits` |
| FLOW_SACRIFICE_ORDER_DRIVES_LADDER | SPEC.md §Context Tiers |  | `sacrifice:` order drives the ladder, not a global order | `test_shed_levels_are_prefixes_of_the_declared_order` |
| FLOW_UNNAMED_CAPABILITIES_SHED_LAST | SPEC.md §Context Tiers |  | Capabilities a category omits are shed last, in the `shed:` order | `test_unnamed_capabilities_come_last_not_first`, `test_shed_order_is_configurable` |
| FLOW_REQUIRED_CAPABILITY_NEVER_SHED | SPEC.md §Context Tiers |  | `require:` is never shed | `test_required_capabilities_are_never_shed` |
| FLOW_REQUIRED_CAPABILITY_GATES_EXISTENCE | SPEC.md §Context Tiers |  | `require:` gates **existence** — a model lacking it emits nothing | `test_require_gates_existence`, `test_require_prevents_the_entry_emitted` |
| FLOW_KEEP_FORBIDS_SHED_ONLY | SPEC.md §Context Tiers |  | `keep:` forbids shedding but does **not** gate existence | `test_keep_protects_from_shedding_without_gating_existence` |
| FLOW_KEEP_ENFORCED_ON_DRAFT_AXIS | SPEC.md §Context Tiers |  | `keep:` is enforced against a real draft axis | `test_keep_draft_is_enforced_now_that_the_axis_exists` |

## floors: Context floors

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_CONTEXT_LENGTH_IS_CEILING | SPEC.md §Context calculation formula |  | `context_length:` is a ceiling, applied in **both** solve branches | `test_sidecar_ceiling_binds_in_the_squeeze_branch`, `test_sidecar_ceiling_is_a_min_not_a_fixed_cap` |
| FLOW_NATIVE_VISION_IMAGE_FLOOR | SPEC.md §Context calculation formula |  | Native vision (no mmproj file) still gets the image floor | `test_solve_context_image_floor_native_vision` |
| FLOW_MAX_CONTEXT_ONLY_PIN | SPEC.md §Context calculation formula |  | Only `--max-context` pins; `context_length:` is never a floor | `test_serving_pin_ignores_the_design_max`, `test_explicit_max_context_still_pins_and_floors`, `test_design_max_is_a_ceiling_not_a_floor` |
| FLOW_CATEGORY_BEATS_TOOLS_HEURISTIC | SPEC.md §Context calculation formula |  | A declared category outranks the tools heuristic | `test_category_floor_beats_the_tools_heuristic` |
| FLOW_OPERATOR_FLOORS_OUTRANK_CATEGORY | SPEC.md §Context calculation formula |  | `min_context:` and `--max-context` outrank a category | `test_category_floor_never_overrides_the_operator` |

## budget: Image resolution budget

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_MEGAPIXEL_CONVERTS_THROUGH_GEOMETRY | docs/models/vision-context.md |  | A megapixel budget converts to tokens through the projector geometry | `test_min_image_megapixels_converts_through_geometry` |
| FLOW_IMAGE_FLOOR_INCLUDES_OUTPUT_RESERVE | docs/models/vision-context.md |  | The image floor includes the output reserve | `test_min_image_megapixels_floor_includes_output_reserve` |
| FLOW_NONPROPORTIONAL_PROJECTOR_WARNED | docs/models/vision-context.md |  | A projector that does not scale with pixels is warned and ignored | `test_min_image_megapixels_ignored_on_non_proportional` |
| FLOW_IMAGE_BUDGET_CLAMPED_WITH_WARNING | docs/models/vision-context.md |  | A budget above the declared cap is warned and clamped | `test_min_image_megapixels_too_large_warns` |
| FLOW_ZERO_IMAGE_BUDGET_DROPS_REQUIREMENT | docs/models/vision-context.md |  | `min_image_megapixels: 0` drops the requirement and warns | `test_min_image_megapixels_zero_allows_shedding` |
| FLOW_IMAGE_BUDGET_KEEPS_VISION | docs/models/vision-context.md |  | A megapixel budget keeps vision from being shed | `test_min_image_megapixels_keeps_vision` |
| FLOW_NO_BUDGET_LETS_VISION_SHED | docs/models/vision-context.md |  | No budget leaves vision shed-able; 0 drops the requirement | `test_no_budget_leaves_vision_shed_able`, `test_zero_budget_drops_the_vision_requirement` |

## ids: Entry ids

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_ENTRY_ID_IGNORES_CONTEXT | SPEC.md §Output Format |  | The id carries no context — 182k → 180k must not rename a model | `test_duplicate_ids_do_not_move_when_context_moves` |
| FLOW_UNTAGGED_BARE_STEM_ID | SPEC.md §Output Format |  | An untagged entry is the bare stem | `test_untagged_gets_a_bare_id` |
| FLOW_UNSLUGGABLE_NAME_DROPS_SEGMENT | SPEC.md §Output Format |  | A name that cannot be slugged drops the segment, not the entry | `test_unusable_category_name_falls_back_to_a_bare_id` |
| FLOW_ENTRY_ID_STABLE_ACROSS_REPACKS | SPEC.md §Output Format |  | Ids stay stable across repacks; the disambiguator describes the serving | `test_same_model_two_groups_disambiguated` |

## safety: VRAM safety

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_NO_ENTRY_EXCEEDS_VRAM | SPEC.md §VRAM Allocation |  | No emitted entry may need more VRAM than exists | `test_solve_context_never_reports_a_context_it_cannot_afford`, `test_overallocation_guard_catches_an_injected_violation` |
| FLOW_OVERALLOCATION_GUARD_QUIET_WHEN_SANE | SPEC.md §VRAM Allocation |  | The guard stays quiet and drops nothing on a sane plan | `test_overallocation_guard_is_quiet_when_the_plan_is_sane` |
| FLOW_CPU_CHAT_SLOTS_USE_HOST_BUDGET | SPEC.md §VRAM Allocation |  | A CPU-served chat model prices its slots inside the host allocation like any other model; a larger parallel charge lowers the context | `test_cpu_served_chat_prices_slots_in_its_host_allocation`, `test_cpu_parallel_charge_flips_the_served_context` |
| FLOW_TOOLS_DEMOTED_ON_OWN_CONTEXT | SPEC.md §VRAM Allocation |  | `tools` is demoted on the entry's **own** served context | `test_plan_demotes_tools_below_the_threshold_without_a_matrix`, `test_plan_keeps_tools_when_the_context_clears_the_threshold` |

## Allocation: Allocation

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_FIXED_SERVING_TASK_CONTEXT_CAP | docs/allocation.md §The auction |  | A fixed-overhead serving is capped at its task's context and charged for that | `test_served_ctx_caps_the_task_context` |
| FLOW_FIXED_ROLE_PARALLEL_IGNORED | docs/allocation.md §The auction |  | Fixed-role parallelism is ignored — never buys context from chat | `test_fixed_role_parallelism_is_ignored` |
| FLOW_FALLBACK_SLOT_EXPONENT_ZERO | docs/allocation.md §The auction |  | The fallback runs the slot solve at exponent 0 | `test_fallback_slot_exponent_is_zero` |
| FLOW_TIE_PREFERS_MORE_SLOTS | docs/allocation.md §The auction |  | Ties in the slot score go to more slots | `test_ties_go_to_more_slots` |

## Deploy: Deploy

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| DEPLOY_INSTALL_ATOMIC | docs/install.md |  | Installs are atomic; a truncated tree is never certified | `test_cpp_truncated_dir_is_not_certified_as_installed` |
| DEPLOY_PRUNE_KEEPS_SYMLINK_TARGET | docs/install.md |  | The pruner never removes a bundle a symlink points at | `test_prune_never_removes_the_bundle_a_symlink_points_at` |
| DEPLOY_AMBIGUOUS_SELECTOR_EXITS_NONZERO | docs/install.md |  | An ambiguous target selector exits non-zero | `test_ambiguous_prefix_is_an_error_not_a_guess` |
| DEPLOY_CPU_CUDA_NEVER_VULKAN | docs/install.md |  | `cpu`/`cuda` do not silently install Vulkan | `test_cpu_backend_does_not_install_vulkan` |
| DEPLOY_VALIDATE_AS_SERVICE_USER | docs/install.md |  | llama-swap validates as the service user, not root | `test_validate_runs_as_the_service_user` |
| DEPLOY_UNIT_VERIFIED_BEFORE_INSTALL | docs/install.md |  | The unit is verified before it becomes the unit systemd reads | `test_rejected_unit_leaves_the_previous_one_installed`, `test_candidate_name_is_a_valid_unit_name` |
| DEPLOY_UNREADABLE_HF_HOME_WARNS | docs/install.md |  | An unreadable `HF_HOME` warns instead of crashing the installer | `test_report_resolved_warns_when_hf_home_is_unreadable` |
| DEPLOY_UNIT_IS_ENABLEABLE | docs/install.md |  | The unit is enableable: it carries `[Install] WantedBy=` | `test_unit_is_enableable` |
| DEPLOY_INACCESSIBLE_PATHS_EXIST_ONLY | docs/install.md |  | `InaccessiblePaths=` lists only directories present on this host | `test_render_unit_lists_only_present_hidden_dirs`, `test_inaccessible_paths_omits_absent` |
| DEPLOY_PROBE_WAITS_FOR_SOCKET | docs/install.md |  | The health probe waits for the socket instead of racing it | `test_probe_waits_for_a_slow_start` |
| DEPLOY_PROBE_DEADLINE_WITH_JOURNAL_HINT | docs/install.md |  | The probe fails, with the journal hint, only after the deadline | `test_probe_gives_up_after_the_deadline` |

## limits: Model listing limits

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_CAPABILITIES_CONTEXT_SERVED_WINDOW | SPEC.md §Model Metadata |  | `capabilities.context` is the served per-slot window, not the trained maximum | `test_capabilities_context_is_served_window` |
| FLOW_MAX_OUTPUT_TOKENS_CANNOT_RAISE_WINDOW | SPEC.md §Model Metadata |  | The generation ceiling defaults to the served window; a sidecar may lower it, never raise it above the window | `test_sidecar_lowers_max_output_tokens`, `test_max_output_tokens_never_exceeds_the_served_window` |

## levels: Log levels

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_PACK_LOG_FLOOR_WARNING | SPEC.md §Log Levels |  | A pack run logs at WARNING unless asked: `-v` lifts it to INFO, and only `--dry-run` lifts the floor on its own | `test_pack_run_is_quiet_by_default`, `test_verbose_flag_lifts_the_level`, `test_dry_run_preview_is_visible_without_a_flag`, `test_verbosity_ladder_and_floor` |

## §Host: CPU-residency measurement (SPEC.md §Host pool)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_HOST_PARSE_READS_FINAL_PASS | SPEC.md §Host pool |  | The host parse reads the buffer lines after the projection pass's closing table — the CPU backend's pass-repeated real sizes are never summed twice | `test_parse_host_buffers_reads_final_pass` |
| FLOW_HOST_PARSE_REPORTS_COMPONENT_SUMS | SPEC.md §Host pool |  | The host parse reports host-side component sums beside the device sums; without a projection table the log parses whole | `test_parse_host_buffers_headerless_log_parses_whole` |
| FLOW_CPU_SHAPE_CARRIES_DEVICE_PIN | SPEC.md §Host pool |  | A `device: cpu` measurement carries the `--n-gpu-layers 0` pin in both the server command and the measurement shape, never duplicated | `test_run_measure_server_cpu_shape_returns_host_buffers`, `test_measurement_shape_stamps_cpu_device` |
| FLOW_CPU_SHAPE_SKIPS_SPILL_REJECTION | SPEC.md §Host pool |  | A CPU-shaped measurement never runs the device-spill rejection; a `-ngl 999` launch that lost its device still measures nothing (spill refuses the host-KV shape) | `test_run_measure_server_cpu_shape_returns_host_buffers`, `test_run_measure_server_gpu_refuses_vulkanless_fullcpu` |
| FLOW_FIT_LOG_HOST_ROW_FALLBACK | SPEC.md §Host pool |  | `parse_fit_log` falls back to the `Host` report row when no device row exists, so CPU quads derive without new tooling; a device row always wins | `test_parse_fit_log_host_row_fallback`, `test_parse_fit_log_prefers_device_row` |
| FLOW_CPU_QUAD_PERSISTED_UNDER_SHAPE | SPEC.md §Host pool |  | The CPU-shaped affine trio derives the exact quad and persists it under the device-stamped shape | `test_measure_affine_trio_cpu_shape_persists_host_quad` |
| FLOW_DEVICE_PARSE_EXCLUDES_HOST_SUMS | SPEC.md §Host pool |  | The device parse stays whole-log: a device run's projection buffers measure 0, host sums never leak into it | `test_parse_device_buffers_whole_log_device_path` |

## evidence: Measurement failure evidence

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_FIT_FAILURE_RECORDS_EVIDENCE | SPEC.md §Measurement via `llama-fit-params` |  | A failed `llama-fit-params` run records the evidence a later diagnosis needs — argv, model facts, exit code and the full log — in a durable artifact, indexed by one journal row; the warning names the artifact and the cause instead of only the exit code | `test_fit_crash_records_argv_and_stderr`, `test_fit_crash_recorded_once_per_invocation`, `test_fit_timeout_records_argv`, `test_fit_unparseable_records_output` |

## subject: A diagnostic names its subject

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_WARNING_NAMES_SIDECAR | docs/development.md §Claims |  | A `tasks:` warning leads with the sidecar's name | `test_usage_warnings_lead_with_the_sidecar_name` |
| FLOW_UNHANDLED_WARNING_NAMES_SIDECAR | docs/development.md §Claims |  | An unhandled-setting warning leads with the sidecar's name | `test_warn_unhandled_names_the_sidecar` |
| FLOW_REGEX_WARNING_NAMES_SIDECAR | docs/development.md §Claims |  | An invalid `allow_profiles` regex warning leads with the sidecar's name | `test_allow_profiles_bad_regex_names_the_sidecar` |
| FLOW_BASE_ERROR_NAMES_ORIGIN | docs/development.md §Claims |  | A failed `base *` expression warning names the layer it came from | `test_merge_bad_base_expression_names_the_origin` |

## pool: Host budget (SPEC.md §Host pool)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_HOST_POOL_CLAMPS_TO_ZERO | SPEC.md §Host pool |  | Host pool floor: an infeasible read clamps the pool to 0, and an over-pool `device: cpu` serving emits no id | `test_host_pool_clamps_to_zero`, `test_cpu_variant_refused_on_small_pool` |
| FLOW_PRESSURE_ZONE_SOURCE_PRECEDENCE | SPEC.md §Host pool |  | Pressure zone: sysctl `(zone high sum, min_free_kbytes floor)` primary; missing/zeroed zoneinfo falls back to 25% of total, called out in the log | `test_pressure_zone_from_zoneinfo`, `test_pressure_zone_fallback_is_logged`, `test_pressure_zone_override_asserted` |
| FLOW_HOST_POOL_MIXED_TERMS | SPEC.md §Host pool |  | `host_pool = min(sys_free, cgroup_free)` with every override arm (`system_ram`, `host_pool` abs/frac) honored | `test_host_pool_mixed_terms`, `test_host_pool_overrides_arm` |
| FLOW_SERVICE_CGROUP_CAPS_HOST_POOL | SPEC.md §Host pool |  | Service cgroup caps the pool; no llama-swap cgroup skips the term with a warning | `test_host_pool_mixed_terms`, `test_cgroup_missing_service_skips_term` |
| FLOW_CPU_SERVING_CHARGES_RAM_ONLY | SPEC.md §Host pool |  | A `device: cpu` serving charges `ram` only, never VRAM; its host quad is measured under `allow_cpu` | `test_capacity_fields_cpu_helper_charges_host_only`, `test_host_measurement_does_not_leak_into_vram_pricing`, `test_cpu_solve_measures_through_allow_cpu` |
| FLOW_CPU_SOLVES_INSIDE_RAM_POOL | SPEC.md §Host pool |  | A CPU model solves inside its `ram` allocation — declared parallel multiplies D and the KV pool, lowering the served context and able to drop the serving | `test_cpu_variant_refused_on_small_pool`, `test_cpu_parallel_charge_flips_the_served_context` |
| FLOW_NO_HOST_POOL_NO_GATE | SPEC.md §Host pool |  | No pool knowledge, no gate — a planner without a host pool never refuses on host grounds | `test_no_host_pool_never_gates` |
| FLOW_ENTRY_PACKING_METADATA | SPEC.md §Host pool |  | Every entry carries `metadata.packing`; `device: cpu` entries name device/ctx/parallel/ram and carry no `vram_mib` | `test_metadata_packing_cpu_entry`, `test_metadata_packing_gpu_entry` |
| FLOW_ROLE_FLOOR_AND_WEIGHTED_AUCTION | SPEC.md §Host pool |  | A role's floor is the maximum floor of its models; the auction splits each pool by weight, `fill` remainder, and `min`/`0` floors; each set is priced independently and the role takes the minimum offer | `test_role_floor_is_the_maximum_model_floor`, `test_auction_splits_by_weight`, `test_min_and_zero`, `test_fill_takes_the_remainder`, `test_two_fills_split_the_remainder`, `test_each_set_keeps_its_own_offer_and_the_role_takes_the_minimum` |
| FLOW_ROLE_DEVICE_PLACEMENT | SPEC.md §Host pool |  | `roles.<name>.device:` places every model of the role (vocabulary `auto`/`cpu`/GPU index); a sidecar `device:` wins | `test_role_device_places_every_model_of_the_role`, `test_role_device_does_not_override_a_sidecar`, `test_role_device_uses_the_sidecar_vocabulary` |
| FLOW_TTL_MOST_SPECIFIC_WINS | SPEC.md §Host pool |  | TTL resolves sidecar > task > role > top-level: `0` disables idle unload, the most specific declaration wins even when larger, and the top-level default is 3600 s | `test_sidecar_wins_over_task_and_role`, `test_task_wins_over_role_even_when_larger`, `test_role_wins_when_nothing_more_specific`, `test_zero_is_a_value_not_an_absence`, `test_device_entry_with_nothing_declared_inherits_the_top_level`, `test_role_ttl_reaches_a_helper_without_a_task_demand`, `test_cpu_chat_entry_inherits_the_global_ttl`, `test_gpu_entry_has_no_ttl` |

## keys: Alien keys

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_ROLE_KEY_AND_DEVICE_VOCABULARY | docs/profiles-authoring.md |  | `role:` is a valid sidecar key; `usage:` warns as alien (the warning points at `tasks:`), and `device:` is `auto`, `cpu`, or a non-negative GPU index | `test_role_is_a_valid_sidecar_key`, `test_usage_is_an_alien_sidecar_key`, `test_unknown_device_value_warns` |
| FLOW_UNKNOWN_PROFILES_KEY_HINT | docs/profiles-authoring.md |  | An unknown top-level profiles.yaml key warns with a near-miss hint instead of being ignored | `test_unknown_profiles_key_warns_with_a_hint` |
| FLOW_PROFILES_VALIDATION_NAMES_ERRORS | docs/profiles-authoring.md |  | `--check` validates profiles.yaml without discovery or a server and names every known error: unknown top-level and nested keys with a near-miss hint, required sections, retired keys, bad types, non-roles and a missing `when:` | `test_check_profiles_names_every_nested_error`, `test_check_profiles_accepts_the_example` |
| ARCH_ROLE_IS_OPERATOR_DATA | docs/profiles-authoring.md |  | A role is operator data: a label, the trees it owns, and an allocation policy. It gets its own capacity pool; models declare `role:` and tasks declare `device`/`max_context`. A role has no behaviour | `test_custom_role_is_data_and_gets_its_own_pool`, `test_custom_role_parse_reports_every_problem`, `test_custom_role_gets_its_own_size_one_pool`, `test_custom_role_entry_charges_its_own_pool`, `test_task_declares_device_and_max_context` |
| FLOW_POOL_SPARE_REDUCES_POOL | docs/profiles-authoring.md |  | `pools.<id>.spare` keeps that much memory out of the generated pool | `test_pools_ram_spare_shrinks_the_host_pool`, `test_default_pool_spare_reduces_the_emitted_pool` |
| FLOW_MATRIX_SETS_SELECT_ROUTER | docs/profiles-authoring.md |  | `matrix.sets` is a mapping of name to expression string; its presence selects the matrix router, its absence capacity; `routing` is retired | `test_check_profiles_validates_sets_and_retired_routing`, `test_matrix_sets_are_accepted_and_select_the_router`, `test_matrix_sets_expand_roles_to_entry_ids` |
| FLOW_SHARE_WEIGHTS_UNCAPPED | docs/profiles-authoring.md |  | A role's `share` is a relative request weight, uncapped and allowed to exceed 100; `fill` is its own kind, not a share; a malformed share is reported | `test_share_is_a_request_weight`, `test_share_values_are_uncapped`, `test_share_forms`, `test_bad_share_is_reported`, `test_fill_is_not_a_role_key` |

## endpoints: Roles (docs/architecture.md §Models, tasks, engines and endpoints)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| ARCH_ROLE_REGISTRY_CLOSED_ENDPOINTS | docs/architecture.md §Models, tasks, engines and endpoints |  | The role registry is one table; every engine endpoint is closed and at least one engine serves it (no orphan endpoint) | `test_role_registry_derives_its_sets`, `test_every_engine_endpoint_is_closed_and_served`, `test_infer_backend_gguf_image_goes_to_sd_server` |

## Selection: Engine declaration (SPEC.md §Backend Selection)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| ARCH_ENGINES_VOCABULARY_AND_RESOLUTION | SPEC.md §Backend Selection |  | A sidecar's `engines:` list is the compatibility claim: bare engine names in preference order, resolved to the first one that is enabled, available, can load the format and serves the task's endpoint; `engines:` wins over `backend:`, nothing resolvable refuses by name, and an absent key keeps inference | `test_engines_vocabulary_is_bare_engine_names`, `test_engines_resolution_honours_declared_order`, `test_engines_resolution_picks_the_transport`, `test_engines_refusal_names_every_engine`, `test_engines_finalize_sets_the_backend`, `test_engines_finalize_refuses_by_name`, `test_engines_wins_over_the_alien_backend_key`, `test_engines_unknown_name_warns_with_a_hint` |

| ARCH_AUTHORED_SIDECAR_DECLARES_ENGINES | SPEC.md §Backend Selection |  | An authored sidecar must declare `engines:` (missing refuses, naming the sidecar); `backend:` warns as an alien key and never selects an engine; a model with no authored sidecar keeps inference | `test_sidecar_without_engines_is_refused`, `test_orphan_without_engines_still_infers`, `test_engines_wins_over_the_alien_backend_key`, `test_apply_overrides_backend_is_alien` |

## matrix: Endpoint registry (SPEC.md §Backend support matrix)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| ARCH_ENDPOINT_REGISTRY_SINGLE_OWNER | SPEC.md §Backend Selection |  | One registry owns the closed endpoint set, the task→endpoint map and the engine→endpoints table; engines read their list from it, a bad sidecar value is reported, and the docs that state endpoints are checked against the table | `test_registry_invariants_hold`, `test_registry_engine_table_matches_backends`, `test_registry_docs_agree`, `test_registry_engines_value_shape` |

## SPEC.md: Task catalogue (SPEC.md §Tasks)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| ARCH_TASK_CATALOGUE_ONLY_VOCABULARY | SPEC.md §Tasks |  | The catalogue is the only task vocabulary: `tasks:` ids come from it, a task's `role:` is retired (the model declares its role), and an `audio_cpp.task` cannot contradict the model's task | `test_task_ids_resolve_to_declared_demands`, `test_resolve_tasks_ignores_unblessed_tag_with_warning`, `test_usage_is_an_alien_sidecar_key`, `test_audio_cpp_task_must_match_the_model_task` |

## §Tasks: Declared task vocabulary (SPEC.md §Tasks)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| ARCH_TASK_ID_IS_DECLARED_DATA | SPEC.md §Tasks |  | A task id is declared data: an arbitrary id declared in `profiles.yaml tasks:` serves, and the same id undeclared is not a task and produces no task entry | `test_a_declared_task_id_is_arbitrary`, `test_an_undeclared_task_id_fails` |

## §VRAM: Per-category context cap (SPEC.md §VRAM Allocation)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|

## routing: Capacity routing (SPEC.md §Capacity routing)

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| FLOW_EMITTED_POOLS_ARE_AVAILABLE | SPEC.md §Capacity routing |  | The emitted pools are the packer's available VRAM (`default`), the detected host pool (`ram`), and one size-1 pool per scheduling role | `test_capacity_pools_are_gpu_budget_host_pool_and_role_singletons` |
| FLOW_ENTRY_POOL_CHARGES_WITH_MARGIN | SPEC.md §Capacity routing |  | Every entry declares the pools it charges, carrying the solve's measurement margin; an unestimated serving is priced from its file size | `test_capacity_fields_charge_gpu_ram_and_role`, `test_capacity_unestimated_serving_uses_the_file_size_estimate` |
| FLOW_CPU_ENTRY_CHARGES_RAM_ONLY | SPEC.md §Capacity routing |  | A `device: cpu` serving charges `ram` only, never a GPU pool | `test_capacity_fields_cpu_helper_charges_host_only` |
| FLOW_EVICT_COST_RELOAD_AND_PREFILL | SPEC.md §Capacity routing |  | `evict_cost` prices reload time plus lost prefill for chat only; a sidecar `pp_tps:` overrides the fleet rate | `test_capacity_evict_cost_ignores_prefill_for_stateless_roles`, `test_capacity_evict_cost_uses_sidecar_prompt_rate` |

## rules: 0.5.0 rules

| ID | Owner | Satisfies | Requirement | Tests |
|---|---|---|---|---|
| DEPLOY_UPDATE_ALL_ENGINES | docs/install.md |  | A bare `update` fetches every engine and reports each failure with its reason | `test_bare_run_plans_every_engine`, `test_a_failed_target_is_reported_with_its_reason` |
| DEPLOY_CONFIG_NAMES_STABLE_LINK | docs/install.md |  | The emitted config names the stable `llama-server` link, not a versioned build directory | `test_llama_server_config_names_the_stable_link` |
| DEPLOY_DANGLING_LINK_REFUSED | docs/install.md |  | A named stable link whose target is missing is refused, not emitted as a broken command | `test_llama_server_refuses_a_dangling_named_link` |
| FLOW_FILL_CLAIMS_RESIDUAL | docs/allocation.md §The auction |  | `fill` takes the unclaimed points and any surplus other roles leave; mixing it with raw weights warns | `test_fill_is_the_last_acceptor_of_unclaimed_memory`, `test_fill_mixed_with_a_raw_weight_warns` |
| FLOW_SHAPE_IGNORES_LOGGING_FLAGS | SPEC.md §Measurement via `llama-fit-params` |  | Logging flags are stripped from the shape stamp so verbose server logs do not force a re-measure | `test_shape_key_strips_only_known_logging_flags` |
| FLOW_DSPARK_SURVIVES_MULTI_SLOT | SPEC.md §Single-sequence draft engines |  | DFlash/DSpark drafts are emitted at any slot count after concurrent-request verification | `test_llama_server_single_slot_draft_engine_survives_multi_slot` |
| ARCH_MMPROJ_CHECK_IGNORES_ROLE_NAMES | docs/architecture.md §_filter_supported |  | The mmproj capability cross-check reads declared capabilities, never operator-defined role names | `test_mmproj_capability_check_is_role_agnostic` |
| DEPLOY_FDINFO_ATTRIBUTION_REPORTS_SCOPE | docs/memory-and-eviction.md §Live VRAM attribution |  | fdinfo reports per-process VRAM with an attribution scope; empty attribution is flagged, not read as an idle GPU | `test_attribution_reports_incomplete_when_gpu_is_busy_but_unreadable` |
