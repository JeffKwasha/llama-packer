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
