"""The role registry: operator data, not hardcoded names."""

from __future__ import annotations

from llama_packer import roles
from llama_packer.backends import BACKENDS
from llama_packer.roles import Share


def test_share_is_a_request_weight():  # §PROFILES_AUTHORING_PROFILES_YAML
    # weight, a percentage is a claim, and fill carries no baked-in weight.
    table, problems = roles.parse_roles({"roles": {
        "chat": {"share": "fill"},
        "dog": {"share": "40%"},
        "cat": {"share": 0.2},
    }})
    assert problems == []
    assert table["dog"].share == Share("percent", 40.0)
    assert table["cat"].share == Share("weight", 0.2)
    assert table["chat"].share == Share("fill", 0.0)


def test_share_values_are_uncapped():  # §PROFILES_AUTHORING_PROFILES_YAML
    # and may exceed 100; only percentage claims are checked.
    table, problems = roles.parse_roles({"roles": {
        "a": {"share": 80},
        "b": {"share": 40},
        "c": {"share": "123"},
        "d": {"share": "min"},
        "e": {"share": 0},
    }})
    assert problems == []
    assert table["a"].share == Share("weight", 80.0)
    assert table["c"].share == Share("weight", 123.0)
    assert table["d"].share == Share("min", 0.0)
    assert table["e"].share == Share("zero", 0.0)


def test_percentage_claims_above_one_hundred_warn():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    # in a 100-point space; claims that cannot all be met are warned about.
    _table, problems = roles.parse_roles({"roles": {
        "a": {"share": "80%"},
        "b": {"share": "40%"},
    }})
    assert len(problems) == 1
    assert "120" in problems[0]
    assert "cannot" in problems[0]


def test_bad_share_is_reported():  # §PROFILES_AUTHORING_PROFILES_YAML
    _table, problems = roles.parse_roles({"roles": {
        "a": {"share": "banana"},
        "b": {"share": -1},
    }})
    assert sum("is not a weight" in p for p in problems) == 2


def test_role_registry_derives_its_sets():  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    assert roles.names() == ("chat", "embeddings", "rerank",
                             "image", "s2t", "t2s")
    assert all(r.device is None for r in roles.ROLES.values())
    assert roles.get("embedder") is None


def test_custom_role_is_data_and_gets_its_own_pool():  # §PROFILES_AUTHORING_PROFILES_YAML
    try:
        roles.configure({"roles": {
            "cat": {},
            "dog": {"device": 1},
            "hamster": {"device": "cpu"},
        }})
        assert roles.names() == ("cat", "dog", "hamster")
        assert roles.get("dog").device == 1
        assert roles.get("hamster").device == "cpu"
    finally:
        roles.configure(None)


def test_dir_is_one_path_or_a_list_and_is_normalised():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    table, problems = roles.parse_roles({"roles": {
        "chat": {"dir": ["./chat/", "T2T"]},
        "pics": {"dir": "img"},
    }})
    assert problems == []
    assert table["chat"].dir == ("chat", "t2t")
    assert table["pics"].dir == ("img",)


def test_overlapping_role_trees_are_rejected():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "chat"},
        "b": {"dir": "chat/qwen"},
    }})
    assert any("both own" in p for p in problems)
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "."},
        "b": {"dir": "chat"},
    }})
    assert any("both own" in p for p in problems)


def test_role_dir_rejects_paths_outside_the_models_root():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "/srv/models"},
        "b": {"dir": "../escape"},
    }})
    assert sum("must be relative" in p for p in problems) == 2


def test_custom_role_parse_reports_every_problem():  # §PROFILES_AUTHORING_PROFILES_YAML
    _roles, problems = roles.parse_roles({"roles": {
        "cat": {"kind": "unicorn", "weight": 0},
        "dog": {"unknown": 1},
    }})
    text = "\n".join(problems)
    assert "'kind' is retired" in text
    assert "'weight' is retired" in text
    assert "unknown key 'unknown'" in text


def test_every_engine_endpoint_is_closed_and_served():  # §ARCHITECTURE_ARCHITECTURE_ENDPOINTS
    from llama_packer import endpoints

    served = {e for b in BACKENDS.values() for e in b.endpoints}
    assert served <= endpoints.ENDPOINTS
    assert all(b.endpoints for b in BACKENDS.values())


def test_ctx_cap_is_retired():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "x", "ctx_cap": 8192}}})
    assert any("'ctx_cap' is retired" in p for p in problems)


def test_persistent_is_retired():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "x", "persistent": True}}})
    assert any("'persistent' is retired" in p for p in problems)


def test_role_device_uses_the_sidecar_vocabulary():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # sidecar; there is no gpu/any spelling.
    table, problems = roles.parse_roles({"roles": {
        "a": {"dir": "x", "device": "cpu"},
        "b": {"dir": "y", "device": 1},
        "c": {"dir": "z", "device": "1"},
        "d": {"dir": "w", "device": "gpu"},
        "e": {"dir": "v", "device": "any"},
    }})
    assert table["a"].device == "cpu"
    assert table["b"].device == 1
    assert table["c"].device == 1
    assert table["d"].device is None and table["e"].device is None
    assert sum("neither 'cpu' nor a GPU index" in p for p in problems) == 2


def test_reserved_pool_names_are_rejected():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    # A role pool is named after the role; ram/default/gpuN are pool ids.
    _table, problems = roles.parse_roles({"roles": {
        "ram": {"dir": "a"}, "default": {"dir": "b"}, "gpu0": {"dir": "c"}}})
    assert sum("reserved pool name" in p for p in problems) == 3


def test_one_role_may_list_overlapping_trees():  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_ROLES
    # A role listing x and x/y is redundant, not two roles owning a tree.
    _table, problems = roles.parse_roles({"roles": {
        "a": {"dir": ["x", "x/y"]}}})
    assert problems == []


def test_share_forms():  # §PROFILES_AUTHORING_PROFILES_YAML
    # `fill` is 100, `min` is 0 with no accept, and `0` accepts leftovers.
    def share(value):
        table, problems = roles.parse_roles(
            {"roles": {"a": {"share": value}}})
        assert problems == []
        return table["a"].share

    assert share("40%") == Share("percent", 40.0)
    assert share(40) == Share("weight", 40.0)
    assert share(0.4) == Share("weight", 0.4)
    assert share("fill") == Share("fill", 0.0)
    assert share("min") == Share("min", 0.0)
    assert share(0) == Share("zero", 0.0)


def test_fill_is_not_a_role_key():  # §PROFILES_AUTHORING_PROFILES_YAML
    # request; there is no fill or per-role count key.
    _table, problems = roles.parse_roles({"roles": {
        "a": {"fill": True},
    }})
    text = "\n".join(problems)
    assert "unknown key 'fill'" in text
