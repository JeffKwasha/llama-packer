"""Capacity routing: pools, per-entry capacities, and derived eviction cost."""

from __future__ import annotations

from types import SimpleNamespace

from llama_packer.profiles import Profiles
from llama_packer.writer import Planner, _capacity_fields


def _model(**kw):
    from conftest import fake_tasks
    base = dict(on_cpu=False, size_mb=20000, role="chat",
                sidecar_keys=frozenset(), frontmatter={})
    base.update(kw)
    m = SimpleNamespace(**base)
    m.tasks_resolved = fake_tasks({"role": m.role})
    m.serves_endpoint = lambda ep: any(t.endpoint == ep
                                       for t in m.tasks_resolved)
    return m


def _variant(**kw):
    base = dict(mem_vram_mib=27000.0, mem_ram_mib=1300.0,
                ctx_size=200000, parallel=1,
                task_demands=(SimpleNamespace(role="chat"),))
    base.update(kw)
    return SimpleNamespace(**base)


def test_capacity_pools_are_gpu_budget_host_pool_and_role_singletons():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    # available GPU budget, the detected host pool, and one size-1 pool per
    # scheduling role.
    p = Planner([], Profiles({}), "fit", 32768, other_use_mib=4096,
                host_pool_mb=50000)
    assert p.capacity_pools["default"] == 32768 - 4352
    assert p.capacity_pools["ram"] == 50000
    for role in ("chat", "embeddings", "rerank", "image", "s2t", "t2s"):
        assert p.capacity_pools[role] == 1


def test_pools_ram_spare_shrinks_the_host_pool():  # §PROFILES_AUTHORING_PROFILES_YAML
    p = Planner([], Profiles({"pools": {"ram": {"spare": "2G"}}}), "fit",
                32768, other_use_mib=4096, host_pool_mb=50000)
    assert p.capacity_pools["ram"] == 50000 - 2048
    assert p.host_pool_mb == 50000 - 2048


def test_custom_role_gets_its_own_size_one_pool():  # §PROFILES_AUTHORING_PROFILES_YAML
    from llama_packer import roles

    try:
        roles.configure({"roles": {"cat": {"kind": "chat"},
                                   "dog": {"kind": "rerank"}}})
        p = Planner([], Profiles({}), "fit", 32768, other_use_mib=4096,
                    host_pool_mb=50000)
        assert p.capacity_pools["cat"] == 1
        assert p.capacity_pools["dog"] == 1
    finally:
        roles.configure(None)


def test_custom_role_entry_charges_its_own_pool():  # §PROFILES_AUTHORING_PROFILES_YAML
    caps = _capacity_fields(
        _model(role="cat"),
        _variant(task_demands=(SimpleNamespace(role="cat"),)),
        {"default": 30000, "ram": 50000, "cat": 1},
        100, 1000)
    assert caps["capacities"]["cat"] == 1


def test_capacity_fields_charge_gpu_ram_and_role():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    # it consumes; chat entries also take their role's singleton slot.
    caps = _capacity_fields(_model(), _variant(), {"default": 30000,
                                                   "ram": 50000, "chat": 1},
                            100, 1000)
    assert caps["capacities"] == {"default": 27000, "ram": 1300, "chat": 1}
    assert caps["evict_cost"] == 400  # 200 s load + 200 s prefill


def test_capacity_fields_cpu_helper_charges_host_only():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # the host pool, never a GPU pool.
    caps = _capacity_fields(
        _model(on_cpu=True, size_mb=700, role="embeddings"),
        _variant(mem_vram_mib=None, mem_ram_mib=1200, ctx_size=4096,
                 task_demands=(SimpleNamespace(role="embeddings"),)),
        {"default": 30000, "ram": 50000, "embeddings": 1},
        100, 1000)
    assert caps["capacities"] == {"ram": 1200, "embeddings": 1}
    assert caps["evict_cost"] == 7


def test_capacity_evict_cost_ignores_prefill_for_stateless_roles():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    # pays the lost-prefill term; helpers pay reload time.
    caps = _capacity_fields(
        _model(role="rerank", size_mb=4000),
        _variant(task_demands=(SimpleNamespace(role="rerank"),), ctx_size=4096),
        {"default": 30000, "rerank": 1}, 100, 1000)
    assert caps["evict_cost"] == 40


def test_capacity_evict_cost_uses_sidecar_prompt_rate():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    # fleet default when pricing lost prefill.
    caps = _capacity_fields(
        _model(size_mb=20000, frontmatter={"pp_tps": 3000},
               sidecar_keys=frozenset({"pp_tps"})),
        _variant(ctx_size=200000, parallel=1),
        {"default": 30000, "chat": 1}, 100, 1000)
    assert caps["evict_cost"] == 267  # 200 s load + 67 s prefill


def test_capacity_unestimated_serving_uses_the_file_size_estimate():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    # flagged, never the whole pool.
    caps = _capacity_fields(
        _model(size_mb=20000),
        _variant(mem_vram_mib=None),
        {"default": 30000, "chat": 1}, 100, 1000)
    assert caps["capacities"]["default"] == 20000 + 128


def test_capacity_unmeasured_cpu_charges_ram():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    caps = _capacity_fields(
        _model(size_mb=20000, on_cpu=True),
        _variant(mem_vram_mib=None, mem_ram_mib=None),
        {"ram": 30000, "chat": 1}, 100, 1000)
    assert caps["capacities"]["ram"] == 20000 + 128


def test_capacity_fields_add_a_fixed_mib_not_a_fraction():  # §SPEC_SPECIFICATION_ALLOCATION_ROUTING
    p = Planner([], Profiles({}), "fit", 30064 + 1693,
                other_use_mib=1437, other_use_source="measured")
    assert p.capacity_pools["default"] == 30064
    caps = _capacity_fields(
        _model(), _variant(mem_vram_mib=28987.0, mem_ram_mib=0.0),
        {"default": p.capacity_pools["default"], "chat": 1}, 100, 1000)
    assert caps["capacities"]["default"] == 28987


def test_reserve_is_not_shrunk_to_fit_a_small_card():  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    assert Planner([], Profiles({}), "fit", 32768).reserve_mib == 1088
    p = Planner([], Profiles({}), "fit", 1024, other_use_mib=400)
    assert p.capacity_pools["default"] == 1024 - 656
    p2 = Planner([], Profiles({}), "fit", 1024)
    assert "default" not in p2.capacity_pools


def test_planner_spare_string_with_a_unit_is_mib():  # §SPEC_SPECIFICATION_ALLOCATION
    p = Planner([], Profiles({}), "fit", 24576, spare="64m")
    assert p.capacity_pools["default"] == 24576 - 1088 - 64


def test_planner_normalizes_an_internal_int_spare():  # §SPEC_SPECIFICATION_ALLOCATION
    p = Planner([], Profiles({}), "fit", 24576, spare=64)
    assert p.spare == "64m"
