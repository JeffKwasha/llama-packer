"""Auto-parallel: value-function (ctx, slots) solve, floor cascade, knobs."""

from __future__ import annotations

from types import SimpleNamespace

from conftest import entry_for, only_entry
from llama_packer.profiles import Profiles
from llama_packer.consts import _MIN_AGENTIC_CTX
from llama_packer.writer import (
    MatrixKnobs,
    Planner,
    emit_config,
    parallel_value,
    resolve_min_ctx,
)

TVARS = {"llama_bin": "/opt/llama-server"}


def _profiles_no_pin():
    return Profiles({"defaults": {"cache_type": "q8_0"},
                     "profiles": {"default": {}}})


def _scripted_by_parallel(model, by_parallel):
    """Fake solve_context: max affordable ctx keyed on parallel, minus spare.

    The spare term proves ledger reserves actually reach the budget: every
    MB of spare costs 2 tokens of context in the fake.
    """
    def fake(vram_total_mb, *, server_bin=None, parallel=1, spare_mb=0,
             include_mmproj=True, reserve_mib=0, cache_type="q8_0",
             design_ctx=None, **kw):
        return max(0, by_parallel.get(parallel, 0) - spare_mb * 2)
    model.vram.solve_context = fake
    for flag in (True, False):
        view = model.view_for(flag)
        if view is not model:
            view.vram.solve_context = fake


def _view(stem="m", **fm):
    return SimpleNamespace(stem=stem, frontmatter=dict(fm),
                           capabilities=list(fm.get("capabilities", [])),
                           design_context=fm.get("design_context", 262144))


def test_value_two_slots_beat_one_stretched():  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    assert (parallel_value(131072, 131072, 2, 0.75)
            > parallel_value(262144, 131072, 1, 0.75))


def test_value_bump_happens_on_less_than_half_cut():  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    assert (parallel_value(131072, 131072, 2, 0.75)
            > parallel_value(204800, 131072, 1, 0.75))


def test_value_big_stretch_beats_slots():  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    assert (parallel_value(524288, 131072, 1, 0.75)
            > parallel_value(131072, 131072, 2, 0.75))


def test_floor_explicit_min_context_wins():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(min_context=65536, context_length=262144)
    assert resolve_min_ctx(v, pin_ctx=262144) == 65536


def test_floor_pin_is_its_own_floor():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(context_length=200000)
    assert resolve_min_ctx(v, pin_ctx=200000) == 200000


def test_floor_pin_below_explicit_warns_and_honours_pin(caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(min_context=131072)
    assert resolve_min_ctx(v, pin_ctx=65536) == 131072
    assert any("floor unmet" in r.message for r in caplog.records)


def test_floor_tools_get_agentic_floor():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(capabilities=["tools"])
    assert resolve_min_ctx(v, tools_min_ctx=131072) == 131072


def test_floor_non_tools_get_half_max():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view()
    assert resolve_min_ctx(v) == 131072


def test_floor_explicit_cli_flag_overrides_defaults():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(capabilities=["tools"])
    assert resolve_min_ctx(v, fallback_min_ctx=65536,
                           fallback_explicit=True) == 65536
    v2 = _view()
    assert resolve_min_ctx(v2, fallback_min_ctx=65536,
                           fallback_explicit=True) == 65536


def test_floor_explicit_cli_flag_never_beats_sidecar_key():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(min_context=200000, capabilities=["tools"])
    assert resolve_min_ctx(v, fallback_min_ctx=65536,
                           fallback_explicit=True) == 200000


def test_floor_garbage_min_context_ignored(caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    v = _view(min_context="lots", capabilities=["tools"])
    assert resolve_min_ctx(v, tools_min_ctx=65536) == 65536
    assert any("not a positive integer" in r.message for r in caplog.records)


def test_knobs_auto_parallel_defaults_on():  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    k = MatrixKnobs.from_cfg({})
    assert k.auto_parallel is True
    assert k.auto_parallel_max == 8
    assert k.parallel_power == 0.75


def test_knobs_auto_parallel_disable():  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    assert MatrixKnobs.from_cfg({"auto_parallel": False}).auto_parallel is False
    assert MatrixKnobs.from_cfg({"auto_parallel": "off"}).auto_parallel is False


def test_knobs_auto_parallel_parsing():  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    assert MatrixKnobs.from_cfg({"auto_parallel": True}).auto_parallel is True
    assert MatrixKnobs.from_cfg({"auto_parallel": "yes"}).auto_parallel is True
    assert MatrixKnobs.from_cfg({"auto_parallel": "off"}).auto_parallel is False
    assert MatrixKnobs.from_cfg({"auto_parallel_max": 4}).auto_parallel_max == 4
    assert MatrixKnobs.from_cfg({"parallel_power": 1.0}).parallel_power == 1.0


def test_knobs_auto_parallel_garbage_warns_and_defaults(caplog):  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    k = MatrixKnobs.from_cfg({"auto_parallel": "maybe",
                              "auto_parallel_max": 0,
                              "parallel_power": -1.0})
    assert k.auto_parallel is False
    assert k.auto_parallel_max == 8
    assert k.parallel_power == 0.75
    assert len([r for r in caplog.records if "matrix:" in r.message]) == 3


def _planner(model, matrix_extra=None):
    cfg = {"auto_parallel": True}
    cfg.update(matrix_extra or {})
    return Planner([model], _profiles_no_pin(), fit_bin="unused",
                   vram_total=48 * 1024, matrix_cfg=cfg)


def test_plan_picks_two_slots_over_stretch(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=8192)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 16384, 4: 8192})
    variants = _planner(m).plan()["ap"]
    assert len(variants) == 1
    assert variants[0].parallel == 2
    assert variants[0].ctx_size == 32768


def test_plan_stretch_wins_when_second_slot_too_thin(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=8192)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 8192})
    variants = _planner(m).plan()["ap"]
    assert variants[0].parallel == 1
    assert variants[0].ctx_size == 32768


def test_task_parallel_power_overrides_the_matrix_knob(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat",
                   tasks=["coding", "describe"])
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 16384, 3: 8192})
    profiles = Profiles({
        "defaults": {"cache_type": "q8_0"},
        "profiles": {"default": {}},
        "tasks": {
            "coding": {"endpoint": "openai.chat.completions", "role": "chat",
                       "min_context": 8192, "parallel_power": 0.1},
            "describe": {"endpoint": "openai.chat.completions", "role": "chat",
                         "min_context": 8192, "min_parallel": 2,
                         "parallel_power": 2.0},
        },
    })
    variants = Planner([m], profiles, fit_bin="unused",
                       vram_total=48 * 1024,
                       matrix_cfg={"auto_parallel": True}).plan()["ap"]
    by_task = {v.category.id: v for v in variants if v.category and v.category.id}
    assert (by_task["coding"].parallel, by_task["coding"].ctx_size) == (1, 32768)
    assert by_task["describe"].parallel >= 2
    assert by_task["describe"].ctx_size < by_task["coding"].ctx_size


def test_plan_pinned_ctx_searches_slots_only(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat")
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 16384})
    variants = _planner(m).plan()["ap"]
    assert variants[0].parallel == 2
    assert variants[0].ctx_size == 32768


def test_design_max_is_a_ceiling_not_a_floor(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    m = make_model("ap", backend="llama-server", role="chat")
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 16384, 4: 8192})
    variants = _planner(m).plan()["ap"]
    assert variants[0].parallel == 2, "ties must go to more slots"
    assert variants[0].ctx_size == 32768, "while holding the design cap"


def test_explicit_max_context_still_pins_and_floors(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    m = make_model("ap", backend="llama-server", role="chat")
    _scripted_by_parallel(m, {1: 32768, 2: 16384})
    planner = _planner(m)
    planner.max_context = 32768
    variants = planner.plan()["ap"]
    assert variants[0].parallel == 1
    assert variants[0].ctx_size == 32768


def test_plan_floor_unreachable_emits_nothing(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=999999)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768})
    assert "ap" not in _planner(m).plan()


def test_plan_floor_unreachable_solves_once(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=999999)
    del m.frontmatter["context_length"]
    calls: list[int] = []

    def fake(vram_total_mb, *, parallel=1, spare_mb=0, **kw):
        calls.append(parallel)
        return 32768

    m.vram.solve_context = fake
    for flag in (True, False):
        view = m.view_for(flag)
        if view is not m:
            view.vram.solve_context = fake
    variants = _planner(m).plan()
    assert "ap" not in variants
    assert calls, "nothing was solved at all"


def test_plan_sidecar_parallel_pin_skips_solve(make_model):  # §SPEC_SPECIFICATION_METADATA_OPTIONS
    m = make_model("ap", backend="llama-server", role="chat", parallel=2)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 32768})
    variants = _planner(m).plan()["ap"]
    assert variants[0].parallel == 2


def test_plan_profile_parallel_pin_skips_solve(make_model):  # §SPEC_SPECIFICATION_METADATA_OPTIONS
    m = make_model("ap", backend="llama-server", role="chat")
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 32768})
    profiles = Profiles({"defaults": {"cache_type": "q8_0"},
                         "profiles": {"default": {"parallel": 3}}})
    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024,
                      matrix_cfg={"auto_parallel": True})
    variants = planner.plan()["ap"]
    assert variants[0].parallel == 3


def test_plan_auto_parallel_off_keeps_today(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=8192)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768})
    planner = Planner([m], _profiles_no_pin(), fit_bin="unused",
                      vram_total=48 * 1024,
                      matrix_cfg={"auto_parallel": False})
    variants = planner.plan()["ap"]
    assert variants[0].parallel == 1
    assert variants[0].ctx_size == 32768


def test_plan_non_chat_backend_untouched(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    from llama_packer import roles
    m = make_model("ap", role="embeddings")
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768})
    try:
        roles.configure({"roles": {"embeddings": {"share": "100%"}}})
        variants = _planner(m).plan()["ap"]
    finally:
        roles.configure(None)
    assert variants[0].parallel == 1


def test_emit_parallel_in_cmd_and_metadata(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CONTROLS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=8192)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768})
    profiles = _profiles_no_pin()
    variants = _planner(m).plan()["ap"]
    config = emit_config([m], {"ap": variants}, profiles, TVARS)
    entry = entry_for(config, "ap")
    assert "--parallel 2" in entry["cmd"]
    assert "parallel" not in entry["metadata"]
    assert entry["metadata"]["ctx_size"] == 32768


def test_emit_vllm_max_num_seqs(make_model):  # §VLLM_BACKEND_SHAPE
    m = make_model("ap", backend="vllm", hf_repo="org/model", role="chat",
                   min_context=8192)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 32768})
    profiles = _profiles_no_pin()
    variants = _planner(m).plan()["ap"]
    assert variants[0].parallel == 2
    config = emit_config([m], {"ap": variants}, profiles, TVARS)
    assert "--max-num-seqs 2" in entry_for(config, "ap")["cmd"]


def test_agentic_floor_default_unchanged():  # §SPEC_SPECIFICATION_CONSTANTS
    assert _MIN_AGENTIC_CTX == 131072


def test_pools_cfg_parsing():  # §SPEC_SPECIFICATION_ALLOCATION_POOLS
    p = Profiles({"defaults": {}, "profiles": {},
                  "pools": {"gpu0": {"spare": "2G"}}})
    spec = p.pools_cfg["default"]
    assert spec["spare"] == "2G"
    assert "vram" not in spec
    assert Profiles({"defaults": {}}).pools_cfg == {}


def test_pools_cfg_garbage_tolerated(caplog):  # §SPEC_SPECIFICATION_ALLOCATION_POOLS
    p = Profiles({"defaults": {}, "profiles": {},
                  "pools": {"gpu0": "huge", "gpu1": {"spare": "1G"}}})
    assert p.pools_cfg == {"gpu1": {"spare": "1G"}}
    assert Profiles({"pools": ["x"]}).pools_cfg == {}


def test_ledger_spare_override_and_device_pools():  # §SPEC_SPECIFICATION_ALLOCATION_POOLS
    from llama_packer.writer import PoolLedger
    pools = {"gpu1": {"spare": "2G"}}
    ledger = PoolLedger(96 * 1024, pools)
    assert ledger.spare_for("gpu1", 512) == 2048
    assert ledger.spare_for("default", 512) == 512
    assert ledger.pool_id_for(SimpleNamespace(frontmatter={})) == "default"
    assert ledger.pool_id_for(
        SimpleNamespace(frontmatter={"device": 1})) == "gpu1"


def _planner_with_pools(model, pools):
    profiles = Profiles({"defaults": {"cache_type": "q8_0"},
                         "profiles": {"default": {}},
                         "pools": pools})
    return Planner([model], profiles, fit_bin="unused",
                   vram_total=48 * 1024,
                   matrix_cfg={"auto_parallel": True})


def test_default_pool_spare_reduces_the_emitted_pool(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_POOLS
    from llama_packer.writer import Planner

    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=4096)
    bare = Planner([m], Profiles({"defaults": {}}), fit_bin="unused",
                   vram_total=48 * 1024).capacity_pools["default"]
    held = Planner([m], Profiles({"pools": {"default": {"spare": "4G"}}}),
                   fit_bin="unused", vram_total=48 * 1024
                   ).capacity_pools["default"]
    assert bare - held == 4096


def test_plan_pools_spare_override_applies(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_POOLS
    m = make_model("ap", backend="llama-server", role="chat",
                   min_context=4096)
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 40000, 2: 0})
    v = _planner_with_pools(m, {"default": {"spare": "4G"}}).plan()["ap"][0]
    assert v.ctx_size == 40000 - 4096 * 2


def test_serving_pin_rejects_non_positive():  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    p = Planner.__new__(Planner)
    p.max_context = None
    assert p._serving_pin(_view(context_length=0)) is None
    assert p._serving_pin(_view(context_length=-4096)) is None
    p.max_context = 0
    assert p._serving_pin(_view()) is None


def test_serving_pin_ignores_the_design_max():  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    p = Planner.__new__(Planner)
    p.max_context = 0
    assert p._serving_pin(_view(context_length=8192)) is None
    p.max_context = 8192
    assert p._serving_pin(_view(context_length=4096)) == 8192


def test_category_floor_beats_the_tools_heuristic():  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    view = _view(capabilities=["tools", "image"])
    assert resolve_min_ctx(view) == 131072
    assert resolve_min_ctx(view, category_floor=81920) == 81920


def test_category_floor_never_overrides_the_operator():  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    view = _view(capabilities=["tools"], min_context=200000)
    assert resolve_min_ctx(view, category_floor=81920) == 200000
    pinned = _view(capabilities=["tools"])
    assert resolve_min_ctx(pinned, pin_ctx=131072,
                           category_floor=81920) == 131072


def test_multi_category_takes_the_heaviest():  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    view = _view(capabilities=["tools"])
    assert resolve_min_ctx(view, category_floor=133120) == 133120


def test_cpu_served_chat_prices_slots_in_its_host_allocation(make_model):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # context and parallel inside its role's allocation in its pool.
    from llama_packer.profiles import Profiles as _P
    model = make_model("cpu-chat", role="chat", device="cpu",
                       context_length=262144, tasks=["chat"])
    _scripted_by_parallel(model, {1: 131072, 2: 65536})
    planner = Planner([model],
                      _P({"defaults": {"cache_type": "q8_0"},
                          "profiles": {"default": {}},
                          "tasks": {"chat": {
                              "endpoint": "openai.chat.completions",
                              "min_context": 65536, "min_parallel": 1}}}),
                      fit_bin="unused", vram_total=64 * 1024,
                      host_pool_mb=64 * 1024)
    assert planner.plan()["cpu-chat"][0].parallel == 2


def test_pinned_parallel_below_min_parallel_emits_nothing(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    # A sidecar/profile parallel: is a pin. If it is below a task's
    # min_parallel, the task cannot be served to its floor; no entry.
    m = make_model("ap", backend="llama-server", role="chat",
                   parallel=1, tasks=["chat"])
    del m.frontmatter["context_length"]
    _scripted_by_parallel(m, {1: 32768, 2: 16384})
    profiles = Profiles({
        "defaults": {"cache_type": "q8_0"},
        "profiles": {"default": {}},
        "tasks": {
            "chat": {"endpoint": "openai.chat.completions", "role": "chat",
                     "min_context": 8192, "min_parallel": 2},
        },
    })
    plan = Planner([m], profiles, fit_bin="unused",
                   vram_total=48 * 1024).plan()
    assert all(v.category.id != "chat" for v in plan.get("ap", []))
