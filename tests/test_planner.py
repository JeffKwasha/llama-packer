"""Planner / Profiles / emit_config seams: vision variants, grouping, clamps."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from llama_packer.profiles import Profiles
from conftest import fake_tasks, only_entry, tasks_section
from llama_packer.writer import MatrixKnobs, Planner, emit_config

TVARS = {"llama_bin": "/opt/llama-server"}


@pytest.fixture
def profiles():
    return Profiles({"defaults": {"cache_type": "q8_0", "parallel": 1},
                     "profiles": {"default": {}, "big": {"temperature": 0.9}}})


def _scripted_ctx(model, by_mmproj, quad=(100, 0.01, 10, 100)):
    """Replace solve_context with a fake keyed on include_mmproj.

    Companion-on variants carry their own VRAM budget (bound to the serving
    view), so the fake is installed on the base budget and every view.
    The affine quad is faked the same way: the planner reports per-variant
    memory tags from effective_static, which must never reach a subprocess
    in hermetic tests.
    """
    def fake(vram_total_mb, *, server_bin=None, parallel=1, spare_mb=0,
             include_mmproj=True, reserve_mib=0, cache_type="q8_0",
             design_ctx=None, **kw):
        return by_mmproj[bool(include_mmproj)]
    model.vram.solve_context = fake
    for flag in (True, False):
        view = model.view_for(flag)
        if view is not model:
            view.vram.solve_context = fake

    def fake_static(fit_bin, cache_type="q8_0", design_ctx=None,
                    include_mmproj=True, llama_args="", allow_cpu=False):
        return quad
    model.vram.effective_static = fake_static
    for flag in (True, False):
        view = model.view_for(flag)
        if view is not model:
            view.vram.effective_static = fake_static


def _vision_model(tmp_path, make_model, name):
    """Model with an mmproj companion; file must exist before construction."""
    (tmp_path / f"{name}-mmproj.gguf").write_bytes(b"x" * 3 * 1024 * 1024)
    return make_model(name, mmproj={"file": f"{name}-mmproj.gguf",
                                    "capabilities": ["image"]})


def _gated_ctx(model, by_mmproj):
    """solve_context fake keyed on include_mmproj: (ctx, over_reason, squeezed).

    Sets the gating flags on the budget that owns the call so plan()'s
    over-budget / squeeze checks see the per-view verdict.
    """
    def make_fake(vram_obj, flag):
        ctx, over, sq = by_mmproj[bool(flag)]

        def fake(*a, **k):
            vram_obj.over_budget_reason = over
            vram_obj.vram_squeezed = sq
            return ctx
        return fake

    def fake_static(*a, **k):
        return (100, 0.01, 10, 100)

    model.vram.solve_context = make_fake(model.vram, False)
    model.vram.effective_static = fake_static
    model.vram.fit_params_static = lambda *a, **k: SimpleNamespace(
        model_mib=100, kv_per_token_mib=0.01, slot_mib=10.0,
        compute_mib=100, source="fit-params")
    on = model.view_for(True)
    if on is not model:
        on.vram.solve_context = make_fake(on.vram, True)
        on.vram.effective_static = fake_static
        on.vram.fit_params_static = model.vram.fit_params_static
    else:
        # No separate companion-on view: one budget, key on the kwarg.
        text_ctx, text_over, text_sq = by_mmproj[False]
        vis_ctx, vis_over, vis_sq = by_mmproj[True]

        def combo(*a, include_mmproj=True, **k):
            if include_mmproj:
                model.vram.over_budget_reason = vis_over
                model.vram.vram_squeezed = vis_sq
                return vis_ctx
            model.vram.over_budget_reason = text_over
            model.vram.vram_squeezed = text_sq
            return text_ctx
        model.vram.solve_context = combo


def test_profiles_spare_precedence():  # §SPEC_SPECIFICATION_ALLOCATION
    p = Profiles({"defaults": {"spare": "2G"}, "profiles": {}})
    assert p.global_spare_mb(vram_total=48000) == 2048
    assert p.global_spare_mb("4G", vram_total=48000) == 2048  # defaults win
    q = Profiles({"profiles": {}})
    assert q.global_spare_mb("512m", vram_total=48000) == 512
    assert q.global_spare_mb() == 0
    assert p.spare_mb(preferred="1G", cli_override="4G", vram_total=48000) == 1024


def test_profiles_groups_fallback_when_nothing_matches(profiles, make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    m = make_model("m", allow_profiles="nomatch")
    groups = profiles.groups_for(m, vram_total=48000)
    # Single defaults-derived group; parallel_for(1)/cache_type_for(default)
    (key, group), = groups.items()
    assert key[:2] == (1, "q8_0")
    assert group == [("default", {"cache_type": "q8_0", "parallel": 1})]


def test_allow_profiles_bad_regex_names_the_sidecar(profiles, make_model,  # §DEVELOPMENT_CODEBASE_CLAIMS
                                                   caplog):
    """An invalid `allow_profiles` regex concerns one sidecar's declaration,
    so the warning leads with that sidecar's name."""
    import logging
    m = make_model("m", allow_profiles="(((")
    with caplog.at_level(logging.WARNING):
        profiles.groups_for(m, vram_total=48000)
    warned = [r.message for r in caplog.records
              if "allow_profiles" in r.message]
    assert warned, "expected the invalid regex to warn"
    assert all(r.startswith("m:") for r in warned), warned


def test_profiles_groups_by_cache_type(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    m = make_model("m")
    p = Profiles({"defaults": {"cache_type": "q8_0", "parallel": 1},
                  "profiles": {"a": {"cache_type": "f16"},
                               "b": {"cache_type": "q8_0"}}})
    groups = p.groups_for(m, vram_total=48000)
    assert len(groups) == 2
    names = [n for g in groups.values() for n, _ in g]
    assert sorted(names) == ["a", "b"]



def test_plan_unestimable_flag_on_companion_view(make_model, profiles, tmp_path):  # §SPEC_SPECIFICATION_METADATA
    """view_for() rebuilds VramBudget per view: a measurement failure
    flagged on the companion-on view's budget must still surface as
    estimate_error metadata — the re-check reads the solving budget."""
    m = _vision_model(tmp_path, make_model, "ue")
    _scripted_ctx(m, {True: 4096, False: 4096})
    on = m.view_for(True)
    on.vram.unestimated_reason = "VRAM measurement failed"
    variants = Planner([m], profiles, fit_bin="unused",
                       vram_total=48 * 1024).plan()["ue"]
    assert variants
    assert all(v.estimate_error == "VRAM measurement failed"
               for v in variants)


def test_profiles_rag_parallel_pinned_to_one(make_model, profiles, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT
    # serving, so an embeddings role's declared parallel: is ignored.
    """Embed/rerank serve single-slot: a declared parallel is ignored with
    a once-per-model note — their parallelism must never shrink the main
    chat context they serve."""
    emb = make_model("emb", role="embeddings", parallel=8)
    (key, _), = profiles.groups_for(emb, vram_total=48000).items()
    assert key[0] == 1
    assert any("single-slot" in r.message for r in caplog.records)
    # chat keeps its declared parallel
    chat = make_model("chat", parallel=8)
    (ckey, _), = profiles.groups_for(chat, vram_total=48000).items()
    assert ckey[0] == 8


def test_planner_below_min_keeps_vision_no_warning(make_model, profiles, tmp_path,  # §SPEC_SPECIFICATION_TIERS
                                                   caplog):
    # Small design ctx: below min-context with AND without vision — dropping
    # buys nothing, so vision is kept and only an info line is logged.
    m = _vision_model(tmp_path, make_model, "tiny")
    _scripted_ctx(m, {True: 32768, False: 32768})

    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024,
                      min_context=131072)
    variants = planner.plan()["tiny"]
    # Dropping the projection buys no context here, so there is no text
    # rung worth an entry: one vision entry, not two identical ones.
    assert len(variants) == 1
    assert variants[0].include_mmproj is True   # main entry keeps vision
    assert not [r for r in caplog.records
                if r.levelno >= logging.WARNING
                and "no matrix.sets" not in r.getMessage()]



def test_bounded_ctx_clamps_design_then_cli(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT
    m = make_model("m")  # sidecar context_length 32768
    m.vram.solve_context = lambda *a, **k: 999999
    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024,
                      max_context=16384, min_context=0)
    ctx = planner._bounded_ctx(m, parallel=1, cache_type="q8_0", spare_mb=0,
                               include_mmproj=True, context_length=m.design_context)
    assert ctx == 16384
    planner.max_context = None
    ctx = planner._bounded_ctx(m, parallel=1, cache_type="q8_0", spare_mb=0,
                               include_mmproj=True, context_length=m.design_context)
    assert ctx == 32768


FP_PARAMS = (1000.0, 0.5, 0.0, 100.0)




def test_matrix_knobs_defaults_and_overrides():  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    k = MatrixKnobs.from_cfg(None)
    assert (k.tools_min_ctx, k.auto_parallel_max, k.parallel_power) == (
        131072, 8, 0.75)
    k = MatrixKnobs.from_cfg({"tools_min_ctx": 32000})
    assert k.tools_min_ctx == 32000


def test_matrix_knobs_retired_context_knobs_warn(caplog):  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    with caplog.at_level(logging.WARNING):
        MatrixKnobs.from_cfg({"embed_context": 8192, "rerank_context": 16384})
    assert "embed_context is retired" in caplog.text
    assert "rerank_context is retired" in caplog.text


def test_matrix_knobs_vllm_auto_parallel():  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    k = MatrixKnobs.from_cfg({})
    assert k.auto_parallel_max == 8
    assert k.vllm_auto_parallel_max == 16
    k = MatrixKnobs.from_cfg({"vllm_auto_parallel_max": 32})
    assert k.vllm_auto_parallel_max == 32
    k = MatrixKnobs.from_cfg({"vllm_auto_parallel_max": 0})
    assert k.vllm_auto_parallel_max == 16


def test_plan_vllm_uncapped_parallel_zero(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT
    # sidecar parallel 0 on a vLLM model = uncapped: ctx solves single-seq
    # (vLLM validates one max-length seq at startup), and the variant emits
    # parallel 0 so --max-num-seqs is omitted.
    m = make_model("uv", backend="vllm", parallel=0)
    _fake_vram(m, (1000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024)
    variants = planner.plan()["uv"]
    assert variants[0].parallel == 0
    assert variants[0].ctx_size == 32768


def test_plan_llama_parallel_zero_warns_and_defaults(make_model, profiles,  # §SPEC_SPECIFICATION_MANAGEMENT
                                                     caplog):
    # parallel 0 is a vLLM-only convention; on llama.cpp it's invalid and
    # falls back to the fleet default with a warning.
    m = make_model("m0", parallel=0)
    _fake_vram(m, (1000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024)
    variants = planner.plan()["m0"]
    assert variants[0].parallel == 1
    assert any("parallel 0 is invalid" in r.message for r in caplog.records)




def test_plan_disables_over_budget_model(make_model, profiles, caplog):  # §SPEC_SPECIFICATION_ALLOCATION
    """Weights exceed the budget: the model cannot load at any context and
    must be skipped — skipped stems never reach entry_ids_by_stem, so
    matrix vars/sets auto-prune (emission happens before var construction)."""
    m = make_model("huge")
    _fake_vram(m, (50000, 0.5, 100))  # 50G weights on a 48G card
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024)
    plan = planner.plan()
    # No variant at all: the model reaches no rung, so the stem never lands
    # in plan and therefore never reaches entry_ids_by_stem -- sets and matrix
    # vars auto-prune. "Emitting what is possible is the goal", so a model
    # that cannot load is absent rather than emitted at a context it cannot
    # hold.
    assert plan.get("huge", []) == []
    assert any("huge" in r.message for r in caplog.records), [
        r.message for r in caplog.records]
    # And it vanishes from emission entirely.
    config = emit_config([m], plan, profiles, TVARS)
    assert config["models"] == {}


def test_rejected_slot_count_is_not_logged_as_a_failure(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT
    # A slot count that leaves too little KV is one rejected candidate; the
    # solver may still find a feasible one.  Only the caller reports a model
    # that serves nowhere.
    import logging
    m = make_model("big")
    _fake_vram(m, (20000, 0.5, 100))
    with caplog.at_level(logging.INFO, logger="llama_packer.vram"):
        ctx = m.vram.solve_context(24576, fit_bin="unused", parallel=4,
                              spare_mb=0, include_mmproj=True,
                              reserve_mib=0, cache_type="q8_0",
                              design_ctx=32768)
    assert ctx == 0
    hits = [r for r in caplog.records if "below the 4096 minimum" in r.message]
    assert hits and all(r.levelno < logging.WARNING for r in hits)


def test_plan_vram_note_with_spare(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """Squeezed below design ctx with --spare active → description note."""
    m = make_model("sq", context_length=32768)
    _fake_vram(m, (32000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare="2G")
    variants = planner.plan()["sq"]
    assert variants
    v = variants[0]
    assert v.vram_note is not None
    assert "over configured VRAM limits" in v.vram_note
    assert "re-run without" in v.vram_note
    assert v.vram_note != ""


def test_plan_no_vram_note_without_spare(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """Same squeeze with no spare/baseline → no note (normal operation
    must never carry over-budget noise)."""
    m = make_model("sq0", context_length=32768)
    _fake_vram(m, (32000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare=None)
    variants = planner.plan()["sq0"]
    assert variants
    assert variants[0].vram_note is None


def test_emit_config_vram_note_reaches_description(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """End-to-end: plan → emit → the note lands in the entry description
    after the mem tag."""
    m = make_model("sqd", context_length=32768, description="Squeezed model.")
    _fake_vram(m, (32000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare="2G")
    variants = planner.plan()["sqd"]
    config = emit_config([m], {"sqd": variants}, profiles, TVARS)
    desc = only_entry(config)["description"]
    assert "Squeezed model." in desc
    assert "[VRAM" in desc
    assert "over configured VRAM limits" in desc
    # The note trails the mem tag.
    assert desc.index("[VRAM") < desc.index("over configured VRAM limits")


def test_plan_no_vram_note_without_reservation(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """No spare and no explicit baseline: squeezed, but nothing declared."""
    m = make_model("b128", context_length=32768)
    _fake_vram(m, (32000, 0.5, 100))  # still squeezes below design
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare=None)
    variants = planner.plan()["b128"]
    assert variants
    assert variants[0].ctx_size < 32768   # genuinely squeezed
    assert variants[0].vram_note is None  # but no declared reservation


def test_plan_vram_note_with_baseline_above_floor(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """An explicit baseline is a real reservation, so squeeze notes fire
    even with no --spare."""
    m = make_model("b2g", context_length=32768)
    _fake_vram(m, (32000, 0.5, 100))
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare=None,
                      other_use_mib=2048)
    variants = planner.plan()["b2g"]
    assert variants
    assert variants[0].vram_note is not None
    assert "over configured VRAM limits" in variants[0].vram_note


def test_plan_no_vram_note_when_served_equals_design(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_NOTES
    """vram_squeezed can fire while the final clamp lands on the model's
    own context_length — equality must not produce a 'serving at N of N'
    note."""
    m = make_model("eq", context_length=32768)
    _fake_vram(m, (100, 0.01, 10))

    def fake(*a, **k):
        m.vram.over_budget_reason = None
        m.vram.vram_squeezed = True  # spurious: matrix target, not own design
        return 32768

    m.vram.solve_context = fake
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, spare="2G")
    variants = planner.plan()["eq"]
    assert variants
    assert variants[0].ctx_size == 32768
    assert variants[0].vram_note is None




def test_plan_vision_over_budget_falls_back_to_text(tmp_path, make_model,  # §SPEC_SPECIFICATION_TIERS
                                                    profiles, caplog):
    """Vision view cannot load, text-only can: serve text-only instead of
    disabling the whole model.  Drop-pass keeps vision (min-context floor
    equals the over-budget return), so the group solve is what falls back."""
    (tmp_path / "vf-mmproj.gguf").write_bytes(b"x" * 3 * 1024 * 1024)
    m = make_model("vf", mmproj={"file": "vf-mmproj.gguf",
                                 "capabilities": ["image"]},
                   context_length=262144)
    _gated_ctx(m, {
        True: (4096, "weights + compute need 40000 MiB, only 1000 budgeted",
               False),
        False: (131072, None, False),
    })
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, min_context=4096)
    with caplog.at_level(logging.INFO, logger="llama_packer.writer"):
        variants = planner.plan()["vf"]
    assert variants
    v = variants[0]
    assert v.include_mmproj is False
    assert v.ctx_size == 131072
    assert v.estimate_error is None
    assert any("fallback" in r.message and "budgeted" in r.message
               for r in caplog.records), [r.message for r in caplog.records]
    # There is no companion any more: the text-only rung *is* the entry.
    assert not any(r.levelno >= logging.WARNING
                   and r.message.startswith("vf: disabled")
                   for r in caplog.records)



def test_plan_vision_and_text_both_over_budget_disables(tmp_path, make_model,  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
                                                        profiles):
    """Fallback is not a free pass: if no rung can load, nothing is emitted.

    The mechanism moved from a fleet-wide over-budget gate to
    solve_rung returning None for every shed level, but the contract is
    unchanged: a model that cannot load at any rung produces no entry rather
    than an entry at a context it cannot hold.

    emits nothing.'
    """
    (tmp_path / "vb-mmproj.gguf").write_bytes(b"x" * 3 * 1024 * 1024)
    m = make_model("vb", mmproj={"file": "vb-mmproj.gguf",
                                 "capabilities": ["image"]},
                   context_length=262144)
    _gated_ctx(m, {True: (0, "weights need 40000 MiB", False),
                   False: (0, "weights still need 40000 MiB", False)})
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, min_context=4096)
    assert planner.plan().get("vb", []) == []


def test_auto_parallel_vllm_reaches_higher_cap(make_model, profiles):  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    # Same budget, same quads: the vLLM backend may use more slots than the
    # llama.cpp cap — continuous batching makes a slot cost KV only.
    # Pin-free profiles (no parallel in defaults) so auto-parallel runs;
    # an explicit sidecar min_context (cascade row 1) sets the floor so the
    # value function can actually reach both caps.
    # A declared category, so the entry runs the real slot solve
    # (parallel_power) rather than the null category's exponent-0 bias: this
    # test is about backend slot caps, not about the fallback's trade-off.
    no_pin = Profiles({"defaults": {"cache_type": "q8_0"},
                       "profiles": {"default": {}},
                       "tasks": tasks_section(
                           {"qa": {"min_context": "4k",
                                   "min_parallel": 1}})})
    vllm_m = make_model("av", backend="vllm", min_context=4096,
                        tasks=["qa"])
    del vllm_m.frontmatter["context_length"]  # no pin: cap = design
    _fake_vram(vllm_m, (1000, 0.5, 100))
    planner = Planner([vllm_m], no_pin, fit_bin="unused",
                      vram_total=48 * 1024, min_context=4096)
    assert planner.plan()["av"][0].parallel == 11

    llama_m = make_model("al", min_context=4096, tasks=["qa"])
    del llama_m.frontmatter["context_length"]
    _fake_vram(llama_m, (1000, 0.5, 100))
    planner = Planner([llama_m], no_pin, fit_bin="unused",
                      vram_total=48 * 1024, min_context=4096)
    assert planner.plan()["al"][0].parallel == 7


def test_matrix_knobs_invalid_values_warn_and_default(caplog):  # §SPEC_SPECIFICATION_ALLOCATION_KEYS
    with caplog.at_level(logging.WARNING):
        k = MatrixKnobs.from_cfg({"tools_min_ctx": -1,
                                  "auto_parallel_max": "big"})
    assert k.tools_min_ctx == 131072
    assert k.auto_parallel_max == 8
    assert "tools_min_ctx" in caplog.text
    assert "auto_parallel_max" in caplog.text




def _fake_vram(m, params):
    mib, kv_factor, compute = params
    m.vram.effective_static = lambda *a, **k: (mib, kv_factor, 0.0, compute)
    m.vram.fit_params_static = lambda *a, **k: SimpleNamespace(
        model_mib=mib, kv_per_token_mib=kv_factor, slot_mib=0.0,
        compute_mib=compute, source="fit-params")



def test_served_ctx_caps_the_task_context(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    # ctx is a cap honoured by the served context and never a floor.
    from llama_packer.tasks import TaskCatalogue
    from llama_packer.writer import served_ctx
    tasks = TaskCatalogue.from_cfg({
        "embeddings": {"endpoint": "openai.embeddings", "max_context": 8192}})
    m = make("stt2", role="s2t", context_length=32768, device="cpu")
    assert served_ctx(m, tasks, 2048) == 2048
    assert served_ctx(m, tasks, 65536) == 32768
    emb = make("emb2", role="embeddings", context_length=65536,
               tasks=["embeddings"])
    assert served_ctx(emb, tasks) == 8192
    assert served_ctx(emb, tasks, 1024) == 1024
    assert served_ctx(emb, tasks, 999999) == 8192
    chat = make("chat2", role="chat", context_length=65536, tasks=["chat"])
    assert served_ctx(chat, tasks) == 65536


def make(stem, **fm):
    """Minimal Model-like stub for the solve tests (no filesystem)."""
    from llama_packer.model import Model
    from pathlib import Path
    import tempfile
    d = tempfile.mkdtemp()
    (Path(d) / f"{stem}.gguf").write_bytes(b"x")
    fm = {"name": stem, "context_length": 32768, **fm}
    m = Model(Path(d) / f"{stem}.md", fm)
    m.tasks_resolved = fake_tasks(fm)
    return m




def test_plan_demotes_tools_below_the_threshold_without_a_matrix(profiles):  # §SPEC_SPECIFICATION_ALLOCATION
    """Served at 32768 against a 131072 tools threshold, it must be demoted.

    This asserted the opposite. Demotion keyed off a shared chat context
    that no ``matrix:`` section supplied, so it could never fire, and an
    entry advertised tool calling an order of magnitude below the window it
    needs. The verdict comes from the context this entry actually serves.

    own served context.
    """
    chat = make("chat", role="chat", capabilities=["tools"])
    chat.vram.solve_context = lambda *a, **k: 32768
    planner = Planner([chat], profiles, fit_bin="unused", vram_total=64 * 1024)
    plan = planner.plan()
    assert plan["chat"][0].tools_demoted is True
    config = emit_config([chat], plan, profiles, TVARS)
    entry = only_entry(config)
    assert entry["capabilities"]["tools"] is False
    assert entry["metadata"]["tools_demoted"] is True


def test_plan_keeps_tools_when_the_context_clears_the_threshold(profiles):  # §SPEC_SPECIFICATION_ALLOCATION
    """The other direction, so the fix is not simply "always demote".

    cannot read as 'always demote'.
    """
    # make() seeds context_length 32768, which would cap the served ctx
    # below the threshold and demote regardless of what solve_context returns.
    chat = make("chat", role="chat", capabilities=["tools"],
                context_length=262144)
    chat.vram.solve_context = lambda *a, **k: 131072
    planner = Planner([chat], profiles, fit_bin="unused", vram_total=64 * 1024)
    plan = planner.plan()
    assert plan["chat"][0].tools_demoted is False
    config = emit_config([chat], plan, profiles, TVARS)
    assert only_entry(config)["capabilities"]["tools"] is True
    assert "tools_demoted" not in only_entry(config)["metadata"]




def test_plan_unestimable_chat_floor_and_metadata(make_model, profiles):  # §SPEC_SPECIFICATION_METADATA
    from llama_packer.consts import ESTIMATE_ERROR_REASON

    # No sidecar context_length: the floor cascade (no pin, no tools) is
    # half the design context.
    m = make("ue")
    del m.frontmatter["context_length"]
    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024,
                      min_context=131072)
    variants = planner.plan()["ue"]
    assert len(variants) == 1
    v = variants[0]
    assert v.ctx_size == 16384
    assert v.estimate_error == ESTIMATE_ERROR_REASON
    config = emit_config([m], {"ue": variants}, profiles, TVARS)
    meta = only_entry(config)["metadata"]
    assert meta["estimated"] is False
    assert meta["estimate_error"] == ESTIMATE_ERROR_REASON
    assert meta["ctx_size"] == 16384


def test_planner_skips_text_variant_that_gains_nothing(make_model, profiles,  # §SPEC_SPECIFICATION_TIERS
                                                       tmp_path):
    # A model already at its design cap cannot reclaim context by shedding
    (tmp_path / "vis-mmproj.gguf").write_bytes(b"x" * 3 * 1024 * 1024)
    m = make_model("vis", mmproj={"file": "vis-mmproj.gguf",
                                  "capabilities": ["image"]},
                   context_length=262144)
    # Same context with and without the projection: nothing to gain.
    _scripted_ctx(m, {True: 200000, False: 200000})

    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024,
                      min_context=131072)
    variants = planner.plan()["vis"]
    assert len(variants) == 1
    assert variants[0].include_mmproj is True




def _affording(model, by_shed):
    """_bounded_ctx keyed on include_mmproj, in MiB-equivalent ctx terms."""
    def fake(view, *, parallel, include_mmproj, **_kw):
        return by_shed[bool(include_mmproj)]
    planner = _single_planner(model)
    planner._bounded_ctx = fake
    return planner


def _single_planner(model):
    from llama_packer.writer import Planner
    p = Planner.__new__(Planner)
    p.vram_total = 48 * 1024
    p.fit_bin = "unused"
    p.reserve_mib = 0
    p.other_use_mib = 0
    p.other_use_source = "explicit"
    p.profiles = SimpleNamespace(default_cache_type="q8_0",
                                 shed_order=("vision", "draft"))
    p.llama_args = ""
    p.max_context = None
    p.min_context = 65536
    p.min_context_explicit = False
    p.knobs = MatrixKnobs()
    return p


def _demand(name="coding", **kw):
    from llama_packer.endpoints import CHAT
    from llama_packer.tasks import Task
    return Task(name, CHAT, "chat", **kw)


def test_rung_drops_vision_when_it_buys_context(make_model):  # §SPEC_SPECIFICATION_TIERS
    """Both levels qualify here, which is what makes this a test of the
    *ranking* and not of the shed order: with only one level legal, any
    implementation that simply takes the first hit passes too.

    that fits wins.
    """
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 140000, False: 200000})
    rung = p.solve_rung(m, _demand(min_context=131072), parallel=1,
                        cache_type="q8_0", spare_mb=0)
    assert rung.shed == frozenset({"vision"})
    assert rung.ctx == 200000


def test_rung_keeps_vision_when_it_is_free(make_model):  # §SPEC_SPECIFICATION_TIERS
    """Plentiful VRAM: text-only buys nothing, so the projector stays.

    "coding ... only adds vision if VRAM is sufficient for MAX DESIGN
    CONTEXT + VISION." Both levels afford the same context, so the more
    capable one wins instead of being discarded for no gain.

    is sufficient for MAX DESIGN CONTEXT + VISION'.
    """
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 200000, False: 200000})
    rung = p.solve_rung(m, _demand(min_context=131072), parallel=1,
                        cache_type="q8_0", spare_mb=0)
    assert rung.shed == frozenset()
    assert rung.ctx == 200000


def test_rung_is_none_when_the_category_cannot_be_served(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """No id may claim a category the fleet cannot deliver.

    nothing.'
    """
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 40960, False: 40960})
    assert p.solve_rung(m, _demand(min_context=131072), parallel=1,
                        cache_type="q8_0", spare_mb=0) is None


def test_rung_honours_keep_then_falls_back_to_vision(make_model):  # §SPEC_SPECIFICATION_TIERS
    """keep: [draft] stops the ladder shedding MTP, so it moves to vision.

    """
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 90000, False: 200000})
    rung = p.solve_rung(
        m, _demand(min_context=131072, keep=frozenset({"draft"})),
        parallel=1, cache_type="q8_0", spare_mb=0)
    assert "draft" not in rung.shed
    assert rung.shed == frozenset({"vision"})


def test_fallback_keeps_capability_until_the_minimum_forces_it(make_model):  # §SPEC_SPECIFICATION_TIERS
    """Capability first; context only when there is none left to protect.

    Taking the bare 4096 and keeping the projector is the point: the
    fallback has no goals, so giving up a capability for context the
    category never asked for would be a pointless trade. It sheds only when
    holding the capability would leave no legal serving at all.

    """
    from llama_packer.writer import fallback_task
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 4096, False: 262144})
    fallback = fallback_task(m)
    rung = p.solve_rung(m, fallback, parallel=1, cache_type="q8_0",
                        spare_mb=0, prefer_capability=True)
    assert rung.shed == frozenset(), "shed while a legal serving existed"
    assert rung.ctx == 4096, "took the minimum, keeping the projector"

    # Plentiful: the projector costs nothing, so the cap is served outright.
    generous = _affording(m, {True: 262144, False: 262144})
    assert generous.solve_rung(m, fallback, parallel=1, cache_type="q8_0",
                               spare_mb=0,
                               prefer_capability=True).ctx == 262144


def test_fallback_sheds_when_nothing_else_fits(make_model):  # §SPEC_SPECIFICATION_TIERS
    """The other direction: no legal serving with the capability attached.

    """
    from llama_packer.writer import fallback_task
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 0, False: 4096})
    rung = p.solve_rung(m, fallback_task(m), parallel=1,
                        cache_type="q8_0",
                        spare_mb=0, prefer_capability=True)
    assert rung is not None, "the fallback must still emit something"
    assert "vision" in rung.shed, "kept a capability it could not afford"
    assert rung.ctx >= 4096


def test_keep_draft_is_enforced_now_that_the_axis_exists(make_model):  # §SPEC_SPECIFICATION_TIERS
    """Dropping the draft must buy context, and `keep` must prevent it.

    A category without `keep` has to be
    able to shed it -- otherwise there is nothing for `keep` to protect.

    """
    m = make_model("c", backend="llama-server", context_length=262144)
    seen = []

    def fake(view, *, parallel, include_mmproj, include_draft=True, **_kw):
        seen.append((bool(include_mmproj), bool(include_draft)))
        return 90000 if (include_mmproj and include_draft) else 200000

    p = _single_planner(m)
    p._bounded_ctx = fake
    p.solve_rung(m, _demand(min_context=131072), parallel=1,
                 cache_type="q8_0", spare_mb=0)
    # Draft offered up: (vision, draft) -> (no vision, draft) -> ... -> neither
    assert (False, False) in seen, seen

    seen.clear()
    rung = p.solve_rung(m, _demand(min_context=131072,
                                   keep=frozenset({"draft"})),
                        parallel=1, cache_type="q8_0", spare_mb=0)
    assert all(draft for _, draft in seen), "keep: [draft] still shed it"
    assert "draft" not in rung.shed
    assert rung.shed == frozenset({"vision"})




def test_every_category_gets_an_entry(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """Each satisfiable category emits its own id.

    on a model that can serve both produces a `.coding` and a `.chat`, so a
    client can ask for the one it wants.
    """
    m = make_model("multi", role="chat")
    m.frontmatter["tasks"] = ["coding", "chat"]
    profs = Profiles({"defaults": {"cache_type": "q8_0"},
                      "profiles": {"default": {}},
                      "tasks": tasks_section(
                          {"coding": {"min_context": "4k", "short": "c"},
                           "chat": {"min_context": "4k", "short": "k"}})})
    planner = Planner([m], profs, fit_bin="unused", vram_total=48 * 1024,
                      min_context=4096)
    planner._bounded_ctx = lambda *a, **k: 131072
    planner._auto_parallel = lambda *a, **k: (1, 131072)
    variants = planner.plan()["multi"]
    cats = {v.category.id for v in variants if v.category}
    assert cats == {"coding", "chat", ""}, cats
    segs = {v.category.id_segment for v in variants if v.category}
    assert segs == {"c", "k", ""}, segs
    ids = list(emit_config([m], planner.plan(), profs, TVARS)["models"])
    assert {"multi.c", "multi.k", "multi"} <= set(ids), ids


def test_every_model_gets_a_fallback(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """A category cannot satisfy every model, but the fallback always can.

    floor on "a category that cannot be met emits nothing", so an untagged
    model still reaches clients.
    """
    m = make_model("lonely", role="chat")
    m.frontmatter["tasks"] = ["coding"]
    # coding asks for 1M, which nothing can serve; the fallback asks 4096.
    profs = Profiles({"defaults": {"cache_type": "q8_0"},
                      "profiles": {"default": {}},
                      "tasks": tasks_section(
                          {"coding": {"min_context": 1000000}})})
    planner = Planner([m], profs, fit_bin="unused", vram_total=48 * 1024,
                      min_context=4096)
    planner._bounded_ctx = lambda *a, **k: 131072
    planner._auto_parallel = lambda *a, **k: (1, 131072)
    variants = planner.plan()["lonely"]
    assert [v.category.id if v.category else "" for v in variants] == [""]
    assert list(emit_config([m], {"lonely": variants},
                            profs, TVARS)["models"]) == ["lonely"]


def test_model_with_no_rung_at_all_emits_nothing(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """Even the fallback can fail. Then the model is absent, not emitted at
    a context it cannot hold.

    fail and emit nothing.
    """
    m = make_model("huge", role="chat")
    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024)
    planner._bounded_ctx = lambda *a, **k: 0
    assert planner.plan().get("huge", []) == []


def test_category_prefers_context_over_capability(make_model):  # §SPEC_SPECIFICATION_TIERS
    """A category takes the rung buying the MOST context.

    The mirror of the fallback's rule, and the reason the two differ: coding
    would rather have 262144 tokens text-only than 131072 with a projector.

    """
    coding = _demand(min_context=131072)
    m = make_model("c", backend="llama-server", context_length=262144)
    p = _affording(m, {True: 131072, False: 262144})
    rung = p.solve_rung(m, coding, parallel=1, cache_type="q8_0", spare_mb=0)
    assert rung.shed == frozenset({"vision"}), "kept the projector"
    assert rung.ctx == 262144, "took the text-only rung for the context"


def test_require_prevents_the_entry_emitted(make_model, profiles, tmp_path):  # §SPEC_SPECIFICATION_TIERS
    """`require` gates existence end to end, not just the helper.

    `Planner.can_meet` is the unit; this is the behaviour a client sees: a
    model tagged with a category requiring vision, having no projector, gets
    **no id at all** for that category -- and the fallback carries on.

    """
    (tmp_path / "t-mmproj.gguf").write_bytes(b"x" * 3 * 1024 * 1024)
    m = make_model("blind", role="chat")          # text only, no mmproj
    m.frontmatter["tasks"] = ["qa"]
    profs = Profiles({"defaults": {"cache_type": "q8_0"},
                      "profiles": {"default": {}},
                      "tasks": tasks_section(
                          {"qa": {"min_context": "4k",
                                  "require": ["vision"]}})})
    planner = Planner([m], profs, fit_bin="unused", vram_total=48 * 1024,
                      min_context=4096)
    planner._bounded_ctx = lambda *a, **k: 131072
    planner._auto_parallel = lambda *a, **k: (1, 131072)
    names = {v.category.id if v.category else "" for v in planner.plan()["blind"]}
    assert "qa" not in names, "emitted an id claiming a capability it lacks"
    assert "" in names, "the fallback must still serve it"


def test_shed_order_is_configurable(make_model):  # §SPEC_SPECIFICATION_TIERS
    """What a category omits is shed in the `shed:` order, not a constant.

    category omits are shed last, in the order from `shed:`.
    """
    from types import SimpleNamespace

    from llama_packer.writer import Planner
    p = Planner.__new__(Planner)
    p.profiles = SimpleNamespace(shed_order=("draft", "vision"))
    from llama_packer.writer import shed_levels
    levels = shed_levels((), default_order=p.profiles.shed_order)
    assert levels == (frozenset(), frozenset({"draft"}),
                      frozenset({"draft", "vision"}))


def test_fallback_slot_exponent_is_zero(make_model):  # §ALLOCATION_ALLOCATION_AUCTION
    """The fallback runs the slot solve with slots worth nothing.

    Exponent 0 is not a special case for "parallel 1": it is the ordinary
    solve with a bias that says a slot is free to take *if the context still
    holds*. That is why it is worth expressing as a power rather than a
    branch.

    """
    m = make_model("c", backend="llama-server", role="chat")
    seen = []
    from llama_packer.profiles import Profiles as _P
    profs = _P({"defaults": {"cache_type": "q8_0"}, "profiles": {"default": {}}})
    planner = Planner([m], profs, fit_bin="unused", vram_total=48 * 1024)
    real = planner._auto_parallel

    def spy(*a, **kw):
        seen.append(kw.get("power"))
        return real(*a, **kw)

    planner._auto_parallel = spy
    planner._bounded_ctx = lambda *a, **k: 131072
    planner.plan()
    # The fallback's call passes power=0.0 explicitly.
    assert 0.0 in seen, seen


def test_ties_go_to_more_slots(make_model):  # §ALLOCATION_ALLOCATION_AUCTION
    """Equal score resolves upward, not to the first candidate.

    score go to more slots, which is what lets a plentiful-VRAM model keep
    its context *and* take concurrency.
    """
    from test_auto_parallel import _planner as _ap, _scripted_by_parallel
    m = make_model("c", backend="llama-server", role="chat")
    _scripted_by_parallel(m, {1: 32768, 2: 32768, 3: 16384, 4: 8192})
    variants = _ap(m).plan()["c"]
    assert variants[0].parallel == 2, "tie must not fall to parallel 1"




def test_served_ctx_uses_the_task_context(make_model, profiles):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """A fixed-overhead serving uses its task's `max_context`, capped by its
    design context. The number is computable before any chat model is
    solved.

    the context its task declares.
    """
    from llama_packer.endpoints import EMBEDDINGS, RERANK
    from llama_packer.tasks import TaskCatalogue
    from llama_packer.writer import served_ctx
    tasks = TaskCatalogue.from_cfg({
        "embeddings": {"endpoint": EMBEDDINGS, "max_context": 4096},
        "rerank": {"endpoint": RERANK, "max_context": 6144}})
    emb = make_model("e", role="embeddings", context_length=131072,
                     tasks=["embeddings"])
    rnk = make_model("r", role="rerank", context_length=8192,
                     tasks=["rerank"])
    assert served_ctx(emb, tasks) == 4096
    assert served_ctx(rnk, tasks) == 6144
    tight = make_model("t", role="rerank", context_length=2048,
                       tasks=["rerank"])
    assert served_ctx(tight, tasks) == 2048


def test_fixed_role_parallelism_is_ignored(make_model, profiles, caplog):  # §ALLOCATION_ALLOCATION_AUCTION
    """A fixed-overhead role's declared `parallel:` is ignored with a note.

    Its slots would come straight out of the chat context, which is the
    opposite of what a fixed-overhead role is for.

    single-slot.
    """
    import logging
    from llama_packer.writer import Planner
    emb = make_model("e", role="embeddings", context_length=131072)
    emb.frontmatter["parallel"] = 8
    planner = Planner([emb], profiles, fit_bin="unused", vram_total=48 * 1024)
    planner._bounded_ctx = lambda *a, **k: 4096
    planner._auto_parallel = lambda *a, **k: (1, 4096)
    with caplog.at_level(logging.INFO, logger="llama_packer.writer"):
        variants = planner.plan()["e"]
    assert [v.parallel for v in variants] == [1], "fixed role took 8 slots"



def _mp_profiles():
    return Profiles({"defaults": {"cache_type": "q8_0", "parallel": 1},
                     "tasks": tasks_section(
                         {"coding": {"min_context": 4096,
                                     "sacrifice": ["vision"]}})})


def test_min_image_megapixels_keeps_vision(make_model, tmp_path):  # §VISION_CONTEXT_LLAMA_CPP
    """A resolution budget must be served, so vision cannot be shed.

    The category sacrifices vision; the model's declared budget overrides
    that, because a budget that is never served is not a budget.

    """
    (tmp_path / "v-mmproj.gguf").write_bytes(b"x")
    m = make_model("v", tasks=["coding"],
                   mmproj={"file": "v-mmproj.gguf", "capabilities": ["image"]},
                   min_image_megapixels=2)
    demands = Planner([m], _mp_profiles(), fit_bin="unused",
                      vram_total=64 * 1024).demands_for(m)
    assert demands and all("vision" in d.keep for d in demands)
    assert all("vision" not in d.require for d in demands)


def test_no_budget_leaves_vision_shed_able(make_model, tmp_path):  # §VISION_CONTEXT_LLAMA_CPP
    """Without a budget the category's sacrifice order stands.

    """
    (tmp_path / "v-mmproj.gguf").write_bytes(b"x")
    m = make_model("v", tasks=["coding"],
                   mmproj={"file": "v-mmproj.gguf", "capabilities": ["image"]})
    demands = Planner([m], _mp_profiles(), fit_bin="unused",
                      vram_total=64 * 1024).demands_for(m)
    assert demands and all("vision" not in d.keep for d in demands)


def test_zero_budget_drops_the_vision_requirement(make_model, tmp_path):  # §VISION_CONTEXT_LLAMA_CPP
    """min_image_megapixels: 0 means vision need not be served at all.

    """
    (tmp_path / "v-mmproj.gguf").write_bytes(b"x")
    m = make_model("v", tasks=["coding"],
                   mmproj={"file": "v-mmproj.gguf", "capabilities": ["image"]},
                   min_image_megapixels=0)
    demands = Planner([m], _mp_profiles(), fit_bin="unused",
                      vram_total=64 * 1024).demands_for(m)
    assert demands and all("vision" not in d.keep for d in demands)




def test_cpu_variant_refused_on_small_pool(profiles, caplog):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # quad exceeds the host pool emits no id and logs the shortfall.
    import logging
    m = make("cpu", role="chat", device="cpu")
    _fake_vram(m, (466, 0.057, 346))
    planner = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024,
                      host_pool_mb=1000)
    with caplog.at_level(logging.INFO):
        plan = planner.plan()
    assert "cpu" not in plan
    assert any("host pool" in r.message for r in caplog.records)


def test_cpu_parallel_charge_flips_the_served_context(profiles):  # §SPEC_SPECIFICATION_ALLOCATION
    # its ram allocation. Two slots charge two KV pools and lower the served
    # context; a pool below the floor drops the serving.
    def ctx(parallel, host_mb):
        m = make(f"cpu{parallel}", role="chat", device="cpu",
                 parallel=parallel, context_length=262144)
        _fake_vram(m, (466, 0.057, 346))
        plan = Planner([m], profiles, fit_bin="unused",
                       vram_total=64 * 1024, host_pool_mb=host_mb).plan()
        return plan[m.stem][0].ctx_size if m.stem in plan else None

    assert ctx(2, 10000) < ctx(1, 10000)
    assert ctx(2, 1000) is None

def test_min_share_serves_a_floor_between_rounding_steps(profiles):  # §SPEC_SPECIFICATION_ALLOCATION
    # multiple of the emit granularity, so a floor between steps is priced
    # at the next served context rather than one step below it.
    from llama_packer.profiles import Profiles as _P
    from llama_packer.endpoints import EMBEDDINGS
    from llama_packer.tasks import Task
    m = make("emb", role="embeddings", context_length=131072,
             tasks=["emb"])
    m.tasks_resolved = (Task("emb", EMBEDDINGS, min_context=100000),)
    _fake_vram(m, (1000, 0.1, 0))
    planner = Planner([m], _P({
        "defaults": {"cache_type": "q8_0"},
        "profiles": {"default": {}},
        "tasks": {"emb": {"endpoint": "openai.embeddings",
                          "min_context": 100000}}}),
        fit_bin="unused", vram_total=64 * 1024)
    variants = planner.plan()["emb"]
    assert variants[0].ctx_size == 102400

def test_capacity_budget_is_net_of_spare(profiles):  # §SPEC_SPECIFICATION_ALLOCATION
    # of the pool spare, so the solve does not subtract it twice.
    from llama_packer.profiles import Profiles as _P
    m = make("s", role="chat", context_length=32768)
    _fake_vram(m, (466, 0.057, 346))
    seen = {}

    def fake(total, *, spare_mb=0, **kw):
        seen["total"], seen["spare"] = total, spare_mb
        return 32768
    m.vram.solve_context = fake
    for flag in (True, False):
        m.view_for(flag).vram.solve_context = fake
    profiles = _P({"defaults": {"cache_type": "q8_0", "spare": "1G"},
                   "profiles": {"default": {}}})
    planner = Planner([m], profiles, fit_bin="unused", vram_total=48 * 1024)
    planner.plan()
    assert (seen["total"] - 1088 - seen["spare"]
            == planner.capacity_pools["default"] == 48 * 1024 - 1088 - 1024)


def test_capacity_fill_splits_the_pool_above_the_floors(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    # after every floor, split equally among the fills.
    from llama_packer import allocation, roles
    try:
        roles.configure({"roles": {"a": {"share": "fill"},
                                   "b": {"share": "fill"},
                                   "c": {"share": "min"}}})
        a = make("a", role="a", context_length=32768)
        b = make("b", role="b", context_length=32768)
        c = make("c", role="c", context_length=32768)
        _fake_vram(a, (1000, 0.1, 0))
        _fake_vram(b, (500, 0.1, 0))
        _fake_vram(c, (800, 0.1, 0))
        planner = Planner([a, b, c], profiles, fit_bin="unused",
                          vram_total=48 * 1024)
        budget = planner._role_budgets()
        fa, fb = budget[("a", "default")], budget[("b", "default")]
        fc = budget[("c", "default")]
        cap = planner.capacity_pools["default"]
        floor = allocation.floor_mb

        def role_floor(model, quad):
            ctx = planner._task_floor(model.view_for(True),
                                      model.tasks_resolved[0])
            return floor(quad, ctx, 1)

        ka = role_floor(a, (1000, 0.1, 0, 0))
        kb = role_floor(b, (500, 0.1, 0, 0))
        kc = role_floor(c, (800, 0.1, 0, 0))
        slack = cap - ka - kb - kc
        assert fc == kc
        assert fa == ka + slack // 2
        assert fb == kb + slack // 2
        assert fa + fb + fc <= cap
    finally:
        roles.configure(None)


def test_percentage_share_reaches_the_set_auction(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    # in the set auction just like the same number of weight points.
    from llama_packer import roles
    def budget_for(shares):
        roles.configure({"roles": {"a": {"share": shares[0]},
                                   "b": {"share": shares[1]}}})
        a = make("claim", role="a", context_length=32768)
        b = make("weight", role="b", context_length=32768)
        _fake_vram(a, (100, 0.1, 0))
        _fake_vram(b, (100, 0.1, 0))
        return Planner([a, b], profiles, fit_bin="unused", vram_total=8192,
                       matrix_cfg={"sets": {"s": "a & b"}})._role_budgets()
    try:
        assert budget_for(("25%", 75)) == budget_for((25, 75))
    finally:
        roles.configure(None)


def test_fixed_role_floor_warning_names_the_model(profiles, caplog):  # §ALLOCATION_ALLOCATION_AUCTION
    # a permanent reservation; the warning names the model that sets it.
    from llama_packer import roles
    try:
        roles.configure({"roles": {"small": {"share": "min"}}})
        m = make("floor-model", role="small", context_length=32768)
        _fake_vram(m, (2000, 0.1, 0))
        planner = Planner([m], profiles, fit_bin="unused", vram_total=8192,
                          matrix_cfg={"sets": {"s": "small"}})
        with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
            planner._role_budgets()
        msgs = [r.message for r in caplog.records
                if "reserves a fixed" in r.message]
        assert len(msgs) == 1
        assert "'small'" in msgs[0]
        assert "floor-model" in msgs[0]
        assert "cannot grow" in msgs[0]
        assert "of the pool" in msgs[0]
    finally:
        roles.configure(None)


def test_cpu_model_emits_nothing_without_a_host_pool(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # with no host pool there is no allocation to solve inside.
    measured = make("cpu", role="chat", device="cpu")
    _fake_vram(measured, (466, 0.057, 346))
    unmeasured = make("ucpu", role="chat", device="cpu")
    unmeasured.vram.unestimated_reason = "no estimate"
    plan = Planner([measured, unmeasured], profiles, fit_bin="unused",
                   vram_total=64 * 1024, host_pool_mb=0).plan()
    assert "cpu" not in plan
    assert "ucpu" not in plan

def test_no_host_pool_never_gates(profiles, caplog):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # pool the planner never refuses on host grounds.
    import logging
    m = make("cpu", role="chat", device="cpu")
    _fake_vram(m, (466, 0.057, 346))
    planner = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024,
                      host_pool_mb=None)
    with caplog.at_level(logging.INFO):
        plan = planner.plan()
    assert "cpu" in plan


def test_cpu_solve_measures_through_allow_cpu(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # measures the host-resident quad under allow_cpu.
    m = make("e", role="embeddings", device="cpu", context_length=8192)
    seen = {}

    def fake_static(fit_bin, cache_type="q8_0", llama_args="",
                    allow_cpu=False):
        seen["allow_cpu"] = allow_cpu
        if allow_cpu:
            return SimpleNamespace(model_mib=100, kv_per_token_mib=0.1,
                                   slot_mib=0.0, compute_mib=50,
                                   source="fit-params")
        return None

    m.vram.fit_params_static = fake_static
    planner = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024,
                      host_pool_mb=8192)
    plan = planner.plan()
    assert seen.get("allow_cpu") is True
    assert "e" in plan



def test_metadata_packing_cpu_entry(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    m = make("cpk", role="chat", device="cpu")
    _fake_vram(m, (466, 0.057, 346))
    variants = Planner([m], profiles, fit_bin="unused",
                       vram_total=64 * 1024,
                       host_pool_mb=8192).plan()["cpk"]
    v = variants[0]
    assert v.mem_vram_mib is None and v.mem_ram_mib > 0
    config = emit_config([m], {"cpk": variants}, profiles, TVARS)
    p = only_entry(config)["metadata"]["packing"]
    assert p["device"] == "cpu"
    assert p["ctx_size"] == v.ctx_size == 32768
    assert p["parallel"] == v.parallel
    assert p["ram_mib"] == int(round(v.mem_ram_mib))
    assert p["kv_per_token"] == 59769      # 0.057 MiB expressed in bytes
    assert "vram_mib" not in p


def test_metadata_packing_gpu_entry(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    m = make("gpk", role="chat")
    _fake_vram(m, (466, 0.057, 346))
    variants = Planner([m], profiles, fit_bin="unused",
                       vram_total=64 * 1024).plan()["gpk"]
    v = variants[0]
    assert v.mem_vram_mib is not None
    config = emit_config([m], {"gpk": variants}, profiles, TVARS)
    p = only_entry(config)["metadata"]["packing"]
    assert p["device"] == "gpu"
    assert p["vram_mib"] == int(round(v.mem_vram_mib))
    assert p["ram_mib"] == int(round(v.mem_ram_mib))
    assert p["ctx_size"] == v.ctx_size
    assert p["parallel"] == v.parallel
    assert p["kv_per_token"] == 59769


def test_cpu_chat_entry_inherits_the_global_ttl(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # the top-level ttl, so no per-entry key is emitted.
    m = make("ttlcpu", role="chat", device="cpu")
    _fake_vram(m, (466, 0.057, 346))
    variants = Planner([m], profiles, fit_bin="unused", vram_total=64 * 1024,
                       host_pool_mb=8192).plan()["ttlcpu"]
    entry = only_entry(emit_config([m], {"ttlcpu": variants}, profiles, TVARS))
    assert "ttl" not in entry


def test_gpu_entry_has_no_ttl(profiles):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    # the inherited/global TTL (no per-model ttl key emitted).
    m = make("ttlgpu", role="chat")
    _fake_vram(m, (466, 0.057, 346))
    variants = Planner([m], profiles, fit_bin="unused",
                       vram_total=64 * 1024).plan()["ttlgpu"]
    entry = only_entry(emit_config([m], {"ttlgpu": variants}, profiles, TVARS))
    assert "ttl" not in entry


def test_task_max_context_caps_a_non_chat_entry(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    # fixed-overhead role serves its task's RAG window, not its design
    # context.
    from llama_packer.endpoints import EMBEDDINGS
    from llama_packer.profiles import Profiles
    profiles = Profiles({
        "defaults": {"cache_type": "q8_0", "parallel": 1},
        "profiles": {"default": {}},
        "tasks": {"embeddings": {"endpoint": EMBEDDINGS,
                                 "max_context": 4096}}})
    emb = make_model("e", role="embeddings", context_length=32768,
                     tasks=["embeddings"])
    planner = Planner([emb], profiles, fit_bin="unused",
                      vram_total=48 * 1024)
    planner._bounded_ctx = lambda *a, **kw: kw.get("context_length") or 32768
    variants = planner.plan()["e"]
    assert [v.ctx_size for v in variants] == [4096]


def test_task_max_context_is_per_entry(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    # Each task's ceiling applies to its own entry, not to every sibling.
    from llama_packer.endpoints import CHAT
    from llama_packer.profiles import Profiles
    profiles = Profiles({
        "defaults": {"cache_type": "q8_0", "parallel": 1},
        "profiles": {"default": {}},
        "tasks": {"coding": {"endpoint": CHAT, "min_context": 131072,
                             "max_context": 131072},
                  "qa": {"endpoint": CHAT, "min_context": 32768,
                         "max_context": 32768}}})
    m = make_model("m", role="chat", context_length=262144,
                   tasks=["coding", "qa"])
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024, matrix_cfg={"auto_parallel": False})
    planner._bounded_ctx = lambda *a, **kw: kw.get("context_length") or 262144
    plan = planner.plan()["m"]
    by_task = {v.task_demands[0].id: v.ctx_size
               for v in plan if v.task_demands}
    assert by_task == {"coding": 131072, "qa": 32768}


def test_non_chat_entry_gets_its_task_ttl(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    from llama_packer.writer import _entry_task_ttl
    m = make_model("e", role="embeddings", tasks=["embeddings"])
    assert _entry_task_ttl(m, None, {"embeddings": 0}) is None
    demand = m.tasks_resolved[0]
    assert _entry_task_ttl(m, demand, {"embeddings": 0}) == 0
    assert _entry_task_ttl(m, demand, {"embeddings": 3600}) == 3600


def test_unestimated_chat_respects_task_max_context(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    # The ceiling holds for an unestimated serving too.
    from llama_packer.endpoints import CHAT
    from llama_packer.profiles import Profiles
    profiles = Profiles({
        "defaults": {"cache_type": "q8_0", "parallel": 1},
        "profiles": {"default": {}},
        "tasks": {"spot": {"endpoint": CHAT, "max_context": 8192}}})
    m = make_model("u", role="chat", context_length=32768, tasks=["spot"])
    m.vram.unestimated_reason = "no estimate"
    planner = Planner([m], profiles, fit_bin="unused",
                      vram_total=48 * 1024)
    variants = planner.plan()["u"]
    assert [v.ctx_size for v in variants] == [8192]




def _set_planner(sets, models, profiles):
    return Planner(models, profiles, fit_bin="unused",
                   vram_total=48 * 1024, matrix_cfg={"sets": sets},
                   min_context=4096)


def test_matrix_set_prices_the_roles(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    # are priced and the chat role's budget stays inside its pool.
    chat = make("chat-model", role="chat", context_length=32768)
    emb = make("emb-model", role="embeddings", context_length=8192)
    _fake_vram(chat, (4000, 0.5, 500))
    _fake_vram(emb, (500, 0.0, 100))
    planner = _set_planner({"rag": "chat & embeddings"}, [chat, emb], profiles)
    planner.plan()
    assert "rag" in planner.matrix_sets_approved
    budget = planner.role_budget[("chat", "default")]
    assert 0 < budget <= planner.capacity_pools["default"]


def test_matrix_set_whose_floor_exceeds_the_pool_is_dropped(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    # dropped whole and logged, while a set that fits still prices.
    chat = make("chat-model", role="chat", context_length=32768)
    emb = make("emb-model", role="embeddings", context_length=8192)
    _fake_vram(chat, (4000, 0.5, 500))
    _fake_vram(emb, (50000, 0.0, 100))
    planner = _set_planner({"rag": "chat & embeddings", "solo": "chat"},
                           [chat, emb], profiles)
    planner.plan()
    assert "solo" in planner.matrix_sets_approved
    assert "rag" not in planner.matrix_sets_approved
    assert "rag" in planner.matrix_sets_rejected


def test_matrix_set_unknown_literal_is_an_error(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    # entry is an error, not a silent prune.
    chat = make("chat-model", role="chat", context_length=32768)
    _fake_vram(chat, (4000, 0.5, 500))
    planner = _set_planner({"rag": "chat & nope"}, [chat], profiles)
    with pytest.raises(ValueError, match="not a role"):
        planner.plan()


def test_set_with_an_unaffordable_member_is_approved_by_cheapest(  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
        profiles, caplog):
    from llama_packer import roles
    try:
        roles.configure({"roles": {"small": {}, "big": {}}})
        s = make("small-model", role="small", context_length=32768)
        b = make("big-model", role="big", context_length=32768)
        _fake_vram(s, (500, 0.1, 0))
        _fake_vram(b, (7000, 0.1, 0))
        planner = Planner([s, b], profiles, fit_bin="unused", vram_total=8192,
                          matrix_cfg={"sets": {"mix": "small | big"}},
                          min_context=4096)
        with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
            planner.plan()
        assert "mix" in planner.matrix_sets_approved
        msg = next(r.message for r in caplog.records
                   if "approved by cheapest" in r.message)
        assert "worst-case combination" in msg
        assert "Unavailable" not in msg
    finally:
        roles.configure(None)


def test_warning_names_the_combination_not_a_member(  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
        profiles, caplog):
    from llama_packer import roles
    try:
        roles.configure({"roles": {"a": {}, "b": {}, "c": {}}})
        ma = make("ma", role="a", context_length=32768)
        mb = make("mb", role="b", context_length=32768)
        mc = make("mc", role="c", context_length=32768)
        _fake_vram(ma, (5000, 0.0, 0))
        _fake_vram(mb, (3000, 0.0, 0))
        _fake_vram(mc, (1000, 0.0, 0))
        planner = Planner([ma, mb, mc], profiles, fit_bin="unused",
                          vram_total=8192,
                          matrix_cfg={"sets": {"mix": "a & (b | c)"}},
                          min_context=4096)
        with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
            planner.plan()
        assert "mix" in planner.matrix_sets_approved
        msg = next(r.message for r in caplog.records
                   if "approved by cheapest" in r.message)
        assert "8000" in msg and "6000" in msg
        assert "Unavailable" not in msg and "(none)" not in msg
    finally:
        roles.configure(None)


def test_single_leaf_set_over_the_cap_is_dropped_and_fatal(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    from llama_packer import roles
    try:
        roles.configure({"roles": {"a": {}}})
        m = make("ma", role="a", context_length=32768)
        _fake_vram(m, (8000, 0.0, 0))
        planner = Planner([m], profiles, fit_bin="unused", vram_total=8192,
                          matrix_cfg={"sets": {"solo": "a"}},
                          min_context=4096)
        with pytest.raises(ValueError, match="no set fits"):
            planner.plan()
    finally:
        roles.configure(None)


def test_set_below_the_cheapest_combination_is_dropped(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    from llama_packer import roles
    try:
        roles.configure({"roles": {"small": {}, "big": {}}})
        s = make("small-model", role="small", context_length=32768)
        b = make("big-model", role="big", context_length=32768)
        _fake_vram(s, (8000, 0.1, 0))
        _fake_vram(b, (9000, 0.1, 0))
        planner = Planner([s, b], profiles, fit_bin="unused", vram_total=8192,
                          matrix_cfg={"sets": {"mix": "small | big"}},
                          min_context=4096)
        with pytest.raises(ValueError, match="no set fits"):
            planner.plan()
    finally:
        roles.configure(None)


def test_deployed_shape_approves_by_cheapest_member(profiles, caplog):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    big = make("big-chat", role="chat", context_length=32768)
    small = make("small-chat", role="chat", context_length=32768)
    emb = make("emb-model", role="embeddings", context_length=8192)
    _fake_vram(big, (28698, 0.0, 0))
    _fake_vram(small, (2362, 0.0, 0))
    _fake_vram(emb, (0, 0.0, 0))
    planner = Planner(
        [big, small, emb], profiles, fit_bin="unused",
        vram_total=27280 + 1088,
        matrix_cfg={"sets": {
            "work": "chat & (embeddings | rerank | s2t)"}},
        min_context=4096)
    with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
        planner.plan()
    assert "work" in planner.matrix_sets_approved
    msg = next(r.message for r in caplog.records
               if "approved by cheapest" in r.message)
    assert "28698" in msg
    assert "2362" in msg


def test_deployed_shape_below_the_cheapest_member_is_fatal(profiles):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    big = make("big-chat", role="chat", context_length=32768)
    small = make("small-chat", role="chat", context_length=32768)
    _fake_vram(big, (28698, 0.0, 0))
    _fake_vram(small, (2362, 0.0, 0))
    planner = Planner(
        [big, small], profiles, fit_bin="unused", vram_total=2000 + 1088,
        matrix_cfg={"sets": {"work": "chat"}}, min_context=4096)
    with pytest.raises(ValueError, match="no set fits"):
        planner.plan()


def test_ram_pool_approves_by_cheapest_cpu_member(profiles, caplog):  # §PROFILES_AUTHORING_PROFILES_YAML_REFERENCE_MATRIX
    big = make("big-cpu", role="embeddings", device="cpu",
               context_length=4096)
    small = make("small-cpu", role="embeddings", device="cpu",
                 context_length=4096)
    _fake_vram(big, (3000, 0.0, 0))
    _fake_vram(small, (1000, 0.0, 0))
    planner = Planner([big, small], profiles, fit_bin="unused",
                      vram_total=48 * 1024, host_pool_mb=2000,
                      matrix_cfg={"sets": {"e": "embeddings"}},
                      min_context=4096)
    with caplog.at_level(logging.WARNING, logger="llama_packer.writer"):
        planner.plan()
    assert "e" in planner.matrix_sets_approved
    assert any("approved by cheapest" in r.message for r in caplog.records)


def test_auction_budget_keeps_the_largest_member(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"chat": {"share": "min"}}})
        big = make("big", role="chat", context_length=32768)
        small = make("small", role="chat", context_length=32768)
        _fake_vram(big, (5000, 0.0, 0))
        _fake_vram(small, (1000, 0.0, 0))
        planner = Planner([big, small], profiles, fit_bin="unused",
                          vram_total=48 * 1024,
                          matrix_cfg={"sets": {"s": "chat"}},
                          min_context=4096)
        budget = planner._role_budgets()
        assert budget[("chat", "default")] >= 5000
    finally:
        roles.configure(None)


def test_auction_budget_keeps_the_largest_cpu_member(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"embeddings": {"share": "min"}}})
        gpu = make("gpu-emb", role="embeddings", context_length=4096)
        cpu = make("cpu-emb", role="embeddings", device="cpu",
                   context_length=4096)
        _fake_vram(gpu, (763, 0.0, 0))
        _fake_vram(cpu, (933, 0.0, 0))
        planner = Planner([gpu, cpu], profiles, fit_bin="unused",
                          vram_total=48 * 1024, host_pool_mb=8000,
                          matrix_cfg={"sets": {"s": "embeddings"}},
                          min_context=4096)
        budget = planner._role_budgets()
        assert budget[("embeddings", "ram")] >= 933
    finally:
        roles.configure(None)


def test_fill_share_prices_the_largest_embedding_member(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"chat": {"share": "fill"},
                                   "embeddings": {"share": "min"}}})
        chat = make("chat-model", role="chat", context_length=262144)
        big = make("big-emb", role="embeddings", context_length=8192)
        small = make("small-emb", role="embeddings", context_length=8192)
        _fake_vram(chat, (2000, 0.0, 0))
        _fake_vram(big, (2205, 0.0, 0))
        _fake_vram(small, (500, 0.0, 0))
        planner = Planner([chat, big, small], profiles, fit_bin="unused",
                          vram_total=7088,
                          matrix_cfg={"sets": {"s": "chat & embeddings"}},
                          min_context=4096)
        budget = planner._role_budgets()
        assert budget[("embeddings", "default")] >= 2205
        assert budget[("chat", "default")] <= 3795
        assert (budget[("chat", "default")]
                + budget[("embeddings", "default")] <= 6000)
    finally:
        roles.configure(None)



def test_degraded_budget_is_capped_and_a_mid_variant_solves(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"chat": {"share": "min"}}})
        mid = make("mid", role="chat", context_length=32768)
        big = make("big", role="chat", context_length=32768)
        _fake_vram(mid, (20000, 0.0, 100))
        _fake_vram(big, (28698, 0.0, 100))
        planner = Planner([mid, big], profiles, fit_bin="unused",
                          vram_total=27203 + 1088,
                          matrix_cfg={"sets": {"s": "chat"}},
                          min_context=4096)
        budget = planner._role_budgets()[("chat", "default")]
        assert budget == 27203
        ctx = planner._bounded_ctx(mid, parallel=1, cache_type="q8_0",
                                   spare_mb=0, include_mmproj=True)
        assert ctx >= 4096
        big_ctx = planner._bounded_ctx(big, parallel=1, cache_type="q8_0",
                                       spare_mb=0, include_mmproj=True)
        assert big_ctx == 4096
        assert big.vram.over_budget_reason is not None
    finally:
        roles.configure(None)


def test_gaming_shape_budgets_sum_within_the_pool(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"chat": {"share": "fill"},
                                   "embeddings": {"share": "min"}}})
        chat = make("chat-model", role="chat", context_length=32768)
        small = make("small-chat", role="chat", context_length=32768)
        emb = make("cpu-emb", role="embeddings", device="cpu",
                   context_length=4096)
        _fake_vram(chat, (28698, 0.0, 100))
        _fake_vram(small, (2362, 0.0, 100))
        _fake_vram(emb, (933, 0.0, 100))
        planner = Planner([chat, small, emb], profiles, fit_bin="unused",
                          vram_total=27203 + 1088, host_pool_mb=8000,
                          matrix_cfg={"sets": {"work": "chat & embeddings"}},
                          min_context=4096)
        budget = planner._role_budgets()
        gpu = sum(v for (role, pool), v in budget.items()
                  if pool == "default")
        assert gpu <= 27203
    finally:
        roles.configure(None)


def test_spare_does_not_raise_the_role_budget(profiles):  # §ALLOCATION_ALLOCATION_AUCTION
    from llama_packer import roles
    try:
        roles.configure({"roles": {"chat": {"share": "min"}}})
        big = make("big", role="chat", context_length=32768)
        mid = make("mid", role="chat", context_length=32768)
        tiny = make("tiny", role="chat", context_length=32768)
        _fake_vram(big, (28698, 0.0, 100))
        _fake_vram(mid, (28000, 0.0, 100))
        _fake_vram(tiny, (1000, 0.0, 100))
        planner = Planner([big, mid, tiny], profiles, fit_bin="unused",
                          vram_total=27203 + 1088 + 2048, spare="2G",
                          matrix_cfg={"sets": {"s": "chat"}},
                          min_context=4096)
        budget = planner._role_budgets()[("chat", "default")]
        assert budget <= 27203
        spare_eff = max(0, planner.vram_total - planner.reserve_mib - budget)
        ctx = planner._bounded_ctx(mid, parallel=1, cache_type="q8_0",
                                   spare_mb=spare_eff, include_mmproj=True)
        assert ctx == 4096
        assert mid.vram.over_budget_reason is not None
    finally:
        roles.configure(None)
