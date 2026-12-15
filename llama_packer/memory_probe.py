"""Serve-shaped VRAM probe. See SPEC §Measurement via `llama-fit-params`."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from llama_packer import allocation, gpu_state, hardware
from llama_packer.consts import (
    _CTX_ROUND_TO,
    _MEASURE_CTX_CAP,
    _MIN_CTX_SIZE,
)
from llama_packer.endpoints import EMBEDDINGS, RERANK
from llama_packer.profiles import Profiles
from llama_packer.vram import (
    FitParams,
    shape_key,
)

if TYPE_CHECKING:
    from llama_packer.model import Model

logger = logging.getLogger(__name__)

#: Validation grid — (pool ctx, parallel) points per family representative.
#: Two pool sizes x three parallel counts: the C axis validates that ``c``
#: is constant across context (draft KV included), the p axis that ``D``
#: is constant across slots (RS cells included).  The per-model trio
#: (``VramBudget.measure_server_pair``) is exactly determined and cannot
#: falsify the law; the grid adds the degrees of freedom that can.
PROBE_GRID_BASE = 65536

#: Max relative residual accepted before a family FAILs the law check.
AFFINE_TOLERANCE = 0.005

#: Absolute residual floor (MiB): tiny-KV models with sub-MiB per-slot costs
#: show pure quantization noise that the relative tolerance alone flags.
AFFINE_ABS_TOLERANCE_MIB = 16.0


def pick_family_representatives(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    models: list[Model],
    only_archs: tuple[str, ...] | None = None,
    is_fast: Callable[[str], bool] | None = None,
) -> dict[str, Model]:
    """One measurable GGUF model per architecture family.

    Only real local ``.gguf`` files with a readable arch qualify (CPU-served
    models are never VRAM-sized; error models carry no usable file).  When
    *only_archs* is given, just those families are considered.  Preference
    order per family: fast-storage models first (when *is_fast* says a
    model's resolved path sits on the fast tier — measurement loads are
    ~6x cheaper there), then the largest file as the most conservative
    scaling witness.  Returned in arch-sorted order for stable output.
    """
    def key(m: Model) -> tuple[int, int]:
        fast = 0 if (is_fast and str(m.gguf_path)
                     and is_fast(str(m.gguf_path))) else 1
        try:
            return (fast, -m.size_mb)
        except OSError:
            return (fast, 0)

    best: dict[str, Model] = {}
    best_key: dict[str, tuple[int, int]] = {}
    for m in models:
        if getattr(m, "_override_error", None):
            continue
        if getattr(m, "on_cpu", False):
            continue
        path = getattr(m, "gguf_path", None)
        if path is None or not str(path).endswith(".gguf"):
            continue
        try:
            if not path.is_file():
                continue
            arch = m.arch
        except (OSError, ValueError):
            continue
        if not arch:
            continue
        if only_archs is not None and arch not in only_archs:
            continue
        rank = key(m)
        if arch not in best or rank < best_key[arch]:
            best[arch] = m
            best_key[arch] = rank
    return dict(sorted(best.items()))


#: Smallest top point that still yields four distinct grid cells.
_MIN_PROBE_CTX = 4 * _MIN_CTX_SIZE


def _device_ceiling(est: FitParams | None, design: int) -> int:
    """Largest context the cheap estimate says fits the device budget.

    The architectural max is a capability ceiling, not an affordable probe
    cell: Qwen4 declares 1M tokens but its KV alone is ~16 GiB there.  Never
    launch a serve at a context the uncorrected estimate cannot pay for.
    Weights the sidecar pins off-device are absent from the estimate because
    the serve measurement carries the same ``cli_args`` offload flags. When
    no budget can be detected, keep the old cap rather than refuse every
    probe on a box whose memory tools are unavailable.
    """
    if est is None or est.kv_per_token_mib <= 0:
        return min(design, _MEASURE_CTX_CAP)
    try:
        vram = hardware.detect_vram_mb()
    except SystemExit:
        return min(design, _MEASURE_CTX_CAP)
    if vram <= 0:
        return min(design, _MEASURE_CTX_CAP)
    reserve = allocation.vram_reserve_mib(allocation.bucket_other_use_mib())
    fixed = (est.model_mib + est.compute_mib
             + getattr(est, "allocator_mib", 0) + est.slot_mib)
    available = vram - reserve - fixed
    if available <= 0:
        return _MIN_CTX_SIZE
    ctx = int(available / est.kv_per_token_mib)
    ctx = (max(ctx, _MIN_CTX_SIZE) // _CTX_ROUND_TO) * _CTX_ROUND_TO
    return min(design, max(_MIN_CTX_SIZE, ctx))


def _probe_grid(design: int, ceiling: int | None = None) -> tuple[tuple[int, int], ...]:
    """The (pool ctx, parallel) validation points for a model.

    The top p=1 point is the **affordable** context: the correction must be
    fitted where the model is actually served, not extrapolated from a small
    cap (a 64k fit applied at 262k mis-prices any C-dependent term).  It is
    the design context clamped by :func:`_device_ceiling`, so a 1M-token
    model on a 24 GB card is never launched at 1M.  The p=2 point stays at
    ``_MEASURE_CTX_CAP`` because ``D`` is context-independent and
    ``(ceiling, 2)`` does not fit at long context (Dirk needs ~39 GB at p=2).

    Two p=1 C points at the ceiling (and its half) pin ``c`` at the target;
    the small-context p pair pins ``D``; the extra small p=1 point leaves
    residual degrees of freedom for the falsifiability check.
    """
    c1 = min(design, ceiling) if ceiling is not None else design
    c1 = max(c1, _MIN_CTX_SIZE)
    c2 = max(c1 // 2, _MIN_CTX_SIZE)
    c3 = max(c1 // 4, _MIN_CTX_SIZE)
    c_small = min(c1, _MEASURE_CTX_CAP)
    c_small2 = max(c_small // 2, _MIN_CTX_SIZE)
    return tuple(dict.fromkeys(
        (c, p)
        for c, p in ((c1, 1), (c2, 1), (c3, 1),
                     (c_small, 2), (c_small2, 2), (c_small, 1))
    ))


def _fit_affine(
    points: list[tuple[int, int, int]],
) -> tuple[float, float, float] | None:
    """Least-squares ``(fixed, c, D)`` for ``y = fixed + c*C + D*p``.

    Normal equations (3x3, Cramer's rule) — no numeric dependency.  The
    per-model trio is exactly determined; a grid fit has ``n − 3``
    residual degrees of freedom, which is what makes the law falsifiable.
    """
    n = len(points)
    sc = sum(float(c) for c, p, y in points)
    sp = sum(float(p) for c, p, y in points)
    sy = sum(float(y) for c, p, y in points)
    scc = sum(float(c) ** 2 for c, p, y in points)
    scy = sum(float(c) * float(y) for c, p, y in points)
    scp = sum(float(c) * float(p) for c, p, y in points)
    spp = sum(float(p) ** 2 for c, p, y in points)
    spy = sum(float(p) * float(y) for c, p, y in points)

    det = (n * (scc * spp - scp * scp)
           - sc * (sc * spp - scp * sp)
           + sp * (sc * scp - scc * sp))
    if abs(det) < 1e-9:
        return None

    det_fixed = (sy * (scc * spp - scp * scp)
                 - sc * (scy * spp - scp * spy)
                 + sp * (scy * scp - scc * spy))
    det_c = (n * (scy * spp - scp * spy)
             - sy * (sc * spp - scp * sp)
             + sp * (sc * spy - scy * sp))
    det_d = (n * (scc * spy - scy * scp)
             - sc * (sc * spy - scy * sp)
             + sy * (sc * scp - scc * sp))
    return det_fixed / det, det_c / det, det_d / det


def _file_correction(key: str, row: dict) -> None:
    """Merge one correction row into the cache table; latest row wins.

    An IO failure must not fail the probe: the report is still the answer.
    """
    path = gpu_state.cache_dir() / "serve-corrections.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        data: dict = {}
        if path.exists():
            parsed = json.loads(path.read_text())
            if isinstance(parsed, dict):
                data = parsed
        data[key] = row
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except (OSError, ValueError) as exc:
        logger.warning("could not file serve correction %s: %s", key, exc)


def affine_report(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model: Model,
    fit_bin: str,
    server_bin: str,
    cache_type: str,
    llama_args: str = "",
    grid: tuple[tuple[int, int], ...] | None = None,
    tolerance: float = AFFINE_TOLERANCE,
) -> dict | None:
    """Calibrate and validate one family representative.

    Measures the fast estimate (fit-params trio — the thing normal runs
    use, no server), then the serve truth (llama-server grid), and
    derives the per-arch correction row ``truth − est`` that gets
    persisted for the family.

    Both sides derive ``(c, D)`` from their own KV/recurrent-state pool
    lines with the same exact math — the ``(C, C/2)`` difference cancels
    every fixed-size pool, the p difference isolates the per-slot cost —
    so ``delta_c``/``delta_d`` stay ~0 unless the two tools genuinely
    allocate differently (the gemma SWA ring does), and ``delta_fixed``
    carries the real gap: fit-params' compute shaping vs the server's.
    The law is validated on the truth pool lines (the grid's extra point
    leaves a falsifying degree of freedom); the totals residual is
    reported separately because serve compute is not affine in (C, p)
    under batch flags.
    """
    est = model.vram._fit_params_serve(fit_bin, cache_type, llama_args,
                                       apply_corrections=False)
    ceiling = _device_ceiling(est, model.design_context)
    selected = grid
    if selected is None:
        if ceiling < _MIN_PROBE_CTX:
            gpu_state.journal({"mode": "probe", "model": model.stem,
                               "outcome": "unaffordable", "ceiling": ceiling})
            logger.warning("probe: %s cannot afford a calibration grid "
                           "(ceiling %d tokens) — skipping", model.stem,
                           ceiling)
            return None
        selected = _probe_grid(model.design_context, ceiling)
    bufs: dict[tuple[int, int], dict] = {}
    for ctx, parallel in selected:
        buf = model.vram._run_measure_server(
            server_bin, cache_type, ctx, parallel, llama_args)
        if buf is not None:
            bufs[(ctx, parallel)] = buf
    if len(bufs) < 4:
        return None
    big = max(ctx for ctx, p in bufs if p == 1)
    p2_ctxs = [ctx for ctx, p in bufs if p == 2]
    if not p2_ctxs or (big // 2, 1) not in bufs:
        return None
    # D is context-independent, so measure it at the largest p=2 context
    # that fits (the cap), not at `big` — (design, 2) does not fit at long
    # context.  c is measured at `big` (the design context), where the
    # correction will actually be applied.
    small = max(p2_ctxs)

    def pool(key: tuple[int, int]) -> float:
        buf = bufs[key]
        return buf["kv"] + buf["rs"]

    pools = {key: pool(key) for key in bufs}
    if all(value == 0 for value in pools.values()):
        c = 0.0
        d = 0.0
    else:
        c = 2.0 * (pools[(big, 1)] - pools[(big // 2, 1)]) / big
        d = pools[(small, 2)] - pools[(small, 1)]
        if c <= 0:
            return None
    fixed = bufs[(big, 1)]["weights"] + bufs[(big, 1)]["compute"] \
        + max(0.0, bufs[(big, 1)]["output"])

    # Law residuals over the whole grid, computed before the correction is
    # filed: a failed fit must not produce a confidently wrong row (C6).
    residuals: dict[str, float] = {}
    max_abs = 0.0
    max_total_abs = 0.0
    for key, buf in bufs.items():
        ctx, parallel = key
        err = pool(key) - (c * ctx + d * parallel)
        denom = pool(key)
        residuals[f"{ctx}/{parallel}"] = abs(err) / denom if denom else 0.0
        max_abs = max(max_abs, abs(err))
        predicted_total = fixed + c * ctx + d * parallel
        total = sum(buf.values())
        max_total_abs = max(max_total_abs,
                            abs(predicted_total - total) / total
                            if total else 0.0)
    max_residual = max(residuals.values(), default=0.0)
    ok = (max_residual <= tolerance
          or max_abs <= AFFINE_ABS_TOLERANCE_MIB)

    if est is None:
        est_row: dict | None = None
        corr = None
    else:
        est_fixed = est.model_mib + est.compute_mib
        est_row = {"fixed_mib": est_fixed,
                   "c": est.kv_per_token_mib, "d": est.slot_mib}
        corr = {"delta_fixed": round(fixed - est_fixed),
                "delta_c": c - est.kv_per_token_mib,
                "delta_d": d - est.slot_mib,
                "rep_stem": model.stem,
                "cache_type": cache_type,
                "shape": shape_key(llama_args)}
    # The correction table's mtp dimension is the *baked-in* draft shape
    # only (Model.mtp_baked_in — the same predicate the packer keys its
    # lookup on).  A witness that ran with --spec-draft-model carries the
    # companion's own weights/KV in its delta, and the reader adds those
    # separately via effective_static, so filing it would double-count
    # here and over-reserve every baked-in model of the same arch.
    if model.mtp_baked_in and ok:
        # compute is ctx-independent; design reserve scales, so read at small.
        compute = bufs.get((small, 1), bufs[(big, 1)])["compute"]
        measured = FitParams(
            model_mib=int(bufs[(big, 1)]["weights"]),
            kv_per_token_mib=c,
            slot_mib=d,
            compute_mib=int(compute),
            source="llama-server",
            cache_type=cache_type,
            shape=shape_key(llama_args),
        )
        persist = getattr(model, "persist_measured", None)
        if callable(persist):
            persist(measured.to_dict())
        else:
            logger.debug("%s: no persist_measured", model.stem)
    elif model.mtp_baked_in and not ok:
        logger.warning(
            "%s: measured block not persisted — grid fit failed the law check",
            model.stem)
    elif not model.mtp_baked_in:
        companion = getattr(model, "mtp", None)
        if companion is not None:
            logger.info("%s: companion %s not persisted (baked-in only)",
                        model.stem, companion.stem)
        else:
            logger.debug("%s: no companion to persist", model.stem)
    if (ok and corr is not None
            and getattr(model, "mtp", None) is None):
        row = {k: v for k, v in corr.items() if k != "cache_type"}
        row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _file_correction(
            f"{model.arch}|{cache_type}|{int(model.mtp_baked_in)}", row)
    return {
        "model": model,
        "kv_per_token_mib": c,
        "slot_mib": d,
        "fixed_mib": round(fixed),
        "est": est_row,
        "corr": corr,
        "grid": sorted(bufs),
        "residuals": residuals,
        "max_residual": max_residual,
        "max_abs_mib": max_abs,
        "max_total_residual": max_total_abs,
        "ok": ok,
    }


def format_reports(reports: list[dict | None]) -> str:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Render affine reports as an aligned text table."""
    head = ("stem", "arch", "size_mb", "c_mib/tok", "slot_mib", "fixed_mib",
            "pts", "max_err", "corr(f/c/D)", "verdict")
    body = []
    for rep in reports:
        if rep is None:
            body.append(("-", "-", "-", "-", "-", "-", "-", "-", "-", "FAIL"))
            continue
        m = rep["model"]
        corr = rep["corr"]
        corr_txt = ("n/a" if corr is None else
                    f"{corr['delta_fixed']:+d}/"
                    f"{corr['delta_c']:+.4f}/{corr['delta_d']:+.1f}")
        body.append((
            m.stem, m.arch, str(m.size_mb),
            f"{rep['kv_per_token_mib']:.6f}", f"{rep['slot_mib']:.1f}",
            str(rep["fixed_mib"]), str(len(rep["grid"])),
            f"{rep['max_residual']:.4%}", corr_txt,
            "PASS" if rep["ok"] else "FAIL",
        ))
    widths = [len(h) for h in head]
    for line in body:
        widths = [max(w, len(col)) for w, col in zip(widths, line)]
    out = ["  ".join(h.ljust(w) for h, w in zip(head, widths))]
    for line in body:
        out.append("  ".join(col.ljust(w) for col, w in zip(line, widths)))
    return "\n".join(out)


def run_probe(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    models: list[Model], fit_bin: str, server_bin: str,
    cache_type: str = "q8_0",
    only_archs: tuple[str, ...] | None = None,
    llama_args: str = "",
    is_fast: Callable[[str], bool] | None = None,
    profiles: "Profiles | None" = None,
) -> str:
    """Full probe: pick representatives, calibrate corrections, validate.

    The only place llama-server is ever started — normal packer runs use
    the fast fit-params estimate plus the corrections this probe writes.
    Refuses to start beside a running llama process (measurement
    validity is the whole point) and runs single-flight under the
    measurement lock; every serve run is journaled by
    ``VramBudget._run_measure_server``.  Each witness measures (and stamps
    its correction row) under its resolved measurement shape
    (:func:`writer.measurement_args`); *profiles* supplies the fleet tier.
    Pooling witnesses are excluded: their serving shape follows the RAG
    window, not the chat grid this calibration fits.
    """
    from llama_packer.writer import measurement_args

    def pooling(m) -> bool:
        serves = getattr(m, "serves_endpoint", None)
        return bool(serves and (serves(EMBEDDINGS) or serves(RERANK)))

    models = [m for m in models if not pooling(m)]
    running = gpu_state.llama_processes()
    if running:
        return ("probe: refusing to measure — llama processes already "
                "running:\n  " + "\n  ".join(running[:5]))
    with gpu_state.measurement_lock("probe"):
        reps = pick_family_representatives(models, only_archs, is_fast)
        if not reps:
            return "probe: no measurable GGUF families found"
        logger.info("probe: %d families (%s)", len(reps), ", ".join(reps))
        gpu_state.journal({"mode": "probe", "archs": ", ".join(reps)})
        reports: list[dict | None] = []
        for arch, model in reps.items():
            shape_args = (measurement_args(profiles, model, llama_args)
                          if profiles is not None else llama_args)
            logger.info("probe: %s (arch %s) design %d", model.stem, arch,
                        model.design_context)
            reports.append(affine_report(model, fit_bin, server_bin,
                                         cache_type, shape_args))
        return format_reports(reports)
