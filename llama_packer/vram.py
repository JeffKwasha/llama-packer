"""VRAM budget: affine measurement and context sizing. See SPEC §VRAM Allocation."""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import re
import signal
import subprocess
import tempfile
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from llama_packer import allocation
from llama_packer import gpu_state
from llama_packer import ggufmeta
from llama_packer import utils
from llama_packer import vllm_estimate
from llama_packer.endpoints import EMBEDDINGS, RERANK
from llama_packer.consts import (
    _CTX_ROUND_TO,
    _DRAFT_COMPUTE_MB,
    _DRAFT_CTX_SAFETY,
    _KV_SPILL_TOLERANCE_MIB,
    _MIN_CTX_SIZE,
    _MMPROJ_COMPUTE_MB,
    _MEASURE_STALL_S,
    _MEASURE_TIMEOUT_S,
    _MTP_SPEC_TYPE,
    _SD_COMPUTE_MB,
    _VLLM_PER_SEQ_MIB,
    _WHISPER_COMPUTE_MB,
    _WEIGHT_CPU_MAP_TOLERANCE_MIB,
    _AUDIO_CPP_COMPUTE_MB,
    ESTIMATE_ERROR_REASON,
)
from llama_packer.backends import (AUDIO_CPP_BACKENDS, FIXED_OVERHEAD_BACKENDS,
                                   SD_BACKENDS, VLLM_BACKENDS,
                                   WHISPER_BACKENDS, get_backend)

if TYPE_CHECKING:
    from llama_packer.model import Model

logger = logging.getLogger(__name__)

# ── FitParams: persisted categorized VRAM measurements ──────────────────

# Required keys in the measured frontmatter block
_FIT_PARAMS_REQUIRED = frozenset(
    {"model_mib", "kv_per_token_mib", "slot_mib", "compute_mib"})

# The shape-independent subset: weights, KV geometry and per-cell recurrent
# state do not depend on the serve flag shape, so a block measured under one
# shape still supplies them when the shape changes.  Only ``compute_mib`` is
# shape-bound (batch size / flash attention shape the compute buffer).
_INVARIANT_PARAMS_REQUIRED = frozenset(
    {"model_mib", "kv_per_token_mib", "slot_mib"})

# Per-backend fixed compute map, assembled from the backend name sets.
_FIXED_COMPUTE_MB = {**{n: _SD_COMPUTE_MB for n in SD_BACKENDS},
                     **{n: _WHISPER_COMPUTE_MB for n in WHISPER_BACKENDS},
                     **{n: _AUDIO_CPP_COMPUTE_MB for n in AUDIO_CPP_BACKENDS}}

# Persisted blocks acceptable without re-measurement.  The retired plain
# fit-params measurement (KV-pool only, no corrections) is deliberately
# absent.
_MEASURED_SOURCES = frozenset(
    {"llama-server", "fit-estimate", "vllm-estimate",
     "safetensors-estimate"})

# Device buffer lines in a llama.cpp ``-lv 5`` log: weights, per-context KV
# and recurrent-state pools, compute reserves, output buffers.
_BUFFER_RE = re.compile(
    r"(?:load_tensors|llama_kv_cache|llama_memory_recurrent|sched_reserve"
    r"|llama_context):\s+(\S+)\s+(model|KV|RS|compute|output)"
    r"\s+buffer size\s*=\s*([\d.]+)\s*MiB")

# llama.cpp closes each init pass with a memory-breakdown table; buffer
# lines printed before it belong to the projection pass (`load_mode =
# none`) it closes.  The CPU backend materializes every pass buffer at
# real sizes, so a whole-log sum would count projection bytes twice
# (docs/plans/cpu-residency-budget.md, §"Measurement extension").
_BREAKDOWN_RE = re.compile(r"\| memory breakdown \[MiB\] \|")


def _is_device_buffer(dev: str) -> bool:
    """True when *dev* names device memory (not host-visible)."""
    return not (dev.endswith("_Host") or dev.startswith("CPU")
                or "Mapped" in dev)


def parse_device_buffers(log_text: str) -> dict[str, float]:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Sum device-memory buffer lines of a llama-server ``-lv 5`` log.

    Returns MiB per component: ``weights`` (max across load passes — the
    final pass reports real numbers, earlier fit-projection passes may
    print 0 under on-demand loading), ``kv``, ``rs``, ``compute`` and
    ``output`` (sums across every context the process created: the main
    context plus the MTP draft context when one is built).  Host-visible
    buffers (``Vulkan_Host``, ``CPU_Mapped``) are excluded: they sit in
    GTT/system RAM, not VRAM — see :func:`parse_spill_mib` for when that
    exclusion makes a measurement invalid.
    """
    device = _buffer_walk(log_text)[0]
    return device


def parse_host_buffers(log_text: str) -> dict[str, float]:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Sum host-visible buffer lines of a final serve pass.

    Phase-1 of the host budget (docs/plans/cpu-residency-budget.md):
    for a ``device: cpu`` serving these lines *are* the allocation
    truth — weights (the mmap'd GGUF as loaded, splitting over several
    ``CPU_Mapped`` buffers), the KV/recurrent pools, and compute.  The
    parse reads after the first breakdown table (the projection pass's
    marker), so pass-repeated lines are not summed twice; a log without
    one, or where nothing terminates the projection, parses whole.
    Device sums come from :func:`parse_device_buffers` on the same log.
    """
    return _buffer_walk(log_text, final_pass=True)[1]


def parse_spill_mib(log_text: str) -> float:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """MiB of measurement buffers that landed outside device memory.

    The per-run validity check for *capacity* spills: host-visible
    KV/RS pools (the pool did not fit beside whatever else holds VRAM —
    the 2026-09-07 Dirk GTT spill) plus weights on the exact ``CPU`` device
    beyond the structural placement llama.cpp always uses on Vulkan (~1 GiB
    observed in healthy runs).  ``CPU_Mapped`` weights are exempt: that is
    deliberate mmap placement (e.g. Engram per-layer embeddings, lazy with
    or without a sidecar pin), not a capacity spill or a lost device.  The
    device sums already exclude them, and their RAM charge lives in host
    accounting (:func:`parse_host_buffers`).  Host compute/output staging is
    a normal Vulkan cost and is not counted.  A ``-ngl 999`` launch that lost
    its device serves the whole-CPU shape, which this rejects as host
    KV spill — the measurement reports nothing instead of believing a
    swapped device.
    """
    _, _, host_kv_rs, cpu_weights = _buffer_walk(log_text)
    return (host_kv_rs
            + max(0.0, cpu_weights - _WEIGHT_CPU_MAP_TOLERANCE_MIB))


_COMP_BY_TOKEN = {"model": "weights", "KV": "kv", "RS": "rs",
                  "compute": "compute", "output": "output"}


def _final_pass_scope(log_text: str) -> str:
    """Log text after the first breakdown table, or the whole log.

    The CPU backend repeats every real buffer size across its two init
    passes (the `load_mode = none` projection allocates for real), so
    the host parse takes the lines *after* the projection's closing
    table.  When a table appears with no buffer line behind it — e.g. a
    post-ready summary refresh no pass closed — the whole log parses,
    matching the device path.
    """
    m = _BREAKDOWN_RE.search(log_text)
    if m is None:
        return log_text
    after = log_text[m.end():]
    return after if _BUFFER_RE.search(after) else log_text


def _buffer_walk(
    log_text: str,
    final_pass: bool = False,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """One pass over the buffer lines → (device, host, host KV/RS, CPU weights).

    Device sums: ``weights`` as the max per device across load passes,
    every other component summed across contexts.  Host sums: the same
    components byte-summed (weights can split over several host
    buffers, so there is no per-device max).  Within :func:
    `_final_pass_scope` when *final_pass* — the projection double print
    the CPU backend repeats is excluded there, never on the device path
    (whose projection lines measure 0 on a real device).  Host KV/RS
    lines double as the capacity-spill signature.  Only weights on the
    exact ``CPU`` device count toward the CPU-weight spill total: a
    ``CPU_Mapped`` buffer is deliberate mmap placement, not a spill (see
    :func:`parse_spill_mib`), and it stays in the host sums either way.
    """
    if final_pass:
        log_text = _final_pass_scope(log_text)
    weights: dict[str, float] = {}
    totals = {"kv": 0.0, "rs": 0.0, "compute": 0.0, "output": 0.0}
    host: dict[str, float] = dict.fromkeys(
        ("weights", "kv", "rs", "compute", "output"), 0.0)
    host_kv_rs = 0.0
    cpu_weights = 0.0
    for m in _BUFFER_RE.finditer(log_text):
        dev, token, mib = m.group(1), m.group(2), float(m.group(3))
        comp = _COMP_BY_TOKEN[token]
        if _is_device_buffer(dev):
            if comp == "weights":
                weights[dev] = max(weights.get(dev, 0.0), mib)
            else:
                totals[comp] += mib
        else:
            host[comp] += mib
            if comp in ("kv", "rs"):
                host_kv_rs += mib
            if comp == "weights" and dev == "CPU":
                cpu_weights += mib
    return ({"weights": sum(weights.values()), **totals},
            host, host_kv_rs, cpu_weights)


def _free_port() -> int:
    """A bindable localhost port for a throwaway measurement server."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# llama-fit-params ``-lv 5`` log lines (0.6 s per run, no tensor data read):
# the device report row plus the exact KV-pool and recurrent-state sizes.
_FIT_REPORT_RE = re.compile(r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", re.M)
_FIT_KV_RE = re.compile(r"llama_kv_cache:\s+size =\s*([\d.]+) MiB")
_FIT_RS_RE = re.compile(
    r"llama_memory_recurrent:\s+size =\s*([\d.]+) MiB \( *(\d+) cells")


def parse_fit_log(log_text: str,  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
                  prefer_host: bool = False) -> dict[str, float] | None:
    """Parse a llama-fit-params ``--fit-print on --fit off -lv 5`` run.

    Returns ``{model, context, compute, kv, rs, rs_cells}`` (MiB; the
    device report row when one exists and *prefer_host* is false, else the
    ``Host`` row, whose ``model``/``compute`` columns are the host quads
    the device ones are otherwise: docs/plans/cpu-residency-budget.md,
    requirement 5), or None when no report row exists.  A CPU-placed
    serving is budgeted against host RAM, so its caller passes
    ``prefer_host=True``: the device row of such a run prices buffers the
    serving is not charged for.  ``kv`` sums
    *every* KV pool the context creates — for SWA architectures that is
    the C-scaling full-attention pool plus the fixed-size per-slot
    sliding ring — and ``rs`` sums the recurrent-state caches
    (``rs_cells`` their cells), so the ``(C, C/2)`` pool difference
    isolates the per-token term exactly.
    """
    rows = list(_FIT_REPORT_RE.finditer(log_text))
    device_row = next(
        (m for m in rows if not _is_host_report_name(m.group(1))), None)
    host_row = next(
        (m for m in rows if _is_host_report_name(m.group(1))), None)
    row = ((host_row or device_row) if prefer_host
           else (device_row or host_row))
    if row is None:
        return None
    kv = sum(float(x.group(1)) for x in _FIT_KV_RE.finditer(log_text))
    rs = 0.0
    rs_cells = 0
    for x in _FIT_RS_RE.finditer(log_text):
        rs += float(x.group(1))
        rs_cells += int(x.group(2))
    return {
        "model": int(row.group(2)),
        "context": int(row.group(3)),
        "compute": int(row.group(4)),
        "kv": kv,
        "rs": rs,
        "rs_cells": rs_cells,
    }


#: Logging flags change stdout, not VRAM. Stripped from the shape stamp in
#: one place so a fleet-wide `-lv 5` cannot invalidate every derived block
#: and force a re-measure. Unknown flags are deliberately kept.
NON_SHAPE_FLAGS = frozenset({
    "-v", "--verbose", "--log-verbose",
    "-lv", "--verbosity", "--log-verbosity",
    "--log-disable", "--log-file", "--log-jsonl", "--no-log-jsonl",
    "--log-colors", "--log-prefix", "--no-log-prefix",
    "--log-timestamps", "--no-log-timestamps",
})


def shape_key(llama_args: str) -> str:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """The VRAM-relevant part of a flag string: the `derived: shape` key.

    Only the flags listed in :data:`NON_SHAPE_FLAGS` are dropped, together
    with their separate value token when they take one. Everything else —
    including flags this version does not know — stays, so a new
    memory-relevant flag can never be silently ignored.
    """
    try:
        tokens = shlex.split(llama_args or "")
    except ValueError:
        tokens = (llama_args or "").split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.split("=", 1)[0] in NON_SHAPE_FLAGS:
            i += 1
            if "=" not in token and i < len(tokens) \
                    and not tokens[i].startswith("-"):
                i += 1  # the flag's value, e.g. the `5` in `-lv 5`
            continue
        out.append(token)
        i += 1
    return shlex.join(out)


def _is_host_report_name(dev: str) -> bool:
    """True when a fit-params report row names host memory."""
    return dev == "Host" or dev.endswith("_Host")


# The llama-server readiness marker: every buffer line precedes it.
_MEASURE_READY = "listening on http"


def _proc_io_read(pid: int) -> int:
    """Bytes the child read from storage (``/proc/<pid>/io``; own child).

    The activity signal for the stall window: the multi-minute mmap load
    of a platter model is *silent* in the log (nothing is printed
    between "loading tensors" and completion), but its reads are
    visible here.  Returns -1 when unreadable.
    """
    try:
        with open(f"/proc/{pid}/io", "rb") as f:
            for line in f:
                if line.startswith(b"read_bytes:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return -1


def _wait_ready(
    proc: subprocess.Popen,
    log_file,
    ready_token: bytes,
    timeout_s: float,
    stall_s: float,
) -> str:
    """Poll the log for the ready marker.

    Returns ``"ready"``, or the failure shape: ``"exited"`` (the process
    died first), ``"stall"`` (no progress — log size *and* storage reads
    unchanged — for *stall_s* while alive; abandoned at the stall window
    instead of burning the full timeout) or ``"timeout"``.  Every buffer
    line precedes the ready marker.
    """
    deadline = time.monotonic() + timeout_s
    last_size, last_io, last_progress = -1, -1, time.monotonic()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return "exited"
        log_file.seek(0, os.SEEK_END)
        size = log_file.tell()
        io_read = _proc_io_read(proc.pid)
        if size != last_size or io_read != last_io:
            last_size, last_io = size, io_read
            last_progress = time.monotonic()
        elif time.monotonic() - last_progress > stall_s:
            return "stall"
        log_file.seek(0)
        if ready_token in log_file.read():
            return "ready"
        time.sleep(0.5)
    return "timeout"

# Flag-shape sources: sources whose constants depend on the measurement
# flag string (llama.cpp batch/attention flags).  The measured ``llama_args``
# is stamped into every ``derived:`` block verbatim (`derived: shape`), so
# the estimate and the serve can never drift apart on batch flags.
# vllm/safetensors estimates are flag-independent.
_SHAPE_SOURCES = frozenset({"llama-server", "fit-estimate", "fit-params"})

#: Serve-device pin inside a measurement shape: ``measurement_args`` stamps
#: it for CPU-served models, so a device flip (sidecar edit) invalidates
#: the persisted block by shape instead of reusing the other budget's quads.
_NGL_SHAPE_RE = re.compile(r"--n-gpu-layers|-ngl\b")


@dataclass
class FitParams:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Affine VRAM constants for a model at one cache precision.

    Constant for a given (model, cache_type) pair — parallel-independent by
    construction — so they persist to sidecar frontmatter and are reused
    across runs.

    Attributes:
        model_mib:         Weight-loading cost (constant regardless of
                           context or slots)
        kv_per_token_mib:  ``c`` — per-token cost of everything that scales
                           with the total pool (full-attention KV + MTP
                           draft KV when the server runs one)
        slot_mib:          ``D`` — fixed VRAM per parallel slot (recurrent
                           state cells + SWA ring buffers + slot overhead)
        compute_mib:       Compute/workspace buffers and any other constant
                           term (max over the p=1/p=2 measurement pair)
        source:            How values were obtained ("llama-server",
                            "vllm-estimate", "safetensors-estimate")
        cache_type:        KV cache quantization these values were measured
                            with (blocks are never derived across types)
        shape:             The effective serve-flag string the values were
                            measured under (:func:`measure_args`) — the
                            compute buffer depends on batch size and flash
                            attention, so blocks are shape-bound
    """

    model_mib: int
    kv_per_token_mib: float
    slot_mib: float
    compute_mib: int
    source: str
    cache_type: str
    shape: str = ""
    allocator_mib: int = 0
    mtp_slot_mib: float = 0.0
    compute_by_ubatch: dict | None = None
    probe_ubatch: int = 0

    @classmethod
    def invariant_from_dict(
        cls, d: object, cache_type: str,
    ) -> tuple[int, float, float, str] | None:
        """The shape-independent terms of a frontmatter block.

        ``model_mib``, ``kv_per_token_mib`` and ``slot_mib`` do not depend on
        the serve flag shape — weights, KV geometry and per-cell recurrent
        state are all flag-independent — so a block measured under one shape
        still supplies them when the shape changes.  Only ``compute_mib`` is
        shape-bound.  Returns ``(model_mib, c, D, source)``, or None when the
        block is missing, malformed, or for a different cache type.
        """
        if not isinstance(d, dict):
            return None
        if not _INVARIANT_PARAMS_REQUIRED.issubset(d):
            return None
        try:
            model_mib = int(d["model_mib"])
            kv_per_token_mib = float(d["kv_per_token_mib"])
            slot_mib = float(d["slot_mib"])
        except (TypeError, ValueError):
            return None
        if model_mib <= 0 or kv_per_token_mib <= 0 or slot_mib < 0:
            return None
        if str(d.get("cache_type", "")) != str(cache_type):
            return None
        source = str(d.get("source", ""))
        if source not in _MEASURED_SOURCES:
            return None
        return model_mib, kv_per_token_mib, slot_mib, source

    @classmethod
    def from_dict(cls, d: object, cache_type: str,
                  shape: str = "") -> FitParams | None:
        """Validate and construct from a frontmatter dict.

        Returns None if the block is missing, incomplete, has non-numeric
        values, if cache_type doesn't match the current request, if the
        block predates the serve-shaped measurement (``source`` "fit-params"
        or absent: those numbers undercount the RS cache, the MTP draft and
        the batch-dependent compute, so they are re-measured), or if the
        block predates shape stamping or was measured under a different
        flag shape (batch size / flash attention change the compute term —
        stale numbers are re-measured).  Use :meth:`invariant_from_dict` to
        reuse the shape-independent terms across a shape change.
        """
        if not isinstance(d, dict):
            return None
        inv = cls.invariant_from_dict(d, cache_type)
        if inv is None:
            return None
        model_mib, kv_per_token_mib, slot_mib, source = inv
        try:
            compute_mib = int(d["compute_mib"])
        except (KeyError, TypeError, ValueError):
            return None
        if compute_mib < 0:
            return None
        if "shape" not in d:
            # Pre-shape block: the flags it was measured under are unknown,
            # so its compute term cannot be trusted for any current shape.
            return None
        if source in _SHAPE_SOURCES and str(d["shape"]) != str(shape):
            return None
        def _opt_int(key, default=0):
            try:
                return int(d.get(key, default))
            except (TypeError, ValueError):
                return default

        def _opt_float(key, default=0.0):
            try:
                return float(d.get(key, default))
            except (TypeError, ValueError):
                return default

        cbu = d.get("compute_by_ubatch")
        if not isinstance(cbu, dict):
            cbu = None
        return cls(
            model_mib=model_mib,
            kv_per_token_mib=kv_per_token_mib,
            slot_mib=slot_mib,
            compute_mib=compute_mib,
            source=source,
            cache_type=str(d.get("cache_type", "")),
            shape=str(d["shape"]),
            allocator_mib=_opt_int("allocator_mib"),
            mtp_slot_mib=_opt_float("mtp_slot_mib"),
            compute_by_ubatch=cbu,
            probe_ubatch=_opt_int("probe_ubatch"),
        )

    def to_dict(self) -> dict:
        """Serialize to a frontmatter nested dict.

        ``ts`` stamps the measurement (ISO 8601): when an era's numbers
        are ever quarantined again, stale blocks are identifiable by
        inspection instead of by archaeology.  ``shape`` records the flag
        string the values were measured under.
        """
        d = {
            "model_mib": self.model_mib,
            "kv_per_token_mib": self.kv_per_token_mib,
            "slot_mib": self.slot_mib,
            "compute_mib": self.compute_mib,
            "source": self.source,
            "cache_type": self.cache_type,
            "shape": self.shape,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if self.allocator_mib:
            d["allocator_mib"] = self.allocator_mib
        if self.mtp_slot_mib:
            d["mtp_slot_mib"] = self.mtp_slot_mib
        if self.compute_by_ubatch:
            d["compute_by_ubatch"] = self.compute_by_ubatch
        if self.probe_ubatch:
            d["probe_ubatch"] = self.probe_ubatch
        return d

    def vram_mib(self, ctx_per_slot: int, parallel: int = 1) -> int:
        """Predicted VRAM at (per-slot context, slots) — the affine law."""
        pool = ctx_per_slot * parallel
        return int(self.model_mib + self.compute_mib + self.allocator_mib
                   + self.kv_per_token_mib * pool + self.slot_mib * parallel)


_CORR_WARNED: set[str] = set()
_FLOOR_WARNED: set[str] = set()
_CORRECTIONS: dict | None = None


def _load_corrections() -> dict:
    """The saved serve-correction rows, loaded once per process."""
    global _CORRECTIONS
    if _CORRECTIONS is None:
        path = gpu_state.cache_dir() / "serve-corrections.json"
        try:
            data = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError) as exc:
            logger.warning("serve corrections unreadable (%s); using none", exc)
            data = {}
        _CORRECTIONS = data if isinstance(data, dict) else {}
    return _CORRECTIONS


def _apply_correction(params: FitParams, row: dict,
                      key: str = "") -> FitParams:
    """Apply a saved row's deltas to the trio estimate, floored at zero.

    ``model_mib`` is never touched: it is the weight floor the host
    accounting and draft ratio depend on.  When a negative ``delta_fixed``
    exceeds the compute term the remainder is dropped, which over-reserves;
    that is logged once per key rather than carried into the weight term.
    """
    def num(name: str) -> float:
        try:
            return float(row.get(name) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    delta = int(num("delta_fixed"))
    compute_mib = max(0, params.compute_mib + delta)
    dropped = max(0, -(params.compute_mib + delta))
    if dropped and key not in _FLOOR_WARNED:
        _FLOOR_WARNED.add(key)
        logger.warning(
            "%s: correction delta_fixed %d exceeds compute %d; %d MiB "
            "dropped (the served total over-reserves)",
            key or "correction", delta, params.compute_mib, dropped)
    return replace(
        params,
        compute_mib=compute_mib,
        kv_per_token_mib=max(0.0, params.kv_per_token_mib + num("delta_c")),
        slot_mib=max(0.0, params.slot_mib + num("delta_d")),
    )


# ── fit-params failure evidence ──────────────────────────────────────────

_FIT_FAILURE_DIR = "fit-params-failures"
#: `-lv 5` logs are a few hundred KiB; cap a pathological run rather than
#: fill the cache with one file.
_FIT_LOG_CAP = 4 << 20


def _tail(text: str, lines: int = 3, width: int = 500) -> str:
    """Last non-empty lines of a log, for a one-line warning."""
    kept = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " | ".join(kept[-lines:])[-width:]


def _signal_name(rc: int | None) -> str:
    """The signal behind a negative exit code, empty otherwise."""
    if rc is None or rc >= 0:
        return ""
    try:
        return signal.Signals(-rc).name
    except ValueError:
        return ""


def _exit_text(rc: int | None) -> str:
    """An exit code a human can read: a negative one is a signal."""
    if rc is None:
        return "no exit"
    name = _signal_name(rc)
    return f"{name}, exit {rc}" if name else f"exit {rc}"


# ── VramBudget: per-model VRAM calculator ────────────────────────────────


class VramBudget:  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS  # §SPEC_SPECIFICATION_MANAGEMENT_ACCOUNTING §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    """VRAM budget calculator for a single model.

    Holds a reference to the ``Model`` for gguf_path, design context, and
    companion sizes.  Fit-params values are checked in this order:

    1. ``saved_for`` (persisted in sidecar frontmatter, per cache_type)
    2. in-memory ``_static_cache`` (within process lifetime)
    3. ``llama-fit-params`` binary subprocess (one p=1/p=2 pair)
    4. safetensors header estimation (fallback)

    When values are newly computed, they are persisted to the sidecar.
    """

    def __init__(self, model: Model) -> None:
        self.model = model
        self._cache: dict[tuple, dict[str, float]] = {}
        self._serve_cache: dict[tuple, dict[str, float]] = {}
        self._static_cache: dict[tuple[str, str], FitParams] = {}
        self._effective_cache: dict[tuple, tuple[int, float, float, int]] = {}
        self._companion_cache: dict[tuple, tuple[int, float, float, int]] = {}
        self._logged: set[str] = set()
        #: CLI ``--remeasure``: ignore the saved block and re-run the trio
        #: for every model (never a server; blocks re-persist with fresh
        #: ts/shape).
        self.remeasure: bool = False
        #: Set when no estimate source worked for this model — the planner
        #: surfaces it as metadata.estimated/estimate_error on every entry.
        self.unestimated_reason: str | None = None
        #: Last fit-params failure: ``{outcome, rc, brief}``. Kept separate
        #: from ``unestimated_reason`` (metadata stays short) so the summary
        #: warning can name the failing probe and its cause in one line.
        self._last_fit_failure: dict[str, object] = {}
        #: Set when the budget cannot even hold weights + compute (the model
        #: cannot load at any context) — the planner disables the entry.
        #: ``None`` when the budget fits; reset at the top of every
        #: ``solve_context`` call so each solve reports its own budget.
        self.over_budget_reason: str | None = None
        #: Set when the design context did not fit and the solve fell back to
        #: a smaller context — the planner stamps a description note.
        #: Reset alongside ``over_budget_reason`` on every ``solve_context`` call.
        self.vram_squeezed: bool = False

    # ── saved fit-params from frontmatter ──

    def saved_for(self, cache_type: str, shape: str = "") -> FitParams | None:
        """Return the persisted measured block when it matches the *requested*
        cache type and flag shape.

        Validating against the requested values (not the sidecar-declared
        ones) is what makes a cache-type or serve-flags change invalidate a
        stale block and force a re-measurement instead of reusing mismatched
        numbers.  Any legacy block (pre-affine: no ``slot_mib``, or
        pre-shape: no ``shape``) also fails validation and is re-measured +
        rewritten.
        """
        raw = self.model.measured_block()
        if raw is None:
            return None
        return FitParams.from_dict(raw, cache_type, shape)

    # ── raw fit-params binary call ──

    #: Cache value of :meth:`fit_params`: the report triple plus the
    #: KV-pool and recurrent-state lines of the ``-lv 5`` log.
    def fit_params(
        self,
        fit_bin: str,
        fit_ctx: int | None = None,
        cache_type: str = "q8_0",
        parallel: int = 1,
        model_path: str | None = None,
        label: str | None = None,
        llama_args: str = "",
    ) -> dict[str, float] | None:
        """Run llama-fit-params and parse its buffer report.

        Returns a dict with ``model``/``context``/``compute`` (the report
        triple, MiB), ``kv`` (the KV pool size from the ``-lv 5`` log) and
        ``rs``/``rs_cells`` (the recurrent-state cache total and cell
        count — hybrid models only, zeros otherwise), or None on failure
        (binary missing, timeout, parse error).  ``llama_args`` are the
        profiles global flags (flash attention, batch sizes) the eventual
        serve will run with — compute depends on them.  ``label`` is used
        in log messages instead of the model stem (useful when measuring a
        companion GGUF).
        """
        if model_path is None:
            if self.model.gguf_path is None:
                return None
            model_path = str(self.model.gguf_path)
        label = label or self.model.stem
        cache_key = (model_path, fit_ctx, cache_type, parallel, llama_args)
        if cache_key in self._cache:
            return self._cache[cache_key]

        cmd = [
            fit_bin,
            "--fit-print", "on",
            "--fit", "off",
            "-lv", "5",
            "-m", str(model_path),
            "--cache-type-k", cache_type,
            "--cache-type-v", cache_type,
        ]
        if fit_ctx is not None:
            cmd += ["-c", str(fit_ctx)]
        if parallel > 1:
            cmd += ["--parallel", str(parallel)]
        cmd += shlex.split(llama_args)

        logger.info("measuring VRAM: %s via llama-fit-params", label)

        def failed(outcome: str, rc: int | None = None, stdout: str = "",
                   stderr: str = "", detail: str = "") -> None:
            key = f"fit|{label}|{outcome}|{rc}|{shlex.join(cmd)}"
            if key in self._logged:
                return
            self._logged.add(key)
            artifact = self._record_fit_failure(
                label=label, cmd=cmd, outcome=outcome, cache_type=cache_type,
                parallel=parallel, fit_ctx=fit_ctx, llama_args=llama_args,
                rc=rc, stdout=stdout, stderr=stderr, detail=detail)
            cause = _tail(stderr) or _tail(detail) or "no stderr"
            if outcome == "crash":
                text = f"fit-params crashed for {label} ({_exit_text(rc)}): {cause}"
            elif outcome == "timeout":
                text = f"fit-params timeout for {label}"
            elif outcome == "unparseable":
                text = f"could not parse fit-params output for {label}: {cause}"
            else:
                text = f"fit-params failed for {label}: {cause}"
            # The detailed warning keeps the whole cause and the log path;
            # the context warning folds this into one terse line.
            self._last_fit_failure = {
                "outcome": outcome,
                "rc": rc,
                "brief": cause.splitlines()[0][:120],
            }
            if artifact is not None:
                text += f" — full log: {artifact}"
            logger.warning(text)

        try:
            # errors="replace": fit-params logs can carry non-UTF-8 bytes
            # (tokenizer dumps, control chars); strict decoding would raise
            # UnicodeDecodeError inside subprocess itself.
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 errors="replace", timeout=60)
        except subprocess.TimeoutExpired:
            failed("timeout")
            return None
        except FileNotFoundError:
            failed("binary-missing", detail=f"not found: {fit_bin}")
            return None
        except Exception:
            failed("launch-failed", detail=traceback.format_exc())
            return None

        parsed = parse_fit_log(out.stdout + "\n" + out.stderr,
                               prefer_host=self.model.on_cpu)
        if parsed is not None:
            self._cache[cache_key] = parsed
            return parsed

        if out.returncode != 0:
            failed("crash", rc=out.returncode,
                   stdout=out.stdout[:_FIT_LOG_CAP],
                   stderr=out.stderr[:_FIT_LOG_CAP])
        else:
            preview = "\n".join(out.stdout.splitlines()[:3])
            failed("unparseable", rc=out.returncode,
                   stdout=out.stdout[:_FIT_LOG_CAP],
                   stderr=out.stderr[:_FIT_LOG_CAP], detail=preview)
        return None

    def _record_fit_failure(
        self,
        *,
        label: str,
        cmd: list[str],
        outcome: str,
        cache_type: str,
        parallel: int,
        fit_ctx: int | None,
        llama_args: str,
        rc: int | None = None,
        stdout: str = "",
        stderr: str = "",
        detail: str = "",
    ) -> Path | None:
        """Persist everything a later diagnosis of a failed run needs.

        fit-params reports its cause on stderr and exits 1, so the exit code
        alone throws the cause away.  The artifact keeps argv, the model
        facts and the whole log; one journal row indexes it.  Best effort:
        failing to record must never mask the measurement failure.
        """
        model_path = str(self.model.gguf_path or "")
        size = arch = ""
        try:
            if self.model.gguf_path is not None:
                size = f"{self.model.gguf_path.stat().st_size} bytes"
                arch = str(ggufmeta.read_metadata(self.model.gguf_path)
                           .get("general.architecture", ""))
        except Exception:
            pass
        try:
            fit_stat = Path(cmd[0]).stat()
            bin_facts = (f"{cmd[0]} ({fit_stat.st_size} bytes, "
                         f"mtime {int(fit_stat.st_mtime)})")
        except OSError:
            bin_facts = cmd[0]
        header = [
            f"ts: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
            f"label: {label}",
            f"model: {model_path}",
            f"arch: {arch}",
            f"size: {size}",
            f"backend: {self.model.backend}",
            f"device: {'cpu' if getattr(self.model, 'on_cpu', False) else 'gpu'}",
            f"cache_type: {cache_type}",
            f"parallel: {parallel}",
            f"ctx: {fit_ctx}",
            f"llama_args: {llama_args}",
            f"outcome: {outcome}",
            f"exit: {rc}" + (f" ({_signal_name(rc)})" if _signal_name(rc) else ""),
            f"fit_bin: {bin_facts}",
            f"cwd: {os.getcwd()}",
            f"argv: {shlex.join(cmd)}",
        ]
        body = [
            f"--- stdout ({len(stdout)} bytes) ---", stdout,
            f"--- stderr ({len(stderr)} bytes) ---", stderr,
            "--- detail ---", detail,
        ]
        stamp = time.strftime("%Y%m%dT%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "model"
        artifact: Path | None = (gpu_state.cache_dir() / _FIT_FAILURE_DIR
                                 / f"{stamp}-{os.getpid()}-{slug}-{outcome}.log")
        try:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text("\n".join(header + body) + "\n")
        except OSError:
            logger.warning("could not write fit-params failure artifact",
                           exc_info=True)
            artifact = None
        gpu_state.journal({
            "mode": "fit", "model": label, "path": model_path,
            "cache_type": cache_type, "parallel": parallel, "ctx": fit_ctx,
            "args": llama_args, "outcome": outcome, "exit": rc,
            "stderr_tail": _tail(stderr, 5),
            "artifact": str(artifact) if artifact is not None else None,
        })
        return artifact

    # ── serve-shaped llama-server measurement ──

    def _mtp_measure_flags(self) -> list[str]:
        """Speculative-decode flags mirroring the serve emission exactly."""
        mtp_on, n_max = self.model._mtp_info()
        if not mtp_on:
            return []
        spec_type = self.model.frontmatter.get("mtp_spec_type", _MTP_SPEC_TYPE)
        companion = self.model.mtp
        if companion is None and self.model.frontmatter.get("speculative"):
            return []  # declared companion missing: serve skips MTP too
        flags = ["--spec-type", str(spec_type),
                 "--spec-draft-n-max", str(n_max)]
        if companion is not None and companion.gguf_path:
            flags += ["--spec-draft-model", str(companion.gguf_path)]
        return flags

    def _run_measure_server(
        self,
        server_bin: str,
        cache_type: str,
        ctx: int,
        parallel: int,
        llama_args: str,
    ) -> dict[str, float] | None:
        """One serve-shaped llama-server run → device buffer MiB, or None.

        Flags mirror what the emitted command will run with (cache types,
        all layers on the device pin the serve uses, MTP draft, the
        profiles global args — flash attention and the resolved batch keys —
        plus the role flags), because compute and recurrent-state
        allocations depend on them.  A ``device: cpu``
        model measures its host shape: ``--n-gpu-layers 0`` and the
        host-side buffers as the returned truth — the device-spill check
        below would reject every such run as host-KV spill.

        Guardrails (2026-09-07 contamination post-mortem): the pre-flight
        refuses to measure beside a running llama process; the child
        runs in its own process group and dies on every exit path; a hung
        load is abandoned at the stall window, not the full timeout; and
        a run whose weights/KV/RS spilled to host-visible memory is
        rejected (its device sums undercount the truth).  Every run is
        journaled.
        """
        shape = shape_key(llama_args)
        on_cpu = bool(self.model.on_cpu)
        cache_key = ("serve", on_cpu, cache_type, ctx, parallel, shape)
        if cache_key in self._serve_cache:
            return self._serve_cache[cache_key]

        if self.model.gguf_path is None:
            return None
        running = gpu_state.llama_processes()
        if running:
            self._warn_once(
                "VRAM measurement refused for %s — llama processes already "
                "running: %s", self.model.stem, "; ".join(running[:3]))
            gpu_state.journal({"mode": "serve", "model": self.model.stem,
                               "outcome": "refused-processes"})
            return None

        cmd = [
            str(server_bin), "-m", str(self.model.gguf_path),
            "-c", str(ctx), "--parallel", str(parallel),
            "--cache-type-k", cache_type, "--cache-type-v", cache_type,
            "--port", str(_free_port()), "-lv", "5",
        ]
        # Device pin: all layers onto the GPU for the VRAM shape; the
        # CPU shape pins 0 spelled as the serve emission
        # (llama_server.py).  A shape that already carries the pin is
        # not duplicated.
        if on_cpu:
            if not _NGL_SHAPE_RE.search(shape):
                cmd += ["--n-gpu-layers", "0"]
        elif not _NGL_SHAPE_RE.search(shape):
            cmd += ["-ngl", "999"]
        cmd += self._mtp_measure_flags()
        cmd += shlex.split(shape)
        # Line-buffered stdout even redirected to a file: the stall
        # window reads log growth, and block buffering hides it during
        # the multi-minute load (false stalls on platter models).
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", "-eL"] + cmd

        logger.info("measuring VRAM: %s via llama-server (ctx=%d, p=%d)",
                    self.model.stem, ctx, parallel)
        started = time.monotonic()
        proc: subprocess.Popen | None = None
        outcome, spill, text = "launch-failed", 0.0, ""
        buffers: dict[str, float] | None = None
        with tempfile.NamedTemporaryFile(
                "w+b", suffix=".log", prefix="lp-measure-") as tf:
            try:
                proc = subprocess.Popen(cmd, stdout=tf,
                                        stderr=subprocess.STDOUT,
                                        start_new_session=True)
            except (OSError, ValueError) as e:
                self._warn_once("llama-server measurement: cannot launch %s: %s",
                                server_bin, e)
            else:
                try:
                    outcome = _wait_ready(
                        proc, tf, _MEASURE_READY.encode("ascii", "ignore"),
                        _MEASURE_TIMEOUT_S, _MEASURE_STALL_S)
                    if outcome == "ready":
                        tf.seek(0)
                        text = tf.read().decode("utf-8", errors="replace")
                finally:
                    # Our child, our kill — on every exit path, always.
                    if proc.poll() is None:
                        gpu_state.kill_process_group(proc)
                    else:
                        proc.wait()
        if outcome == "ready":
            if on_cpu:
                # Host truth: every buffer lands on the CPU backend, so the
                # device-shaped spill check (host KV = capacity defect)
                # would reject the run by construction.
                spill = 0.0
                buffers = parse_host_buffers(text)
                self._serve_cache[cache_key] = buffers
                outcome = "ok"
            else:
                spill = parse_spill_mib(text)
                if spill <= _KV_SPILL_TOLERANCE_MIB:
                    buffers = parse_device_buffers(text)
                    self._serve_cache[cache_key] = buffers
                    outcome = "ok"
                else:
                    outcome = "spill"
        gpu_state.journal({
            "mode": "serve", "model": self.model.stem, "ctx": ctx,
            "parallel": parallel,
            "pid": proc.pid if proc is not None else None,
            "outcome": outcome, "spill_mib": round(spill, 1),
            "dur_s": round(time.monotonic() - started, 1),
        })
        if buffers is None:
            self._warn_once(
                "llama-server measurement for %s (ctx=%d, p=%d) failed: %s",
                self.model.stem, ctx, parallel, outcome)
        return buffers

    def _weight_mib(self, fit_model: int) -> int:
        """Weight term: the larger of fit-params' header estimate and the
        GGUF's on-disk tensor bytes.

        ``llama-fit-params`` reports a header-derived *logical* size that
        drops layers it does not count — baked-in MTP/nextn heads and the
        CPU-mapped split — so it under-reports the real weight buffer by
        ~1.3 GB on such models (measured: fit 18569 vs real 19899.31 MiB on
        Dirk).  The GGUF tensor footprint is what the loader actually maps,
        so it is the term to trust; the header estimate stays as a floor for
        files whose header cannot be walked.
        """
        if self.model.gguf_path is not None:
            tensor_bytes = ggufmeta.gguf_tensor_bytes(self.model.gguf_path)
            if tensor_bytes is not None:
                return max(fit_model, tensor_bytes // (1024 * 1024))
        return fit_model

    def _measure_affine_trio(
        self,
        design: int,
        cache_type: str,
        llama_args: str,
        source: str,
        fit_bin: str,
    ) -> FitParams | None:
        """Fit ``(model, c, D, compute)`` from the fit-params trio.

        A trio with zero KV and zero RS at every point is an encoder-only
        pooling arch: it allocates no KV pool, and it serves one fixed
        window at parallel 1, so the single design point is exact
        (``c = D = 0``).  Any recurrent-state or negative KV signal keeps
        the old refusal.
        """
        r1 = self.fit_params(fit_bin=fit_bin, fit_ctx=design,
                             cache_type=cache_type, parallel=1,
                             llama_args=llama_args)
        r2 = self.fit_params(fit_bin=fit_bin, fit_ctx=design,
                             cache_type=cache_type, parallel=2,
                             llama_args=llama_args)
        r3_ctx = max(design // 2, 1)
        r3 = self.fit_params(fit_bin=fit_bin,
                             fit_ctx=r3_ctx,
                             cache_type=cache_type, parallel=1,
                             llama_args=llama_args)
        if r1 is None or r2 is None or r3 is None \
                or design - r3_ctx <= 0:
            return None
        if (r1["kv"] == 0 and r2["kv"] == 0 and r3["kv"] == 0
                and r1["rs"] == 0 and r3["rs"] == 0):
            compute_mib = int(r1["compute"]) if r1.get("compute") else int(
                max(r1["compute"], r2["compute"], r3["compute"]))
            return FitParams(
                model_mib=self._weight_mib(int(r1["model"])),
                kv_per_token_mib=0.0,
                slot_mib=0.0,
                compute_mib=compute_mib,
                source=source,
                cache_type=cache_type,
                shape=shape_key(llama_args),
            )
        if r1["kv"] <= 0 or r3["kv"] <= 0:
            return None
        kv_per_token = (r1["kv"] - r3["kv"]) / (design - r3_ctx)
        if kv_per_token <= 0:
            return None
        pool1 = r1["kv"] + r1["rs"]
        slot_mib = max((r2["kv"] + r2["rs"]) - pool1, 0.0)
        compute_mib = int(r1["compute"]) if r1.get("compute") else int(
            max(r1["compute"], r2["compute"], r3["compute"]))
        return FitParams(
            model_mib=self._weight_mib(int(r1["model"])),
            kv_per_token_mib=kv_per_token,
            slot_mib=slot_mib,
            compute_mib=compute_mib,
            source=source,
            cache_type=cache_type,
            shape=shape_key(llama_args),
        )

    def _fit_params_serve(
        self,
        fit_bin: str,
        cache_type: str,
        llama_args: str = "",
        *,
        apply_corrections: bool = True,
    ) -> FitParams | None:
        """Serve-shaped estimate from the fast fit-params trio.

        ``c`` and ``D`` are exact (derived from pool lines); ``model`` and
        ``compute`` come from fit-params and are unsound until a
        ``--probe-memory`` run persists a ``llama-server`` block.
        ``apply_corrections=False`` is the probe's own estimate: it must be
        the uncorrected trio, or its delta would fold in the previous row.
        """
        params = self._measure_affine_trio(self._design_ctx(), cache_type,
                                           llama_args, source="fit-estimate",
                                           fit_bin=fit_bin)
        if params is None:
            return None
        if not apply_corrections:
            return params
        mtp_on = self.model.mtp_baked_in
        key = f"{self.model.arch}|{cache_type}|{int(mtp_on)}"
        quiet = (bool(self.model.on_cpu)
                 or self.model.serves_endpoint(EMBEDDINGS)
                 or self.model.serves_endpoint(RERANK))
        row = _load_corrections().get(key)
        shape = shape_key(llama_args)
        if not quiet and isinstance(row, dict) and (
                "shape" not in row or row.get("shape") == shape):
            params = _apply_correction(params, row, key)
        elif quiet:
            if self.model.on_cpu:
                logger.debug("%s: no correction applied to the host estimate",
                             self.model.stem)
            else:
                logger.debug("%s: estimate uncorrected (arch %r is not "
                             "calibratable by --probe-memory)",
                             self.model.stem, self.model.arch)
        elif key not in _CORR_WARNED:
            _CORR_WARNED.add(key)
            logger.warning("estimate uncorrected for arch %r (mtp=%s) — "
                           "--probe-memory %s calibrates",
                           self.model.arch, mtp_on, self.model.arch)
        return params

    def _fit_params_compute(self, fit_bin: str, cache_type: str,
                            llama_args: str = "") -> int | None:
        """Measure only the shape-bound compute term.

        The invariant terms (model, c, D) are reused from the saved block, so
        a batch/flash change costs one ``llama-fit-params`` run instead of
        the whole trio.  The compute buffer is largest at the design context
        (p=1), which is the max the trio's three-run max would return.
        """
        r = self.fit_params(fit_bin=fit_bin, fit_ctx=self._design_ctx(),
                            cache_type=cache_type, parallel=1,
                            llama_args=llama_args)
        if r is None:
            return None
        return int(r["compute"])

    def _fit_params_fast(self, cache_type: str, fit_bin: str,
                         llama_args: str = "") -> FitParams | None:
        """Transient fit-params trio — the uncalibrated approximation.

        Used only when the serve-shaped measurement is impossible (no
        usable GPU at pack time).  The numbers miss the MTP draft and
        the allocator-level terms, so they are never persisted: the next
        run re-attempts the calibrated measurement.
        """
        return self._measure_affine_trio(self._design_ctx(), cache_type,
                                         llama_args, source="fit-params",
                                         fit_bin=fit_bin)

    # ── static params (model_mib, kv_per_token_mib, slot_mib, compute_mib) ──

    def fit_params_static(
        self,
        fit_bin: str,
        cache_type: str = "q8_0",
        llama_args: str = "",
        allow_cpu: bool = False,
    ) -> FitParams | None:
        """Affine constants via the measurement ladder; SPEC §Measurement via `llama-fit-params`."""
        if self.model.backend in FIXED_OVERHEAD_BACKENDS:
            # Fixed-overhead backends are sized from file size + a fixed
            # buffer (effective_static); CPU-served models are not
            # VRAM-bound.  Neither has meaningful FitParams.
            return None
        if getattr(self.model, "on_cpu", False) and not allow_cpu:
            # CPU-served models are not VRAM-bound (see allow_cpu).  This
            # guard must precede the cache read: a host-RAM measurement
            # (allow_cpu=True, the CPU budget) caches the same quad, and
            # returning it here would charge a CPU-served model VRAM again.
            return None
        shape = shape_key(llama_args)
        if (cache_type, shape) in self._static_cache:
            return self._static_cache[(cache_type, shape)]

        # 1. Saved values from frontmatter (legacy fit-params blocks and
        #    wrong-shape blocks are rejected by FitParams.from_dict and
        #    re-measured).  A valid block living under a legacy key is
        #    rewritten under ``derived:`` — the label is the documentation.
        #    ``--remeasure`` skips this path entirely.
        saved = None if self.remeasure else self.saved_for(cache_type, shape)
        if saved is not None:
            from llama_packer.model import MEASURED_KEY
            if MEASURED_KEY not in self.model.frontmatter:
                self._persist(saved)
            self._static_cache[(cache_type, shape)] = saved
            return saved

        # 1b. The saved block's shape does not match (batch/flash changed).
        #     Its invariant terms (model, c, D) are flag-independent, so reuse
        #     them and measure only the shape-bound compute term — one
        #     fit-params run instead of the whole trio.
        if not self.remeasure:
            raw = self.model.measured_block()
            inv = FitParams.invariant_from_dict(raw, cache_type) \
                if raw is not None else None
            if inv is not None:
                comp = self._fit_params_compute(fit_bin, cache_type, llama_args)
                if comp is not None:
                    saved = FitParams(
                        model_mib=inv[0], kv_per_token_mib=inv[1],
                        slot_mib=inv[2], compute_mib=comp,
                        source=inv[3], cache_type=cache_type, shape=shape)
                    self._persist(saved)
                    self._static_cache[(cache_type, shape)] = saved
                    return saved

        # 2. vLLM backends: estimate from the HF repo (vllm-memory-estimator)
        #    or a local safetensors header — the server measures GGUF only.
        if self.model.backend in VLLM_BACKENDS:
            params = self._fit_params_vllm(cache_type)
            if params is not None:
                self._static_cache[(cache_type, shape)] = params
                self._persist(params)
            return params

        # 3. Fast serve-shaped estimate (fit-params + arch corrections) —
        #    normal runs never start a server.
        params = self._fit_params_serve(fit_bin, cache_type, llama_args)
        if params is not None:
            self._static_cache[(cache_type, shape)] = params
            self._persist(params)
            return params

        # 4. Plain fit-params pair as a transient fallback (no corrections;
        #    never persisted — the next run retries the calibrated path).
        params = self._fit_params_fast(cache_type, fit_bin, llama_args)
        if params is not None:
            self._warn_once(
                "%s: llama-server measurement unavailable; using the "
                "fit-params approximation (not persisted)", self.model.stem)
            self._static_cache[(cache_type, shape)] = params
            return params

        # 5. Try safetensors estimation fallback
        params = self._estimate_safetensors(cache_type, self._design_ctx())
        if params is not None:
            self._static_cache[(cache_type, shape)] = params
            self._persist(params)
        return params

    def _fit_params_vllm(
        self, cache_type: str,
    ) -> FitParams | None:
        """Estimate VRAM constants for a vLLM-served model.

        Sources, in order:
        1. ``vllm-memory-estimator`` on the HF repo (accurate; reuses vLLM's
           own config/KV-cache logic) — requires ``hf_repo`` and the package.
           vLLM's paged KV pool is shared, so there is no llama.cpp-style
           per-slot recurrent term; the fixed ``_VLLM_PER_SEQ_MIB`` prices
           CUDA-graph/scheduler growth per active sequence (the estimator's
           own overhead is measured at one active sequence).
        2. local ``.safetensors`` header estimate (``utils.estimate_safetensors``).

        Returns None when neither is available (no estimator, no local file):
        the caller then sizes the model to its declared context and lets vLLM's
        own startup profiling bound the actual allocation.
        """
        design = self._design_ctx()
        if self.model.hf_repo:
            est = vllm_estimate.estimate_vllm(
                self.model.hf_repo, design,
                max_active_seqs=1, cache_type=cache_type,
            )
            if est is not None:
                model_mib, kv_per_token, compute_mib = est
                return FitParams(
                    model_mib=model_mib,
                    kv_per_token_mib=kv_per_token,
                    slot_mib=_VLLM_PER_SEQ_MIB,
                    compute_mib=compute_mib,
                    source="vllm-estimate",
                    cache_type=cache_type,
                )
        if self.model.gguf_path and str(self.model.gguf_path).endswith(".safetensors"):
            return self._estimate_safetensors(cache_type, design)
        return None

    def _estimate_safetensors(
        self, cache_type: str, design: int,
    ) -> FitParams | None:
        """Estimate FitParams from safetensors header (fallback for non-GGUF).

        Header numbers come from the canonical file instance (parsed once
        per process); the per-cache-type derivation below stays local.
        The header gives only a per-token KV number — the per-slot term is
        unknown and conservatively zero.
        """
        assert self.model.gguf_path is not None
        if not str(self.model.gguf_path).endswith(".safetensors"):
            return None

        try:
            nums = self.model.safetensors_numbers(cache_type)
        except Exception as e:
            self._warn_once(
                "fit-params failed and safetensors estimate unavailable "
                "for %s: %s", self.model.stem, e,
            )
            return None
        if nums is None:
            self._warn_once(
                "fit-params failed and safetensors estimate unavailable "
                "for %s", self.model.stem,
            )
            return None
        self._warn_once(
            "fit-params failed for %s; estimating VRAM from safetensors header",
            self.model.stem,
        )

        est_model_mib, est_kv_per_token_mib = nums
        compute_mib = int(0.02 * est_model_mib) + 128
        return FitParams(
            model_mib=est_model_mib,
            kv_per_token_mib=est_kv_per_token_mib,
            slot_mib=0.0,
            compute_mib=compute_mib,
            source="safetensors-estimate",
            cache_type=cache_type,
        )

    # ── companion measurement / estimation ──

    def _companion_fit(
        self,
        companion: "Model",
        main_fp: FitParams | None,
        cache_type: str = "q8_0",
        is_mmproj: bool = False,
    ) -> tuple[int, float, float, int] | None:
        """Estimate a companion (mmproj or MTP draft) affine VRAM constants.

        Returns (model_mib, kv_per_token_mib, slot_mib, compute_mib).
        Companion GGUFs cannot be measured by llama-fit-params — mmproj fails
        to load as a standalone model and MTP draft heads abort on a missing
        ``ctx_other`` — so the binary is not even attempted; instead VRAM is
        estimated directly from the file size, with the MTP draft's affine
        terms scaled from the main model.  This avoids launching a subprocess
        that would only crash (SIGABRT).  Results are cached per companion.
        """
        cache_key = ("companion", companion.stem, cache_type, is_mmproj)
        if cache_key in self._companion_cache:
            return self._companion_cache[cache_key]

        size_mb = utils.get_model_size_mb(str(companion.gguf_path))
        if is_mmproj:
            # The projection has no KV cache: weight + fixed compute only,
            # independent of context and slots.
            params = (size_mb, 0.0, 0.0, _MMPROJ_COMPUTE_MB)
        elif main_fp is not None and main_fp.kv_per_token_mib > 0 \
                and main_fp.model_mib > 0:
            # The draft holds its own KV cache that scales with context, so
            # both affine terms scale from the main model by relative size,
            # padded by a safety factor so the estimate errs on reserving more.
            ratio = (size_mb / main_fp.model_mib) * _DRAFT_CTX_SAFETY
            params = (size_mb,
                      main_fp.kv_per_token_mib * ratio,
                      main_fp.slot_mib * ratio,
                      _DRAFT_COMPUTE_MB)
        else:
            params = (size_mb, 0.0, 0.0, _DRAFT_COMPUTE_MB)
        msg = f"companion {companion.stem} VRAM estimated from file size (fit-params cannot measure mmproj/MTP)"
        if msg not in self._logged:
            self._logged.add(msg)
            logger.info(msg)

        self._companion_cache[cache_key] = params
        return params

    def effective_static(
        self,
        fit_bin: str,
        cache_type: str = "q8_0",
        design_ctx: int | None = None,
        include_mmproj: bool = True,
        include_draft: bool = True,
        llama_args: str = "",
        allow_cpu: bool = False,
    ) -> tuple[int, float, float, int] | None:
        """Combined quad with companions folded; SPEC §Companion (mmproj / MTP) VRAM accounting."""
        cache_key = ("effective", cache_type, include_mmproj, include_draft,
                     llama_args)
        if cache_key in self._effective_cache:
            return self._effective_cache[cache_key]

        # Fixed-overhead backends (sd-server diffusion, whisper-server s2t):
        # VRAM = weights (file size, 0 when baked into a container image) + a
        # fixed runtime buffer, no KV terms.  These are excluded
        # from the shared chat matrix, so precise factors are irrelevant;
        # solve_context returns design_ctx when kv_per_token_mib==0.
        if self.model.backend in FIXED_OVERHEAD_BACKENDS:
            # Operator-pinned total VRAM (`vram_mb` in the sidecar) is the
            # sizing: it *is* the fixed overhead, no measurement or estimate.
            pin = self.model.frontmatter.get("vram_mb")
            if pin is not None:
                try:
                    pinned = int(pin)
                except (TypeError, ValueError):
                    pinned = 0
                    self._warn_once(
                        "vram_mb: %s: %r is not an integer; ignoring",
                        self.model.stem, pin)
                if pinned > 0:
                    return (pinned, 0.0, 0.0, 0)
            main_mb = 0
            try:
                if self.model.gguf_path and self.model.gguf_path.is_file():
                    main_mb = utils.get_model_size_mb(str(self.model.gguf_path))
            except OSError:
                main_mb = 0
            params = (main_mb, 0.0, 0.0,
                      _FIXED_COMPUTE_MB.get(self.model.backend, _SD_COMPUTE_MB))
            self._effective_cache[cache_key] = params
            return params

        main = self.fit_params_static(fit_bin, cache_type=cache_type,
                                       llama_args=llama_args,
                                       allow_cpu=allow_cpu)
        if main is None:
            return None

        # vLLM serves safetensors from an HF repo — vision/draft companions are
        # baked into the repo, not separate GGUF files, so nothing to fold in.
        if self.model.backend in VLLM_BACKENDS:
            params = (main.model_mib, main.kv_per_token_mib, main.slot_mib,
                      main.compute_mib)
            self._effective_cache[cache_key] = params
            return params

        model_mib = main.model_mib
        kv_per_token = main.kv_per_token_mib
        slot_mib = main.slot_mib
        compute_mib = main.compute_mib

        if include_draft and main.source != "llama-server" and self.model.mtp \
                and self.model.mtp.gguf_path:
            draft = self._companion_fit(self.model.mtp, main,
                                        cache_type=cache_type)
            if draft:
                model_mib += draft[0]
                kv_per_token += draft[1]
                slot_mib += draft[2]
                compute_mib += draft[3]

        if include_mmproj and self.model.mmproj and self.model.mmproj.gguf_path:
            proj = self._companion_fit(self.model.mmproj, main,
                                       cache_type=cache_type,
                                       is_mmproj=True)
            if proj:
                model_mib += proj[0]
                kv_per_token += proj[1]
                slot_mib += proj[2]
                compute_mib += proj[3]

        params = (model_mib, kv_per_token, slot_mib, compute_mib)
        self._effective_cache[cache_key] = params
        return params

    # ── context calculation ──

    def solve_context(
        self,
        vram_total_mb: int,
        fit_bin: str,
        parallel: int = 1,
        spare_mb: int = 0,
        include_mmproj: bool = True,
        include_draft: bool = True,
        cache_type: str = "q8_0",
        design_ctx: int | None = None,
        reserve_mib: int = allocation.vram_reserve_mib(
            allocation.bucket_other_use_mib()),
        llama_args: str = "",
    ) -> int:
        """Per-slot context for this VRAM; SPEC §Context calculation formula.

        ``reserve_mib`` is the resolved VRAM reserve (other-use plus margin);
        a host-RAM serving ignores it.  The default is the static bucket
        estimate for direct callers; the Planner passes its resolved reserve.
        """
        # Each solve reports its own budget: clear the gating flags so a
        # tight group's verdict does not leak into a looser group's plan.
        self.over_budget_reason = None
        self.vram_squeezed = False

        reserve = 0 if self.model.on_cpu else reserve_mib
        available = vram_total_mb - reserve - spare_mb

        if available <= 0:
            self.over_budget_reason = (
                f"VRAM budget exhausted: {int(available)} MiB available "
                f"(total {vram_total_mb} - reserve {reserve} - spare "
                f"{spare_mb})")
            logger.warning("available VRAM <= 0 for %s (spare=%d)",
                           self.model.stem, spare_mb)
            return _MIN_CTX_SIZE

        design = design_ctx if design_ctx is not None else self._design_ctx()

        # Try saved or compute combined static params (main + companions)
        static = self.effective_static(
            fit_bin, cache_type=cache_type,
            design_ctx=design, include_mmproj=include_mmproj,
            include_draft=include_draft, allow_cpu=True,
            llama_args=llama_args,
        )

        if static is None:
            # No estimate source worked (fit-params broken, no safetensors
            # header, no vLLM estimator). Never crash the pack: size to the
            # design context and flag the model unestimated — the planner
            # serves it at its minimum useful context and matrix
            # participants get a conservative largest-measured reserve.
            if self.unestimated_reason is None:
                self.unestimated_reason = ESTIMATE_ERROR_REASON
            ctx_short = (f"{design // 1024}k" if design % 1024 == 0
                         else str(design))
            dev = "CPU" if self.model.on_cpu else f"GPU{self.model.device or 0}"
            fail = self._last_fit_failure
            if fail:
                code = (fail["rc"] if fail["rc"] is not None
                        else fail["outcome"])
                detail = f"fit-params -> {code}: {fail['brief']}"
            else:
                detail = "no estimate"
            self._warn_once(
                "%s probe failed for %s: %s; serving at %s context "
                "(no VRAM estimate). Check fit-params logs in "
                "~/.cache/llama-packer/fit-params-failures/ or run "
                "`llama-packer --check -V`",
                dev, self.model.stem, detail, ctx_short)
            return design

        model_mib, kv_per_token, slot_mib, compute_mib = static
        remaining = available - model_mib - compute_mib
        if remaining < 0 or (remaining == 0 and kv_per_token > 0):
            self.over_budget_reason = (
                f"weights + compute need {int(model_mib + compute_mib)} MiB, "
                f"only {int(available)} MiB budgeted (VRAM {vram_total_mb} - "
                f"reserve {reserve} - spare {spare_mb})")
            logger.warning(
                "%s: weights + compute need %d MiB, only %d MiB budgeted "
                "(VRAM %d - reserve %d - spare %d) — model cannot load",
                self.model.stem, int(model_mib + compute_mib),
                int(available), vram_total_mb, reserve, spare_mb)
            return _MIN_CTX_SIZE

        # Image token budget: image tokens are ordinary tokens inside the
        # slot's context (no VRAM beyond it), but a max-size image must *fit*
        # in each slot — the per-slot context is never allowed to drop below
        # image_max_tokens when the budget affords it.
        img_floor = self._image_floor_tokens(include_mmproj)

        # If design context fits, use it (capped by sidecar context_length)
        design_cost = (kv_per_token * design + slot_mib) * parallel
        if design_cost <= remaining:
            sidecar_ctx = self._sidecar_ceiling()
            ctx = min(design, sidecar_ctx) if sidecar_ctx is not None else design
            return self._raise_to_image_floor(ctx, img_floor, cap=ctx,
                                              affordable=ctx)

        # Design context does not fit: serve smaller and tell the planner
        # (the emitted description gets an over-budget note).
        self.vram_squeezed = True

        # Solve the affine equation for the per-slot context
        if kv_per_token <= 0:
            return _MIN_CTX_SIZE
        max_ctx = int((remaining - slot_mib * parallel)
                      / (kv_per_token * parallel))
        if max_ctx < _MIN_CTX_SIZE:
            # It loads, but not at a context worth serving. Clamping *up* to
            # _MIN_CTX_SIZE emits an entry asking for more VRAM than
            # remains -- the one failure this tool exists to prevent -- and
            # _auto_parallel reads that clamped value as feasible, so the
            # flaw propagates into slot choice. Overbudget instead: the
            # planner retries text-only, then omits the stem. A model not
            # fitting is ordinary (--spare 24G leaves most of the fleet
            # unable to run, and emitting what fits is the whole point);
            # emitting a config that cannot load is not.
            self.over_budget_reason = (
                f"weights + {parallel} slot(s) leave {int(remaining)} MiB, "
                f"which buys {max_ctx} context tokens — below the "
                f"{_MIN_CTX_SIZE} minimum")
            # One rejected slot count, not a verdict on the model: the
            # planner may still find a feasible one. The caller reports the
            # model only when no candidate fits.
            logger.info("%s: %s", self.model.stem, self.over_budget_reason)
            return 0
        ctx = (max_ctx // _CTX_ROUND_TO) * _CTX_ROUND_TO
        ctx = max(ctx, _MIN_CTX_SIZE)
        # The sidecar's context_length is an operator ceiling, and it binds
        # here exactly as it does when the design context fits. Without this
        # the two branches disagree: the same model with the same sidecar
        # got 32768 when it fit and 98304 when VRAM forced the squeeze, and
        # _bounded_ctx's own clamp could not recover it because the caller
        # passes design_context (the GGUF architectural max, which prefers
        # the header over the sidecar) as the cap.
        sidecar_ctx = self._sidecar_ceiling()
        if sidecar_ctx is not None:
            ctx = min(ctx, sidecar_ctx)
        return self._raise_to_image_floor(ctx, img_floor,
                                          cap=max_ctx, affordable=max_ctx)

    def _sidecar_ceiling(self) -> int | None:
        """The sidecar's declared ``context_length``, if it declares one.

        Read from frontmatter rather than :attr:`design_context` on purpose:
        design_context prefers the GGUF header's architectural maximum, which
        is a capability ceiling, not an operator decision. These differ --
        a model trained at 128k and shipped with ``context_length: 32768``
        in its sidecar means it.
        """
        value = self.model.frontmatter.get("context_length")
        if value is None:
            return None
        try:
            value = int(value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _image_floor_tokens(self, include_mmproj: bool) -> int:
        """Per-slot token floor that must stay reservable for image + answer.

        The floor is the image's own token budget plus a reserve for the
        model to answer in: an entry sized to exactly the image budget could
        see the picture and then have nothing left to describe it with.

        The image budget comes from ``min_image_megapixels`` — the operator's
        resolution knob, converted through the projector geometry — when it
        can be honoured, else from the legacy ``image_max_tokens`` cap.
        Applies to both mmproj and native vision models: a declared image
        budget is itself the indicator that the model processes images.
        """
        if not include_mmproj:
            return 0
        image = self.model.min_image_tokens
        if image is None:
            image = self.model.image_max_tokens
        if not image:
            return 0
        cap = self.model.image_max_tokens
        if cap is not None and image > cap:
            image = cap
        return image + self.model.image_output_reserve_tokens

    def _raise_to_image_floor(
        self, ctx: int, floor: int, cap: int, affordable: int,
    ) -> int:
        """Raise ``ctx`` to the image token floor within cap/affordability.

        ``cap`` bounds the raise by the declared/architectural context;
        ``affordable`` by what the VRAM budget supports. When the floor
        exceeds what is available the request is logged (once) and the
        context is left unchanged — an oversized image then overflows and
        fails at request time instead of the server failing at load time.
        """
        if floor <= 0 or ctx >= floor:
            return ctx
        target = min(floor, cap, affordable)
        if target > ctx:
            if target < floor:
                self._warn_once(
                    "image tokens: %s: image_max_tokens budget %d per slot "
                    "exceeds the affordable context %d; raised ctx to %d, "
                    "large images may still not fit",
                    self.model.stem, floor, affordable, target)
            return target
        self._warn_once(
            "image tokens: %s: image_max_tokens budget %d per slot exceeds "
            "the solved context %d (affordable %d); large images may not fit",
            self.model.stem, floor, ctx, affordable)
        return ctx

    # ── helpers ──

    def _warn_once(self, msg: str, *args: object) -> None:
        """Log a warning once per process (deduplicated by formatted message)."""
        text = msg % args if args else msg
        if text not in self._logged:
            self._logged.add(text)
            logger.warning(text)

    def _design_ctx(self) -> int:
        """Design context: GGUF architectural max > sidecar > default."""
        return self.model.design_context

    def _persist(self, params: FitParams) -> None:
        """Persist measured VRAM constants via the single sidecar writer.

        Delegates to :meth:`Model.persist_measured` — the only place that
        writes the dynamic ``derived:`` branch.
        """
        self.model.persist_measured(params.to_dict())
