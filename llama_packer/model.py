"""Model class representing a language model with companions and VRAM calculations."""

from __future__ import annotations

import copy
import fnmatch
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import yaml

from llama_packer import ggufmeta, ids, utils
from llama_packer.endpoints import CHAT
from llama_packer.consts import (
    _DEFAULT_CONTEXT_LENGTH,
    _DEFAULT_IMAGE_OUTPUT_RESERVE,
    _DIFFUSION_ARCH_RES,
    _MIN_CTX_SIZE,
    _MTP_DRAFT_N_MAX,
    _MTP_DRAFT_P_MIN,
    _PIXELS_PER_MEGAPIXEL,
    _WEIGHT_SUFFIXES,
)
from llama_packer.backends import DEFAULT_BACKEND

if TYPE_CHECKING:
    from llama_packer.vram import VramBudget

# Text models with a sub-4k context ceiling are almost certainly mislabeled
# or corrupt GGUFs — one note per stem per process (design_context reads
# constantly).
_warned_sub4k: set[str] = set()

logger = logging.getLogger(__name__)


def _is_file_ref(ref) -> bool:
    """True for a usable file ref: a non-empty string, or a mapping with a
    non-empty string ``file`` (``{file:}`` ≡ the bare string; ``{hf_repo:,
    file:[, pick:]}`` names a hub file)."""
    if isinstance(ref, str):
        return bool(ref)
    if isinstance(ref, dict):
        name = ref.get("file")
        return isinstance(name, str) and bool(name)
    return False


def _ref_name(ref) -> str:
    """Display name of a file ref (for logs and filename stem checks)."""
    if isinstance(ref, dict):
        name = ref.get("file")
        return str(name) if isinstance(name, str) else str(ref)
    return str(ref)

# Frontmatter keys that are computed/derived rather than declared
_CL_RE = re.compile(r"^context_limit_\d+G$")

# The single dynamically generated sidecar branch. Machine-measured values
# (fit-params VRAM numbers, file intrinsics) are defined here and only here;
# everything else in the sidecar is authored. ``fit-params`` is the legacy
# name, still read as a fallback but never written.
MEASURED_KEY = "derived"

#: Stems whose ``derived:`` block was written back this run, so the CLI can
#: report that it touched the model tree rather than leaving it to a
#: per-model debug line nobody sees at default verbosity.
_PERSISTED: list[str] = []


def persisted_sidecars() -> list[str]:  # §SPEC_SPECIFICATION_SIDECARS
    """Stems whose measurement cache was written during this run."""
    return list(_PERSISTED)


def persisted_sidecars_reset() -> None:  # §SPEC_SPECIFICATION_SIDECARS
    """Clear the run counter (called once at the top of each pack)."""
    _PERSISTED.clear()

#: Sidecars whose frontmatter already failed a round-trip this run —
#: each repair-deserving defect is logged once, not once per persist call.
_SIDECA_PARSE_WARNED: set[str] = set()

# Older names for the same auto-generated branch, migrated on write.
_LEGACY_MEASURED_KEYS = ("fit-params", "measured")


class WeightFinder:  # §SPEC_SPECIFICATION_SIDECARS
    """Resolves file references against local dirs + the HF hub cache.

    The small dir-level helper behind :meth:`Model.from_ref` and the
    template/LoRA resolvers: exact lookups in anchor directories, snapshot
    selection, and snapshot filename matching. Snapshot listings are cached
    per directory mtime, so N models sharing one snapshot readdir it once.
    Tests replace this with a stub — callers take an optional ``finder``
    parameter defaulting to the global instance rather than touching the
    filesystem or ``utils`` directly.

    Two listings exist — weights-only and any-file — selected by the
    ``weights_only`` flag on the resolve methods. All matching funnels
    through :func:`utils.match_snapshot_paths`, so weight and template
    refs share selection semantics (single hit wins, ambiguity warns).
    """

    def __init__(self) -> None:
        self._snap_files: dict[str, tuple[int, list[str]]] = {}
        self._snap_all_files: dict[str, tuple[int, list[str]]] = {}

    def find_local(self, name: str, dirs: list[Path]) -> Path | None:
        """Exact *name* inside the first anchor dir holding it."""
        for d in dirs:
            candidate = d / name
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
        return None

    def snapshot_dir(self, repo: str, hf_home=None, mode: str | None = None) -> Path | None:
        """Snapshot dir for *repo* (None when not cached locally).

        *mode* selects the revision: None = legacy refs/main-first
        behavior, ``"newest"`` / ``"oldest"`` by snapshot mtime.
        """
        if mode is None:
            return utils.hf_snapshot_dir(repo, hf_home)
        return utils.hf_snapshot_dir(repo, hf_home, mode=mode)

    def _snapshot_listing(self, repo: str, hf_home, mode: str | None,
                          cache: dict[str, tuple[int, list[str]]],
                          list_fn) -> tuple[Path | None, list[str]]:
        """(snapshot dir, sorted snapshot-relative paths), cached by mtime."""
        snap = self.snapshot_dir(repo, hf_home, mode)
        if snap is None:
            return None, []
        try:
            mtime = os.stat(snap).st_mtime_ns
        except OSError:
            return snap, []
        hit = cache.get(str(snap))
        if hit is not None and hit[0] == mtime:
            return snap, hit[1]
        try:
            rels = list_fn(snap)
        except OSError:
            return snap, []
        cache[str(snap)] = (mtime, rels)
        return snap, rels

    def snapshot_files(self, repo: str, hf_home=None,
                       mode: str | None = None) -> tuple[Path | None, list[str]]:
        """(snapshot dir, sorted snapshot-relative weight paths).

        Relative paths span any depth (``model.gguf``,
        ``Subdir/model.gguf``); see :func:`utils.snapshot_weight_paths`.
        *mode* selects the snapshot revision (None = legacy refs/main-first).
        """
        return self._snapshot_listing(repo, hf_home, mode, self._snap_files,
                                      utils.snapshot_weight_paths)

    def snapshot_all_files(self, repo: str, hf_home=None,
                           mode: str | None = None) -> tuple[Path | None, list[str]]:
        """(snapshot dir, sorted snapshot-relative paths of *all* files).

        Same selection/caching as :meth:`snapshot_files` but unfiltered by
        suffix — templates, LoRAs, docs.
        """
        return self._snapshot_listing(repo, hf_home, mode,
                                      self._snap_all_files,
                                      utils.snapshot_all_paths)

    def snapshot_exact(self, repo: str, name: str, hf_home=None,
                       mode: str | None = None,
                       top_only: bool = False) -> Path | None:
        """Exact *name* inside the repo snapshot's weight index, or None.

        *name* may be a snapshot-relative path or a bare basename (a single
        hit wins; several warn and fail — ambiguity never resolves
        silently). With ``top_only=True`` only snapshot-root files are
        considered.
        """
        snap, rels = self.snapshot_files(repo, hf_home, mode)
        if snap is None:
            return None
        hits = utils.match_snapshot_paths(snap, rels, name, top_only)
        return utils.single_snapshot_hit(snap, hits, repo, name)

    def match_snapshot(self, repo: str, pattern: str, hf_home=None,
                       mode: str | None = None,
                       top_only: bool = False) -> list[Path]:
        """Weight-index files matching *pattern* (sorted).

        Matched against basenames at any depth (plus the relative path, so
        ``Subdir/*.gguf`` works). Callers decide ambiguity; most want a
        single hit (see :func:`utils.single_snapshot_hit`).
        """
        snap, rels = self.snapshot_files(repo, hf_home, mode)
        if snap is None:
            return []
        return [snap / r for r in
                utils.match_snapshot_paths(snap, rels, pattern, top_only)]

    def resolve_hf_file(self, repo: str, filename: str, hf_home=None,
                        mode: str | None = None,
                        top_only: bool = False) -> Path | None:
        """Resolve *filename* inside *repo*'s hub snapshot (any file kind).

        *filename* may be a snapshot-relative path (names one place), a
        bare basename, or a glob. With ``top_only=True`` only snapshot-root
        files are considered (warns when that empties the index).
        Ambiguity warns and returns None — never a silent first hit.
        """
        snap, rels = self.snapshot_all_files(repo, hf_home, mode)
        if snap is None:
            return None
        if top_only and not utils._top_level(rels):
            logger.warning("hf: %s in %s: no snapshot-root file matches "
                           "(pick includes 'top')", filename, repo)
            return None
        hits = utils.match_snapshot_paths(snap, rels, filename, top_only)
        return utils.single_snapshot_hit(snap, hits, repo, filename)

    def resolve_path(self, ref: str | dict, *, anchors: list[Path] | None = None,
                     repo: str | None = None, hf_home=None,
                     pick=None, weights_only: bool = False) -> Path | None:
        """Resolve any file ref to an absolute path, or None.

        *ref* is a string (absolute path, anchor-relative path, bare local
        name, ``hub:org/repo:file`` hub ref, or — when a repo is known — a
        snapshot filename/glob) or a mapping (``{file:}`` ≡ the bare string;
        ``{hf_repo:, file:[, pick:]}`` = hub file, where ``hf_repo`` falls
        back to *repo* and ``pick`` overrides *pick*). Local files win over
        hub files (an absolute ``file:`` with ``hf_repo:`` warns that the
        repo is ignored). With ``weights_only=True`` hub matching uses the
        weight index (model/companion files); otherwise the any-file index.
        Never raises on user config — unresolvable is None.
        """
        anchors = list(anchors or [])
        if isinstance(ref, dict):
            keys = set(ref)
            unknown = keys - {"file", "hf_repo", "pick"}
            if unknown:
                logger.warning("hf: ignoring unknown file-ref keys: %s",
                               ", ".join(sorted(str(k) for k in unknown)))
            name = ref.get("file")
            if not isinstance(name, str) or not name:
                logger.warning("hf: file ref mapping needs a 'file' name, got %r", ref)
                return None
            if Path(name).is_absolute() and ref.get("hf_repo"):
                logger.warning("hf: ignoring hf_repo %r for absolute file %r",
                               ref.get("hf_repo"), name)
            return self.resolve_path(name, anchors=anchors,
                                     repo=ref.get("hf_repo") or repo,
                                     hf_home=hf_home,
                                     pick=ref.get("pick") or pick,
                                     weights_only=weights_only)
        if not isinstance(ref, str) or not ref:
            logger.warning("hf: ignoring malformed file ref %r", ref)
            return None
        hub = utils.parse_hub_ref(ref)
        if hub is not None:
            repo, ref = hub
        candidate = Path(ref)
        if candidate.is_absolute():
            try:
                return candidate if candidate.is_file() else None
            except OSError:
                return None
        hit = self.find_local(ref, anchors)
        if hit is not None:
            return hit
        if not repo:
            return None
        # Hub lookup (pick parsed lazily — pure-local refs never warn).
        mode, top_only = utils.parse_pick(pick)
        if weights_only:
            if any(ch in ref for ch in "*?["):
                matches = self.match_snapshot(repo, ref, hf_home, mode,
                                              top_only)
                return self._single_match(repo, ref, matches)
            return self.snapshot_exact(repo, ref, hf_home, mode, top_only)
        return self.resolve_hf_file(repo, ref, hf_home, mode, top_only)

    def _single_match(self, repo: str, name: str,
                      matches: list[Path]) -> Path | None:
        """Single-or-none with ambiguity warning (weight-glob path)."""
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            logger.warning("hf: %s in %s is ambiguous (%d matches): %s",
                           name, repo, len(matches),
                           ", ".join(m.name for m in matches))
        return None


_DEFAULT_FINDER: WeightFinder | None = None


def default_finder() -> WeightFinder:  # §SPEC_SPECIFICATION_SIDECARS
    """Global WeightFinder (overridable per-call via ``finder=``)."""
    global _DEFAULT_FINDER
    if _DEFAULT_FINDER is None:
        _DEFAULT_FINDER = WeightFinder()
    return _DEFAULT_FINDER


class Model:  # §SPEC_SPECIFICATION_SIDECARS
    """Represents a main model with optional mmproj and MTP companions.

    File identity lives here: every weight file has one canonical
    sidecar-less instance (see :meth:`from_file`, shared by all claimants)
    that parses its header once, lazily, into small scalars. Sidecar-bound
    instances delegate file-derived properties to it via ``_file``.
    """

    md_path: Path | None  # None on canonical file instances (no sidecar)
    _stat_sig: tuple[int, int] | None = None  # (size, mtime_ns) at registration
    _file: Model | None = None  # canonical file delegate (self when sidecar-less)
    _header: object = None  # lazy parsed header (subclass fills on demand)
    #: Tasks the sidecar declares, resolved by discovery before companions.
    tasks_resolved: tuple = ()

    # Global registry: claimed weight files → owning Model. The key is the
    # weight's realpath (and dev:ino for hardlinks) so a sidecar with an
    # explicit `model:` that strips quant/version still claims the file.
    # `_by_name` indexes every registered instance by weight basename so
    # `Model["file.gguf"]` (or a glob pattern) finds known models. The
    # registry is cleared at the start of each discover() call; all
    # discovery-time Model construction registers automatically.
    _by_gguf: ClassVar[dict[str, "Model"]] = {}
    _by_gguf_stat: ClassVar[dict[str, "Model"]] = {}
    _by_md: ClassVar[dict[str, "Model"]] = {}
    _by_name: ClassVar[dict[str, list["Model"]]] = {}

    # Weight-file suffix → Model subclass chosen transparently by
    # from_file(). Tests register zero-IO fakes via register_file_class().
    _file_classes: ClassVar[dict[str, type["Model"]]] = {}

    @classmethod
    def clear_registry(cls) -> None:
        cls._by_gguf.clear()
        cls._by_gguf_stat.clear()
        cls._by_md.clear()
        cls._by_name.clear()

    @classmethod
    def _register(cls, m: "Model") -> None:
        if m.gguf_path is not None:
            try:
                real = os.path.realpath(str(m.gguf_path))
                cls._by_gguf.setdefault(real, m)
                try:
                    st = os.stat(str(m.gguf_path))
                    stat_key = f"{real}|{st.st_dev}:{st.st_ino}"
                    cls._by_gguf_stat.setdefault(stat_key, m)
                except OSError:
                    pass
                name = os.path.basename(real)
                bucket = cls._by_name.setdefault(name, [])
                if m not in bucket:
                    bucket.append(m)
            except OSError:
                pass
        if m.md_path is not None:
            try:
                md_real = os.path.realpath(str(m.md_path))
                cls._by_md.setdefault(md_real, m)
            except OSError:
                pass

    @classmethod
    def _register_canonical(cls, m: "Model", real: str, stat_key: str,
                            old: "Model | None" = None) -> None:
        """Register a from_file() instance, replacing *old* when refreshed."""
        if old is not None and old is not m:
            if cls._by_gguf.get(real) is old:
                del cls._by_gguf[real]
            for key, inst in list(cls._by_gguf_stat.items()):
                if inst is old:
                    del cls._by_gguf_stat[key]
            for bucket in cls._by_name.values():
                if old in bucket:
                    bucket.remove(old)
        cls._by_gguf.setdefault(real, m)
        cls._by_gguf_stat[stat_key] = m
        name = os.path.basename(real)
        bucket = cls._by_name.setdefault(name, [])
        if m not in bucket:
            bucket.append(m)

    def __class_getitem__(cls, key: str) -> list["Model"]:
        """Find known models by filename: ``Model["qwen3-8b.gguf"]``.

        An exact basename (or stem) returns every registered instance for
        that file; anything else is treated as a glob matched (fnmatch)
        against basenames, stems, and template ids. Always a list —
        possibly empty. Matching is over *registered* models only; use
        :meth:`from_ref` to resolve (and build) unregistered files.
        """
        if not isinstance(key, str) or not key:
            return []
        seen: list[Model] = []
        seen_files: set[str] = set()

        def _claim(m: Model) -> None:
            if m in seen:
                return
            # One entry per weight file: the canonical file instance
            # registers first (Model.__init__ runs from_file before
            # _register) and shadows the later sidecar-bound claimant.
            if m.gguf_path is not None:
                try:
                    ident = os.path.realpath(str(m.gguf_path))
                except OSError:
                    ident = ""
                if ident and ident in seen_files:
                    return
                if ident:
                    seen_files.add(ident)
            seen.append(m)

        bucket = cls._by_name.get(key)
        if bucket:
            for m in bucket:
                _claim(m)
            return seen
        for models in cls._by_name.values():
            for m in models:
                if m.stem == key:
                    _claim(m)
        if seen:
            return seen
        for models in cls._by_name.values():
            for m in models:
                try:
                    tid = m.template_id
                except ValueError:
                    tid = ""
                name = os.path.basename(os.path.realpath(str(m.gguf_path))) \
                    if m.gguf_path else ""
                if (fnmatch.fnmatchcase(name, key)
                        or fnmatch.fnmatchcase(m.stem, key)
                        or (tid and fnmatch.fnmatchcase(tid, key))):
                    _claim(m)
        return seen

    @classmethod
    def register_file_class(cls, suffix: str, sub: type["Model"]) -> None:
        """Choose *sub* for weight files ending in *suffix* (test seam).

        Lets tests present a zero-IO backend: register a fake subclass with
        canned header values and from_file() builds it instead of touching
        disk. Suffixes are matched lowercase, including the dot.
        """
        cls._file_classes[suffix.lower()] = sub

    @classmethod
    def _file_class_for(cls, path: Path) -> type["Model"]:
        """Transparent subclass choice: GGUF vs safetensors vs unknown."""
        sub = cls._file_classes.get(path.suffix.lower())
        if sub is not None:
            return sub
        # Late import: subclasses are defined below Model in this module.
        if path.suffix.lower() == ".gguf":
            return GGUFModel
        if path.suffix.lower() == ".safetensors":
            return SafetensorsModel
        return Model

    @classmethod
    def from_file(cls, path: str | os.PathLike, *,
                  finder: WeightFinder | None = None) -> "Model | None":
        """Canonical Model for a weight file (built once, then shared).

        The registry key is realpath + dev:ino, validated against current
        size+mtime — a changed file transparently replaces a stale instance.
        No header I/O happens here; subclasses parse lazily on first
        property access, so one physical read serves every claimant.
        Returns None when the file does not exist.
        """
        _ = finder  # reserved: finder-scoped registries if ever needed
        p = utils.smart_resolve(Path(path))
        try:
            st = os.stat(p)
        except OSError:
            return None
        real = os.path.realpath(p)
        sig = (st.st_size, st.st_mtime_ns)
        stat_key = f"{real}|{st.st_dev}:{st.st_ino}"
        sub = cls._file_class_for(p)
        hit = cls._by_gguf_stat.get(stat_key)
        if hit is None:
            hit = cls._by_gguf.get(real)
        if (hit is not None and type(hit) is sub
                and getattr(hit, "_stat_sig", None) == sig):
            return hit
        inst = sub._new_from_file(p, sig)
        cls._register_canonical(inst, real, stat_key,
                                old=hit if hit is not None else None)
        return inst

    @classmethod
    def _new_from_file(cls, path: Path, sig: tuple[int, int]) -> "Model":
        """Build a sidecar-less canonical instance (no I/O, no resolution)."""
        inst = cls.__new__(cls)
        inst.md_path = None
        inst.frontmatter = {}
        inst.stem = path.stem
        inst._hf_home = None
        inst.gguf_path = path
        inst._stat_sig = sig
        inst._vram = None
        inst.mmproj = None
        inst.mtp = None
        inst.mmproj_overlay = {}
        inst._view_on = None
        inst._is_view = False
        inst._override_error = None
        inst._file = inst  # canonical: a file model is its own delegate
        inst._header = None  # lazy parsed header (subclass fills on demand)
        return inst

    @classmethod
    def from_ref(cls, ref: str | dict, *, anchors: list[Path] | None = None,
                 hf_repo: str | None = None, hf_home=None,
                 finder: WeightFinder | None = None,
                 pick=None) -> "Model | None":
        """Resolve a sidecar ``model:``/companion ref to a Model.

        Any file-ref form (see :meth:`WeightFinder.resolve_path`), matched
        against the weight index. Returns the canonical registered
        instance, or None when unresolvable. Directory scanning goes
        through *finder* (mockable in tests).
        """
        f = finder or default_finder()
        path = f.resolve_path(ref, anchors=anchors, repo=hf_repo,
                              hf_home=hf_home, pick=pick, weights_only=True)
        return cls.from_file(path) if path is not None else None

    @classmethod
    def is_claimed(cls, weight_path: Path) -> bool:
        """True if any registered Model already claims *weight_path*."""
        import os
        try:
            real = os.path.realpath(str(weight_path))
            if real in cls._by_gguf:
                return True
            try:
                st = os.stat(str(weight_path))
                stat_key = f"{real}|{st.st_dev}:{st.st_ino}"
                if stat_key in cls._by_gguf_stat:
                    return True
            except OSError:
                pass
        except OSError:
            return False
        return False

    @classmethod
    def find_by_gguf(cls, weight_path: Path) -> "Model | None":
        import os
        try:
            real = os.path.realpath(str(weight_path))
            m = cls._by_gguf.get(real)
            if m is not None:
                return m
            try:
                st = os.stat(str(weight_path))
                stat_key = f"{real}|{st.st_dev}:{st.st_ino}"
                return cls._by_gguf_stat.get(stat_key)
            except OSError:
                return None
        except OSError:
            return None

    # Frontmatter keys this Model consumes (not passed through to metadata).
    # Every entry here is read somewhere — accepted-but-unread keys were
    # sidecar-level spare, which only ever lived in profiles/pools scope),
    # so a sidecar using one warns instead of silently doing nothing.
    FIELDS: ClassVar[frozenset[str]] = frozenset({
        "name", "model_id", "id", "context_length", "description", "cli_args", "model",
        "backend", "engines", "hf_repo", "chat_template", "chat_template_kwargs", "loras",
        "speculative", "mmproj",
        "mtp", "mtp_spec_type", "mtp_draft_n_max", "mtp_draft_p_min",
        "speculative_config",
        "role", "allow_profiles", "capabilities", "tasks",
        "ignore", "device", "concurrency", "derived", "fit-params", "measured", "vllm_image",
        "modes", "default_mode", "reasoning-format", "reasoning-preserve",
        "cache_type", "parallel", "min_context", "pp_tps", "ttl",
        "usage", "allow_mtp_shed",
        "image_min_tokens", "image_max_tokens",
        "min_image_megapixels", "image_output_reserve",
        # vLLM recipe keys (rendered by the vllm / vllm-docker backends)
        "vllm_quantization", "moe_backend", "mamba", "tool_call_parser",
        "reasoning_parser",
        # Fixed-overhead VRAM pin (consumed by vram.py / writer.py)
        "vram_mb",
        # audio-cpp engine block (consumed by AudioCppBackend.build_cmd)
        "audio_cpp",
    })

    # Frontmatter keys a companion block may NOT set: identity, placement,
    # and backend selection stay model-level (planner gates and the matrix
    # solve key off them).  Everything serving-conditional belongs in the
    # block.
    COMPANION_BLOCK_DENIED: ClassVar[frozenset[str]] = frozenset({
        "name", "model", "ignore", "mmproj", "hf_repo", "backend", "role",
        "tasks",
    })

    # Known pass-through metadata keys (documented in AGENTS.md)
    # Any frontmatter key not in FIELDS and not in this set triggers a warning
    # but still flows through as metadata (elegance over backwards compat).
    KNOWN_METADATA: ClassVar[frozenset[str]] = frozenset({
        "parameters", "quantization", "hf_url", "license", "base_model",
        "architecture", "family", "finetune", "type", "mtp_accuracy",
        "strengths", "weaknesses", "freethought",
        # optional client-facing generation ceiling (writer clamps it to the
        # served window; absent = the window itself)
        "max_output_tokens",
        # per-model calibration / quality metrics (kept for now, low signal)
        "quant_layout", "calibration_tokens", "top1_agreement_vs_bf16", "kld_vs_bf16",
    })

    def __init__(self, md_path: Path, frontmatter: dict, hf_home=None,
                 finder: WeightFinder | None = None):
        self.md_path = md_path
        self.frontmatter = frontmatter
        #: Keys the sidecar authored (before defaults and rules merge in).
        #: ``role`` is derived from a task claim during finalize, so the
        #: authored-key check must not treat the derived value as alien.
        self.sidecar_keys: frozenset[str] = frozenset(frontmatter)
        self.stem = md_path.stem
        self._hf_home = hf_home  # HF cache root override for hub snapshot resolution
        self._finder = finder or default_finder()
        self._vram: VramBudget | None = None  # lazy VRAM budget calculator
        self._file: Model | None = None  # canonical file delegate (bound below)
        #: True for a model served without an authored sidecar (discovery
        #: materializes a stub).  Only these fall back to engine inference.
        self.stub = False

        # Resolve the model file path. hf_repo is a *place* (hub repo)
        # where a file lives, not a file itself. Most sidecars resolve to a
        # concrete file (same-stem, explicit model:, or single non-mmproj file
        # in the snapshot). hf_repo-only (no local file) is allowed for
        # backends that serve directly from a repo id (vLLM safetensors).
        # Every other case needs a file.
        self.gguf_path = self._resolve_gguf_path()
        if not self.gguf_path and self.hf_repo is None:
            tried_local = ", ".join(
                f"{self.stem}{ext}" for ext in (".gguf", ".safetensors", ".bin", ".onnx")
            )
            raise ValueError(
                f"sidecar {md_path.name} (no hf_repo): no model file found. "
                f"Tried same-stem {tried_local} beside sidecar ({self.md_path.parent}). "
                f"Fix: add `model: <filename>` (local file or snapshot file) + `hf_repo: org/repo` if in hub, "
                f"or place {self.stem}.gguf (etc.) beside the sidecar, or `ignore: true`."
            )
        if not self.gguf_path and self.frontmatter.get("model"):
            tried_local = ", ".join(
                f"{self.stem}{ext}" for ext in (".gguf", ".safetensors", ".bin", ".onnx")
            )
            snap = None
            snap_listing = ""
            if self.hf_repo:
                try:
                    snap, files = self._finder.snapshot_files(
                        self.hf_repo, self._hf_home)
                    if snap is not None and files:
                        snap_listing = f" – snapshot {snap} contains: {', '.join(files[:12])}"
                        if len(files) > 12:
                            snap_listing += f" (+{len(files)-12} more)"
                    else:
                        snap_listing = f" – snapshot for {self.hf_repo!r} not found (hf download {self.hf_repo})"
                except Exception:
                    pass
            raise ValueError(
                f"sidecar {md_path.name} (hf_repo {self.hf_repo!r}): explicit `model: {self.frontmatter['model']!r}` not found. "
                f"Tried beside sidecar ({self.md_path.parent}) and in hub snapshot{snap_listing}. "
                f"Fix: set `model: <exact filename in snapshot>` (run `ls {snap or '$HF_HOME/hub/models--…/snapshots/...'}`) "
                f"or place same-stem file {tried_local} beside the sidecar."
            )
        if self.gguf_path is not None:
            self._file = Model.from_file(self.gguf_path)

        # Resolve companions later — resolve_companions() is called by
        # discovery after scope defaults and override rules have had their
        # say (frontmatter must be final before companion resolution).
        self.mmproj: Model | None = None
        self.mtp: Model | None = None
        # Overlay keys from an mmproj mapping block (everything but `file`),
        # merged over the frontmatter when the companion is served.
        self.mmproj_overlay: dict = {}
        self._view_on: Model | None = None  # cached companion-on view
        self._is_view: bool = False  # True on copies returned by view_for
        # Register this sidecar↔weight claim globally so orphan detection can
        # ask Model.is_claimed(path) after the walk is complete.
        self.__class__._register(self)

    def resolve_companions(self) -> None:
        """Resolve mmproj and MTP companions from final frontmatter.

        Idempotent: re-running discards previously resolved companions and
        re-derives both from the current frontmatter.  Callers must invoke
        this once frontmatter is final (defaults merged, rules applied) —
        see llama_packer.discover.
        """
        self.mmproj = None
        self.mtp = None
        self.mmproj_overlay = {}
        self._view_on = None
        if not self.gguf_path:
            logger.debug("no gguf_path, skipping companion resolution for %s", self.stem)
            return

        assert self.gguf_path is not None

        # Companion search is anchored to the *model file's* parent directory only
        # (the snapshot or local dir). The sidecar's parent is not searched for
        # fuzzy fallbacks - explicit mmproj:/speculative: may still resolve via
        # _resolve_ref/_resolve_hub_ref (parent, parent.parent, hub).
        search_dirs = [self.gguf_path.parent]

        # --- mmproj ---
        mmproj_val = self.frontmatter.get("mmproj")
        if mmproj_val is False:
            # Explicit disable
            self.mmproj = None
        elif isinstance(mmproj_val, dict):
            # Mapping block: `file` locates the companion; every other key
            # is a conditional overlay merged over the frontmatter when the
            # companion is served (same single merge rule as every layer).
            block = dict(mmproj_val)
            file_val = block.pop("file", None)
            denied = [k for k in block if k in self.COMPANION_BLOCK_DENIED]
            unknown = [k for k in block if k not in self.FIELDS]
            if not _is_file_ref(file_val):
                msg = (f"sidecar {self.label}: mmproj block needs "
                        f"a `file:` string or file-ref mapping")
                logger.error("%s", msg)
                self._override_error = msg
            elif denied:
                msg = (f"sidecar {self.label}: mmproj block may not set "
                       f"{', '.join(sorted(denied))} (model-level keys)")
                logger.error("%s", msg)
                self._override_error = msg
            elif unknown:
                intrinsic = sorted(k for k in unknown
                                   if k in self.KNOWN_METADATA)
                if intrinsic:
                    msg = (f"sidecar {self.label}: mmproj block may "
                           f"not set {', '.join(intrinsic)} (intrinsic model "
                           f"properties belong in the sidecar)")
                else:
                    msg = (f"sidecar {self.label}: unknown mmproj "
                           f"block key(s): {', '.join(sorted(unknown))}")
                logger.error("%s", msg)
                self._override_error = msg
            else:
                companion = Model.from_ref(
                    file_val, anchors=search_dirs,
                    hf_repo=self.hf_repo, hf_home=self._hf_home,
                    finder=self._finder)
                if companion is None and self.hf_repo:
                    companion = Model.from_ref(
                        "*mmproj*.gguf", anchors=[],
                        hf_repo=self.hf_repo, hf_home=self._hf_home,
                        finder=self._finder,
                        pick=file_val.get("pick")
                        if isinstance(file_val, dict) else None)
                if companion:
                    self.mmproj = companion
                    self.mmproj_overlay = block
                else:
                    logger.warning("mmproj: configured %s missing for %s",
                                   file_val, self.stem)
        elif isinstance(mmproj_val, str):
            msg = (f"sidecar {self.label}: mmproj must be a mapping "
                   f"(`mmproj: {{file: ..., ...}}`) or false — bare filenames "
                   f"carry no purpose; move conditional keys into the block")
            logger.error("%s", msg)
            self._override_error = msg
            self.mmproj = None
        elif mmproj_val:
            msg = (f"sidecar {self.label}: mmproj must be a mapping "
                   f"(`mmproj: {{file: ..., ...}}`) or false, got "
                   f"{mmproj_val!r}")
            logger.error("%s", msg)
            self._override_error = msg
            self.mmproj = None
        else:
            # No explicit mmproj — local models require explicit mmproj: (or
            # mmproj: false to silence). Only HF snapshots auto-discover, and
            # only when the gguf lives inside its own snapshot (every file in
            # that snapshot belongs to the same release). Matching rule:
            # mmproj_stripped (stem without 'mmproj.*' + quant/version) must be
            # prefix of model stem.
            # Rerank/embeddings (and image/s2t/t2s) never auto-attach vision.
            if self.hf_repo and not self.serves_endpoint(CHAT):
                snap, _ = self._finder.snapshot_files(
                    self.hf_repo, self._hf_home)
                # Auto only when model is inside its snapshot directory
                if snap is not None and self.gguf_path.parent == snap:
                    def _strip_mmproj(stem: str) -> str:
                        base = re.split(r"[-_.]?mmproj.*", stem, flags=re.I)[0]
                        base = base.rstrip("-_.")
                        # Strip quant/version like _gguf_family but keep base
                        return utils._gguf_family(base).lower() if base else ""

                    def _is_preferred_mmproj(name: str) -> bool:
                        return bool(re.search(r"mmproj-(?:bf|fp|f)16\.gguf$", name, re.I))

                    model_stem_lc = self.gguf_path.stem.lower()
                    candidates: list[Path] = []
                    for f in self._finder.match_snapshot(
                            self.hf_repo, "*mmproj*.gguf", self._hf_home):
                        stripped = _strip_mmproj(f.stem)
                        if not stripped:
                            continue
                        if not model_stem_lc.startswith(stripped):
                            continue
                        candidates.append(f)
                    if candidates:
                        preferred = [c for c in candidates if _is_preferred_mmproj(c.name)]
                        chosen = sorted(preferred or candidates)[0]
                        self.mmproj = Model.from_file(chosen)
                    else:
                        logger.debug("mmproj: no snapshot mmproj prefix for %s in %s",
                                     self.stem, snap)

        # --- MTP (speculative) ---
        # Check frontmatter flags
        has_mtp = self.frontmatter.get("mtp")
        speculative = self.frontmatter.get("speculative")
        if has_mtp or (speculative and "mtp" in Path(_ref_name(speculative)).stem.lower()):
            # Baked-in MTP or companion MTP
            if speculative:
                companion = Model.from_ref(
                    speculative, anchors=search_dirs,
                    hf_repo=self.hf_repo, hf_home=self._hf_home,
                    finder=self._finder)
                if companion:
                    self.mtp = companion
                else:
                    logger.warning("mtp: companion %s missing for %s", speculative, self.stem)
            else:
                # Baked-in MTP (no separate file)
                self.mtp = None  # baked-in, no separate file

        logger.info("model: %s (gguf=%s, mmproj=%s, mtp=%s)",
                    self.stem, self.gguf_path.name if self.gguf_path else self.hf_repo,
                    self.mmproj.stem if self.mmproj else "none",
                    self.mtp.stem if self.mtp else "none")

    def _resolve_gguf_path(self) -> Path | None:
        """Resolve the main model file (.gguf or .safetensors): frontmatter
        ``model:`` field (local dir, then the HF hub cache via ``hf_repo``),
        then the same-stem convention, then (if ``hf_repo`` is set) a single
        non-mmproj model inside the snapshot.

        ``hf_repo``/``hf_url`` is a *place* (hub repo) that can hold many
        files – it is not itself a model file. The actual model is the GGUF/
        safetensors / .bin resolved here. If the repo holds exactly one
        non-mmproj model file, it is used; if several, the sidecar must
        disambiguate with ``model: <filename>``.
        """
        assert self.md_path is not None  # sidecar-bound resolution only
        parent = self.md_path.parent
        anchors = [parent, parent.parent]

        # 1. Check frontmatter `model` field
        file_ref = self.frontmatter.get("model")
        if file_ref:
            hit = Model.from_ref(file_ref, anchors=anchors,
                                 hf_repo=self.hf_repo, hf_home=self._hf_home,
                                 finder=self._finder)
            if hit is not None and hit.gguf_path is not None:
                return hit.gguf_path
            # Explicit model: field but file not found is an error – list how.
            # Keep returning None so __init__ can raise with full guidance;
            # the message there explains the tried locations.
            return None

        # 2. Convention: same stem, .gguf / .safetensors / whisper GGML .bin /
        # .onnx (the .bin and .onnx forms resolve only for their audio roles —
        # discovery requires the s2t/t2s directory)
        for ext in (".gguf", ".safetensors", ".bin", ".onnx"):
            hit = Model.from_ref(f"{self.stem}{ext}", anchors=[parent],
                                 hf_home=self._hf_home, finder=self._finder)
            if hit is not None and hit.gguf_path is not None:
                return hit.gguf_path

        # 3. No local file – try hf_repo snapshot auto (exactly one non-mmproj
        # model → use it, several → error, none → give up for __init__ error).
        # Top level wins: subdirectories only count when the snapshot top
        # level holds no weight file.
        if self.hf_repo:
            snap, rels = self._finder.snapshot_files(
                self.hf_repo, self._hf_home)
            if snap is not None:
                # Collect non-mmproj candidates (mmproj/mtp are companions, not
                # main models).
                def _is_candidate(r: str) -> bool:
                    p = Path(r)
                    return (p.suffix.lower() in _WEIGHT_SUFFIXES
                            and "mmproj" not in p.stem.lower())
                top = [r for r in rels if "/" not in r and _is_candidate(r)]
                sub = [r for r in rels if "/" in r and _is_candidate(r)]
                candidates = top if top else sub
                if len(candidates) == 1:
                    hit = Model.from_file(snap / candidates[0])
                    if hit is not None:
                        return hit.gguf_path
                elif len(candidates) > 1:
                    names_s = ", ".join(sorted(candidates))
                    raise ValueError(
                        f"sidecar {self.label} (hf_repo {self.hf_repo!r}): "
                        f"several models in snapshot {snap}: {names_s} – "
                        f"set `model: <filename>` in the sidecar to choose one "
                        f"(exact file in the snapshot, or a `Subdir/file` "
                        f"relative path, e.g. `ls {snap}`)"
                    )
                # zero candidates – fall through to __init__ error (no file)

        # 4. No model file found by any method
        return None

    def _resolve_ref(self, ref) -> Path | None:
        """Resolve a file reference: sidecar dir, its parent, then HF hub.

        Thin wrapper over :meth:`from_ref` (kept for compatibility).
        Returns an absolute path or None.
        """
        assert self.md_path is not None  # sidecar-bound resolution only
        parent = self.md_path.parent
        hit = Model.from_ref(ref, anchors=[parent, parent.parent],
                             hf_repo=self.hf_repo, hf_home=self._hf_home)
        return hit.gguf_path if hit is not None else None

    def _resolve_hub_ref(self, ref,
                         pattern_hint: str | None = None) -> Path | None:
        """Hub-aware resolution of *ref* with *pattern_hint* glob fallback.

        Thin wrapper over :meth:`from_ref` (kept for compatibility).
        """
        hit = Model.from_ref(ref, anchors=[],
                             hf_repo=self.hf_repo, hf_home=self._hf_home)
        if hit is None and pattern_hint and self.hf_repo:
            hit = Model.from_ref(pattern_hint, anchors=[],
                                 hf_repo=self.hf_repo, hf_home=self._hf_home)
        return hit.gguf_path if hit is not None else None

    @staticmethod
    def _get_or_create_companion(path: Path) -> Model:
        """Canonical companion Model for mmproj/mtp files (from_file alias)."""
        inst = Model.from_file(path)
        assert inst is not None  # callers pass existing files
        return inst

    @classmethod
    def from_dir(
        cls,
        models_dirs,
        *,
        generate_stubs: bool = True,
        hf_home=None,
        stack=None,
    ) -> list[Model]:
        """Discover all models across *models_dirs* (thin delegate).

        The real work lives in :func:`llama_packer.discover.discover` — the
        depth-first walk that layers scope defaults, applies override rules,
        materializes empty stub sidecars, and resolves companions once the
        frontmatter is final.  ``stack`` is an optional
        :class:`llama_packer.scope.ScopeStack` carrying global rules; when
        omitted, only directory-scoped configuration applies.
        """
        from llama_packer.discover import discover
        return discover(models_dirs, stack=stack,
                        generate_stubs=generate_stubs, hf_home=hf_home)

    @property
    def vram(self) -> VramBudget:
        """Lazy-initialized VRAM budget calculator (see llama_packer.vram)."""
        if self._vram is None:
            from llama_packer.vram import VramBudget
            self._vram = VramBudget(self)
        return self._vram

    def write_md(self, output_path: Path | None = None) -> None:
        """Serialize frontmatter back to .md sidecar.

        Writes ALL frontmatter (both builder-consumed FIELDS and pass-through
        metadata) — not just FIELDS — so agent-written metadata is preserved.
        """
        path = output_path or self.md_path
        assert path is not None  # sidecar-bound only; file models have none
        content = "---\n" + yaml.dump(self.frontmatter, sort_keys=False).rstrip() + "\n---\n"
        path.write_text(content, encoding="utf-8")
        try:
            path.chmod(0o644)
        except OSError:
            pass
        logger.info("wrote sidecar: %s", path.name)

    @property
    def context_length(self) -> int:
        return self.frontmatter.get("context_length", _DEFAULT_CONTEXT_LENGTH)

    @property
    def design_context(self) -> int:
        """Architectural context limit (weight-file header) > sidecar
        context_length > default.

        Single source of truth for a model's effective context ceiling, used by
        the VRAM budget and matrix solver alike.  A chat model whose ceiling
        lands below 4096 is almost certainly a mislabeled or corrupt GGUF
        (no real text model trains below 4k) — warned once per stem.
        """
        ctx = self.max_context
        if not (isinstance(ctx, int) and ctx > 0):
            ctx = int(self.frontmatter.get(
                "context_length", _DEFAULT_CONTEXT_LENGTH
            ))
        if ctx < _MIN_CTX_SIZE and self.serves_endpoint(CHAT) \
                and self.stem not in _warned_sub4k:
            _warned_sub4k.add(self.stem)
            logger.warning(
                "%s: text model with %d-token context ceiling — sub-4k "
                "configurations are errors or testcases; verify the GGUF "
                "(is this really a text in/out model?)", self.stem, ctx)
        return ctx

    # ── file interface (parsed header scalars) ──
    #
    # Sidecar-bound instances forward to the canonical file instance
    # (``_file``), which parses its header once per process however many
    # sidecars claim it. Canonical instances are their own delegate
    # (``_file is self``); subclasses fill values lazily on first access.

    def _file_or_self(self) -> "Model":
        """Canonical file instance, or self when sidecar-less/unknown."""
        if self._file is not None and self._file is not self:
            return self._file
        return self

    @property
    def arch(self) -> str | None:
        """Architecture id from the weight header (e.g. ``qwen3``).

        Recorded block first (one stat), header parse when absent or stale.
        """
        intr = self.file_intrinsics()
        if intr is not None and "arch" in intr:
            arch = intr["arch"]
            return arch if isinstance(arch, str) and arch else None
        target = self._file_or_self()
        return target.arch if target is not self else None

    @property
    def max_context(self) -> int | None:
        """Architectural context limit from the weight header, if any.

        Recorded block first (one stat), header parse when absent or stale.
        """
        intr = self.file_intrinsics()
        if intr is not None and "context_length" in intr:
            ctx = intr["context_length"]
            return ctx if isinstance(ctx, int) and ctx > 0 else None
        target = self._file_or_self()
        return target.max_context if target is not self else None

    @property
    def kind(self) -> str:
        """Header-only kind: ``"text"``, ``"image"``, or ``"unknown"``.

        Recorded block first (one stat), header parse when absent or stale.
        """
        intr = self.file_intrinsics()
        if intr is not None:
            kind = intr.get("kind")
            if isinstance(kind, str) and kind:
                return kind
        target = self._file_or_self()
        return target.kind if target is not self else "unknown"

    def safetensors_numbers(self, cache_type: str = "q8_0") -> tuple[int, float] | None:
        """(weight_mib, kv_bytes_per_token) for safetensors files, else None.

        KV bytes scale with *cache_type*; subclasses memoize per type.
        """
        target = self._file_or_self()
        if target is not self:
            return target.safetensors_numbers(cache_type)
        return None

    @property
    def file_kind(self) -> str:
        """Header kind with HF model-card fallback for repo-backed models."""
        kind = self.kind
        if kind == "unknown" and self.hf_repo:
            kind = utils.hf_readme_kind(self.hf_repo, self._hf_home) or "unknown"
        return kind

    @property
    def size_mb(self) -> int:
        """Weight file size in MB (single stat, no content read)."""
        if self.gguf_path is None:
            return 0
        try:
            return os.stat(self.gguf_path).st_size // (1024 ** 2)
        except OSError:
            return 0

    # ── measured block: the single dynamically generated sidecar branch ──

    def measured_block(self) -> dict | None:
        """Machine-written ``derived:`` block (legacy names fall back).

        Holds llama-packer-calculated model requirements — the affine
        VRAM constants today, header intrinsics under ``file:``; more
        discoverable constants may join later. Auto-generated: never
        hand-edit, delete to force re-evaluation. Returns None when the
        sidecar has none.
        """
        raw = self.frontmatter.get(MEASURED_KEY)
        if isinstance(raw, dict):
            return raw
        for key in _LEGACY_MEASURED_KEYS:
            legacy = self.frontmatter.get(key)
            if isinstance(legacy, dict):
                return legacy
        return None

    def _file_stat_sig(self) -> tuple[int, int] | None:
        """Current (size_bytes, mtime_ns) of the weight file, if statable."""
        if self.gguf_path is None:
            return None
        try:
            st = os.stat(self.gguf_path)
        except OSError:
            return None
        return (st.st_size, st.st_mtime_ns)

    def measured_file_dict(self) -> dict | None:
        """Fresh ``file:`` intrinsics for the weight file (may read once).

        Small scalars only — arch, context, kind, size identity, and (for
        safetensors) the derived weight/KV numbers. Never cached bytes.
        Returns None when there is no local file.
        """
        target = self._file_or_self()
        if target.gguf_path is None:
            return None
        sig = self._file_stat_sig()
        if sig is None:
            return None
        block: dict = {
            "size_mb": sig[0] // (1024 ** 2),
            "size_bytes": sig[0],
            "mtime_ns": sig[1],
            "arch": target.arch,
            "context_length": target.max_context,
            "kind": target.kind,
        }
        nums = target.safetensors_numbers()
        if nums is not None:
            block["st_weight_mib"] = nums[0]
            block["st_kv_per_token_mib"] = nums[1]
        return block

    def measured_file_valid(self) -> bool:
        """True when the persisted ``file:`` block matches the file on disk."""
        stored = self.measured_block()
        file_block = stored.get("file") if isinstance(stored, dict) else None
        if not isinstance(file_block, dict):
            return False
        sig = self._file_stat_sig()
        if sig is None:
            return False
        try:
            if int(file_block.get("size_bytes", -1)) != sig[0]:
                return False
            if int(file_block.get("mtime_ns", -1)) != sig[1]:
                return False
        except (TypeError, ValueError):
            return False
        return True

    def file_intrinsics(self) -> dict | None:
        """The recorded ``file:`` block when its identity matches the file.

        While the size+mtime identity matches, header intrinsics
        (arch/context/kind) answer from the block with a single stat and
        GGUF I/O stays a one-time cost.  None when nothing was recorded or
        the file changed — the header is then read and the block rebuilt.
        """
        if not self.measured_file_valid():
            return None
        block = self.measured_block()
        fb = block.get("file") if isinstance(block, dict) else None
        return fb if isinstance(fb, dict) and fb else None

    def _stamp_file_value(self, key: str, value: object) -> None:
        """Record one file intrinsic beside a valid ``file:`` block.

        The block's identity is what makes the stamp trustworthy, so a
        stamp without one is dropped.  Sidecar-less instances (no block,
        no identity) stay memory-only.
        """
        if not self.measured_file_valid():
            return
        self.frontmatter[MEASURED_KEY]["file"][key] = value
        self.persist_measured()

    def sync_measured_file(self, write: bool = True) -> None:
        """Refresh the ``file:`` intrinsics when stale/missing.

        Steady state is a no-op (one stat per run): header I/O happens only
        for new or changed files. The in-memory frontmatter always updates;
        the sidecar file is written only when *write* (discovery passes
        False for freshly materialized stub sidecars, which stay pristine —
        their block is still persisted later if fit-params measures them).
        Sidecar-less instances update memory only.
        """
        if self.gguf_path is None or self.measured_file_valid():
            return
        fresh = self.measured_file_dict()
        if fresh is None:
            return
        block = self.frontmatter.get(MEASURED_KEY)
        if not isinstance(block, dict):
            block = {}
            self.frontmatter[MEASURED_KEY] = block
        block["file"] = fresh
        if write:
            self.persist_measured()

    def _warn_sidecar_once(self, msg: str, *args: object) -> None:
        """Log *msg* once per sidecar per process — operator-visible state
        problems stay loud without repeating per persist call."""
        key = str(self.md_path)
        if key in _SIDECA_PARSE_WARNED:
            return
        _SIDECA_PARSE_WARNED.add(key)
        logger.warning(msg, *args)

    def persist_measured(self, extra: dict | None = None) -> None:
        """Write the ``measured:`` block to the sidecar, preserving the rest.

        The single writer for the single dynamic branch: round-trips the raw
        .md with ruamel.yaml (comments/formatting survive), merges *extra*
        into ``measured:``, and drops the legacy ``fit-params:`` key once
        migrated. Sidecar-less instances (no ``md_path``) are memory-only.
        """
        block = self.frontmatter.get(MEASURED_KEY)
        if not isinstance(block, dict):
            block = {}
        if extra:
            block.update(extra)
            # Affine blocks supersede the pre-affine schema outright: stale
            # keys would linger beside the new numbers forever otherwise.
            if "kv_per_token_mib" in block:
                block.pop("ctx_factor", None)
                block.pop("parallel", None)
        # In-memory state first: callers (saved_for, measured_file_valid)
        # must see the values even when the file cannot be written.
        self.frontmatter[MEASURED_KEY] = copy.deepcopy(block)
        if utils.DRY_RUN:
            # --dry-run. The measurement still drives this run; only the
            # write-back is withheld, because the sidecar is a hand-authored
            # file in the user's model tree. Reported, not silent.
            utils.note_fs_op("update derived: in", self.md_path, self.stem)
            return
        if self.md_path is None:
            logger.debug("no sidecar for %s; measured block is memory-only",
                         self.stem)
            return
        try:
            content = self.md_path.read_text(encoding="utf-8")
        except (OSError, PermissionError) as e:
            logger.debug("cannot read sidecar for measured persist (%s): %s",
                         self.md_path, e)
            return
        if not content.startswith("---"):
            return
        parts = content.split("---", 2)
        if len(parts) < 3:
            return
        try:
            from ruamel.yaml import YAML
        except ImportError:  # pragma: no cover - ruamel.yaml is a hard dependency
            logger.debug("ruamel.yaml unavailable; skipping measured persist")
            return
        yml = YAML()
        yml.preserve_quotes = True
        try:
            fm = yml.load(parts[1])
        except Exception as e:
            self._warn_sidecar_once(
                "sidecar %s: frontmatter does not survive a YAML round-trip, "
                "so measurements cannot be written back (%s).  Fix the "
                "frontmatter — measurements stay memory-only until then.",
                self.md_path, e)
            return
        if fm is None:
            from ruamel.yaml.comments import CommentedMap
            fm = CommentedMap()
        fm[MEASURED_KEY] = copy.deepcopy(block)
        for key in _LEGACY_MEASURED_KEYS:
            if key in fm:
                del fm[key]
        import io
        buf = io.StringIO()
        yml.dump(fm, buf)
        new_content = "---\n" + buf.getvalue().rstrip("\n") + "\n---" + parts[2]
        try:
            tmp = self.md_path.with_suffix(self.md_path.suffix + ".tmp")
            tmp.write_text(new_content, encoding="utf-8")
            os.replace(tmp, self.md_path)
            _PERSISTED.append(self.stem)
            logger.debug("persisted measured block for %s", self.stem)
        except (OSError, PermissionError) as e:
            logger.debug("cannot write sidecar for measured persist (%s): %s",
                         self.md_path, e)
            try:
                self.md_path.with_suffix(self.md_path.suffix + ".tmp").unlink(
                    missing_ok=True)
            except OSError:
                pass

    @property
    def name(self) -> str:
        return self.frontmatter.get("name", self.stem)

    @property
    def label(self) -> str:
        """Human label for logs/errors: sidecar name, else the file stem."""
        return self.md_path.name if self.md_path is not None else self.stem

    @property
    def backend(self) -> str:
        """Serving engine for this model.

        Resolved from the sidecar / override ``backend:`` setting.  When
        neither declares one, discovery finalization infers the backend from
        the file format (GGUF → llama-server, safetensors/HF-repo → vLLM
        docker; see ``backends.infer_backend`` via ``scope.ScopeStack.finalize``).
        This property's fallback exists only for Models used outside the
        normal pipeline.
        """
        return str(self.frontmatter.get("backend") or DEFAULT_BACKEND)

    @property
    def engines(self) -> tuple[str, ...]:
        """Engines the sidecar declares it can run on, in preference order.

        The vocabulary is bare engine names (``vllm``, not ``vllm-podman``):
        the transport is a deployment choice the registry resolves.  Empty
        means "undeclared" — discovery then infers the engine as before.
        """
        raw = self.frontmatter.get("engines")
        if raw is None or raw == "":
            return ()
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            return ()
        return tuple(str(x).strip() for x in raw
                     if isinstance(x, str) and x.strip())

    @property
    def resolved_chat_template(self) -> Path | None:
        """Absolute path to the resolved chat-template file, or None."""
        return getattr(self, "_resolved_chat_template", None)

    @property
    def resolved_loras(self) -> list:
        """Absolute paths to resolved LoRA adapter files."""
        return getattr(self, "_resolved_loras", [])

    @property
    def chat_template_kwargs(self) -> dict | None:
        """Declared chat-template kwargs exposed to clients (per-request use)."""
        kw = self.frontmatter.get("chat_template_kwargs")
        return dict(kw) if isinstance(kw, dict) else None

    def parallel_for(self, default: int) -> int:
        """Sidecar ``parallel`` when declared, else *default*."""
        return int(self.frontmatter.get("parallel", default))

    def cache_type_for(self, default: str) -> str:
        """Sidecar ``cache_type`` when declared, else *default*."""
        return str(self.frontmatter.get("cache_type", default))

    def batch_ubatch_for(
        self,
        profile: dict | None,
        fleet: dict | None,
    ) -> tuple[int | None, int | None]:
        """Resolved ``(batch, ubatch)`` for the serve command and the VRAM
        measurement shape — sidecar ``batch:``/``ubatch:`` > profile keys >
        fleet ``llama_server: batch:/ubatch:``.  Each half
        resolves independently.  ``None`` means "nothing configured": the
        backend renders no flag and the engine's own builtin applies.  A
        malformed value is warned about and falls through to the next tier
        (which may itself be ``None``) rather than to a magic number.
        ``ubatch`` also stamps the measurement shape (``-ub`` shapes the
        compute buffer, ``batch`` measurably does not)."""
        def tier(value: object, fallback: int | None, key: str) -> int | None:
            if value is None:
                return fallback
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                logger.warning("%s: %s=%r is not a positive integer; using %s",
                               self.stem, key, value, fallback if fallback is not None
                               else "the engine default")
                return fallback
            try:
                parsed = int(value)
                assert parsed > 0
            except (ValueError, AssertionError):
                logger.warning("%s: %s=%r is not a positive integer; using %s",
                               self.stem, key, value, fallback if fallback is not None
                               else "the engine default")
                return fallback
            return parsed

        fm = self.frontmatter or {}
        profile = profile or {}
        fleet = fleet or {}
        batch = tier(fm.get("batch"),
                     tier(profile.get("batch"),
                          tier(fleet.get("batch"), None, "batch"),
                          "batch"),
                     "batch")
        ubatch = tier(fm.get("ubatch"),
                      tier(profile.get("ubatch"),
                           tier(fleet.get("ubatch"), None, "ubatch"),
                           "ubatch"),
                      "ubatch")
        return batch, ubatch

    @property
    def cli_args(self) -> str:
        return self.frontmatter.get("cli_args", "")

    @property
    def reasoning_format(self) -> str | None:
        """llama-server ``--reasoning-format`` value (``reasoning-format:`` key).

        Controls how thought tags are parsed/returned (``none``, ``deepseek``,
        ``deepseek-legacy``, ``auto``).  Validated and gated to reasoning-capable
        chat models by ``writer._filter_supported``.
        """
        v = self.frontmatter.get("reasoning-format")
        return str(v) if v else None

    @property
    def reasoning_preserve(self) -> bool:
        """Whether to emit ``--reasoning-preserve`` (``reasoning-preserve:`` key)."""
        return bool(self.frontmatter.get("reasoning-preserve"))

    @property
    def allow_profiles(self) -> list[str] | None:
        return self.frontmatter.get("allow_profiles")

    @property
    def allow_mtp_shed(self) -> bool:
        """Opt-in to shedding the MTP draft companion to buy context.

        Speculative decoding roughly doubles generation speed, so dropping
        the draft is a real cost and is never done implicitly — a sidecar
        must ask for it.  A model with no draft companion is unaffected.
        """
        return bool(self.frontmatter.get("allow_mtp_shed", False))

    @property
    def modes(self) -> dict[str, dict] | None:
        """Sidecar-defined sampling modes: name -> param dict.

        When declared, each mode layers over the same-named resolved profile
        (or the fleet defaults) with the single merge rule, and the layered
        modes replace the global profile sampling overrides for this model.
        ``None`` keeps the legacy global-profile behavior.
        """
        m = self.frontmatter.get("modes")
        if not isinstance(m, dict):
            return None
        return {str(name): dict(params) for name, params in m.items()}

    @property
    def default_mode(self) -> str | None:
        """The mode used as this model's default (bare ``${MODEL_ID}`` key).

        Falls back to the first declared mode. Returns None when no modes
        are declared.
        """
        modes = self.modes
        if not modes:
            return None
        dm = str(self.frontmatter.get("default_mode") or "")
        if dm and dm not in modes:
            logger.warning("modes: %s: default_mode %r not declared; using first mode",
                           self.stem, dm)
            return next(iter(modes))
        if dm:
            return dm
        return next(iter(modes))

    def serves_endpoint(self, endpoint: str) -> bool:
        """True when any declared task is served at *endpoint*."""
        return any(getattr(t, "endpoint", None) == endpoint
                   for t in self.tasks_resolved)

    @property
    def role(self) -> str:
        """The role discovery assigned: its owning tree, or a sidecar ``role:``."""
        return str(self.frontmatter.get("role") or "chat")

    @property
    def task_ids(self) -> tuple[str, ...]:
        """Tasks this model claims (``tasks:`` in the sidecar)."""
        v = self.frontmatter.get("tasks")
        if v is None:
            return ()
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, (list, tuple)):
            return ()
        return tuple(str(x).strip() for x in v
                     if isinstance(x, str) and x.strip())

    @property
    def vllm_image(self) -> str | None:
        """Per-model vLLM docker image override (sidecar `vllm_image:`).

        Overrides the profiles.yaml ``vllm.image`` / ``--vllm-image`` for this
        entry only. Returns None when not declared (uses the global default).
        """
        v = self.frontmatter.get("vllm_image")
        return str(v) if v else None

    # ── vLLM recipe keys (opt-in, verbatim; absent = let vLLM auto-detect) ──

    @property
    def vllm_quantization(self) -> str | None:
        """vLLM ``--quantization`` value (sidecar ``vllm_quantization:``).

        NOT the metadata ``quantization`` field (bits-per-weight) — this is
        the weight-quant *method* vLLM loads with (e.g. ``modelopt_mixed``).
        None lets vLLM auto-detect from the checkpoint config.
        """
        v = self.frontmatter.get("vllm_quantization")
        return str(v) if v else None

    @property
    def moe_backend(self) -> str | None:
        """vLLM ``--moe-backend`` value (``moe_backend:`` e.g. ``marlin``)."""
        v = self.frontmatter.get("moe_backend")
        return str(v) if v else None

    @property
    def mamba(self) -> dict | None:
        """The ``mamba:`` recipe mapping (hybrid/Mamba models), or None.

        Sub-keys render one flag each: ``backend`` → ``--mamba-backend``,
        ``ssm_cache_dtype`` → ``--mamba-ssm-cache-dtype``, ``philox_rounds`` →
        ``--mamba-cache-philox-rounds``, ``cache_mode`` → ``--mamba-cache-mode``,
        ``stochastic_rounding: true`` → ``--enable-mamba-cache-stochastic-rounding``.
        A non-mapping value is None here; the backend warns and skips it.
        """
        m = self.frontmatter.get("mamba")
        return dict(m) if isinstance(m, dict) and m else None

    @property
    def tool_call_parser(self) -> str | None:
        """vLLM ``--tool-call-parser`` (``tool_call_parser:``); also emits
        ``--enable-auto-tool-choice``. Chat role only."""
        v = self.frontmatter.get("tool_call_parser")
        return str(v) if v else None

    @property
    def reasoning_parser(self) -> str | None:
        """vLLM ``--reasoning-parser`` (``reasoning_parser:`` e.g.
        ``nemotron_v3``).  Distinct from llama.cpp's ``reasoning-format``
        (:attr:`reasoning_format`) — different server, different flag."""
        v = self.frontmatter.get("reasoning_parser")
        return str(v) if v else None

    @property
    def hf_repo(self) -> str | None:
        """Hugging Face repo id to serve, for backends that load safetensors.

        Resolved from an explicit ``hf_repo`` frontmatter field, else parsed
        out of ``hf_url`` (``https://huggingface.co/{owner}/{repo}``). Returns
        None when neither is declared (llama-server GGUFs then use the local
        file path instead).
        """
        repo = self.frontmatter.get("hf_repo")
        if repo:
            return str(repo)
        url = str(self.frontmatter.get("hf_url", "")).strip()
        if not url:
            return None
        m = re.search(r"huggingface\.co/([^/?#]+/[^/?#]+)", url)
        return m.group(1) if m else None

    @property
    def vram_mb(self) -> int:
        """Model file size in MB (used for 'smallest' selection)."""
        return self.size_mb

    @property
    def on_cpu(self) -> bool:
        """True when the model is served on the CPU (`device: cpu`)."""
        return utils.parse_device(self.frontmatter.get("device"))[0] == "cpu"

    @property
    def device(self) -> int | None:
        """Explicit GPU device index (for multi-GPU pinning), if declared.

        Returns None for CPU-served models (`device: cpu`).
        """
        value = utils.parse_device(self.frontmatter.get("device"))[0]
        return value if isinstance(value, int) else None

    @property
    def concurrency(self) -> int | None:
        """Explicit per-model concurrency limit, if declared."""
        v = self.frontmatter.get("concurrency")
        if v is None:
            return None
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    @property
    def description(self) -> str | None:
        return self.frontmatter.get("description")

    @property
    def explicit_id(self) -> bool:
        """True when the sidecar pins the id with ``model_id``/``id``."""
        return (self.frontmatter.get("model_id")
                or self.frontmatter.get("id")) is not None

    @property
    def source_id(self) -> str:
        """The pre-shorten id: the explicit pin, else the slugged stem."""
        raw = self.frontmatter.get("model_id") or self.frontmatter.get("id")
        if raw is not None:
            raw_str = str(raw).strip()
            if not re.match(r"^[A-Za-z0-9._-]+$", raw_str):
                raise ValueError(
                    f"model_id {raw_str!r} for {self.label} contains "
                    f"invalid characters (allowed: A-Za-z0-9._-)"
                )
            return raw_str
        return utils.slugify(str(self.stem))

    @property
    def template_id(self) -> str:
        """The id used as the llama-swap model key.

        Defaults to ``slugify(sidecar stem)`` shortened by the fleet token
        registry; an explicit ``model_id`` (or ``id``) frontmatter field
        overrides it verbatim and is validated to ``^[A-Za-z0-9._-]+$``
        (error on invalid). ``name`` is display-only and does not affect the id.
        """
        source = self.source_id
        if self.explicit_id:
            return source
        short = ids.shorten(source)
        if not short:
            raise ValueError(
                f"model id for {self.stem!r} shortens to empty; "
                f"check id_tokens.drop"
            )
        return short

    @property
    def capabilities(self) -> list[str]:
        """Declared capabilities (explicit; mmproj does not imply image/video)."""
        caps = [str(c) for c in (self.frontmatter.get("capabilities") or [])]
        return caps

    def view_for(self, include_mmproj: bool) -> Model:
        """Frontmatter view for a serving variant.

        The companion-off variant is this model itself: overlay keys are
        found only inside the mmproj block, so the base frontmatter already
        describes serving without the companion.  The companion-on variant
        is a cached shallow copy with the block merged over the frontmatter
        (single merge rule); resolved files are shared, the VRAM budget is
        rebuilt lazily so it binds to the view.  Models without a block
        return themselves either way (legacy behavior, untouched).
        """
        if (self._is_view or not include_mmproj
                or not (self.mmproj and self.mmproj.gguf_path)
                or not self.mmproj_overlay):
            return self
        if self._view_on is None:
            view = copy.copy(self)
            view.frontmatter = utils.merge_layer(
                self.frontmatter, self.mmproj_overlay,
                origin=f"mmproj:{self.stem}")
            view._vram = None
            view._view_on = None
            view._is_view = True
            self._view_on = view
        return self._view_on

    @property
    def freethought(self) -> float | None:
        """0.0 = readily refuses 'distasteful' topics; 1.0 = reasons about anything rationally."""
        v = self.frontmatter.get("freethought")
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    @property
    def mmproj_size_mb(self) -> int:
        if self.mmproj is not None:
            return self.mmproj.size_mb
        return 0

    def _image_token_value(self, key: str) -> int | None:
        """Validate a positive-integer image token frontmatter key."""
        v = self.frontmatter.get(key)
        if v is None or v == "":
            return None
        try:
            n = int(v)
        except (TypeError, ValueError):
            logger.warning("%s: %s: %r is not an integer; ignoring",
                           self.stem, key, v)
            return None
        if n <= 0:
            logger.warning("%s: %s: %d is not positive; ignoring",
                           self.stem, key, n)
            return None
        return n

    @property
    def image_min_tokens(self) -> int | None:
        """Sidecar ``image_min_tokens``: floor on image tokens per image.

        Dynamic-resolution vision models (Qwen-VL family) upscale small
        images to this token count; ``None`` (unset) means llama-server uses
        the model's own default. Only meaningful with an attached mmproj.
        """
        return self._image_token_value("image_min_tokens")

    @property
    def image_max_tokens(self) -> int | None:
        """Sidecar ``image_max_tokens``: cap on image tokens per image.

        Bounds the KV cost of large images. ``None`` (unset) keeps the model
        default — which can be very large (Qwen2.5-VL tops out at 16384
        tokens/image), so an explicit cap is the normal way to bound VRAM.
        """
        return self._image_token_value("image_max_tokens")

    @property
    def min_image_megapixels(self) -> float | None:
        """Sidecar ``min_image_megapixels``: the resolution budget to serve.

        The operator's knob for "how big an image must this model handle".
        ``None`` (unset) means no resolution budget is declared. ``0`` is
        meaningful and distinct: it says the model need not serve vision at
        all, which lets the planner shed the projector.

        Expressed in megapixels because that is the unit an operator thinks
        in; the conversion to tokens needs the projector geometry and is
        done by :attr:`min_image_tokens`.
        """
        v = self.frontmatter.get("min_image_megapixels")
        if v is None or v == "":
            return None
        try:
            mp = float(v)
        except (TypeError, ValueError):
            logger.warning("%s: min_image_megapixels: %r is not a number; "
                           "ignoring", self.stem, v)
            return None
        if mp < 0:
            logger.warning("%s: min_image_megapixels: %r is negative; "
                           "ignoring", self.stem, v)
            return None
        return mp

    @property
    def vision_geometry(self) -> ggufmeta.VisionGeometry | None:
        """Projector geometry read from the mmproj GGUF, if there is one."""
        mm = self.mmproj
        if mm is None or mm.gguf_path is None:
            return None
        return ggufmeta.vision_geometry(str(mm.gguf_path))

    @property
    def min_image_tokens(self) -> int | None:
        """The megapixel budget converted to image tokens, or None.

        None when no budget is declared, when it is zero, or when the
        projector does not scale with pixels (resampler/fixed-size), in
        which case the knob cannot be honoured and the caller warns.
        """
        mp = self.min_image_megapixels
        if not mp:
            return None
        geo = self.vision_geometry
        if geo is None or not geo.proportional:
            return None
        return round(mp * _PIXELS_PER_MEGAPIXEL / geo.pixels_per_token)

    @property
    def image_output_reserve_tokens(self) -> int:
        """Tokens reserved for the answer once the image has been seen.

        Sidecar ``image_output_reserve`` overrides the fleet default; a
        non-positive or malformed value falls back to the default.
        """
        v = self.frontmatter.get("image_output_reserve")
        if v is None or v == "":
            return _DEFAULT_IMAGE_OUTPUT_RESERVE
        try:
            n = int(v)
        except (TypeError, ValueError):
            logger.warning("%s: image_output_reserve: %r is not an integer; "
                           "using %d", self.stem, v, _DEFAULT_IMAGE_OUTPUT_RESERVE)
            return _DEFAULT_IMAGE_OUTPUT_RESERVE
        if n < 0:
            logger.warning("%s: image_output_reserve: %d is negative; using %d",
                           self.stem, n, _DEFAULT_IMAGE_OUTPUT_RESERVE)
            return _DEFAULT_IMAGE_OUTPUT_RESERVE
        return n

    def image_budget_warnings(self) -> None:
        """Warn once about image-budget declarations that cannot take effect.

        Called once per model from the planner. Three cases:

        * a resolution budget on a projector that does not scale with
          resolution — the knob is silently meaningless without this;
        * a budget larger than the model's declared cap — clamped, but the
          operator should know the two disagree;
        * ``min_image_megapixels: 0`` on a vision model — vision stops being
          required and may be shed, which is a real capability loss.
        """
        mp = self.min_image_megapixels
        if mp is None:
            return
        if mp == 0:
            if self.mmproj is not None or self.image_max_tokens:
                logger.warning(
                    "%s: min_image_megapixels=0 — vision is not required and "
                    "may be shed", self.stem)
            return
        if self.mmproj is None:
            logger.warning(
                "%s: min_image_megapixels=%g ignored: no vision projector",
                self.stem, mp)
            return
        geo = self.vision_geometry
        if geo is None or not geo.proportional:
            logger.warning(
                "%s: min_image_megapixels=%g ignored: projector %s does not "
                "scale with resolution (fixed/resampled token count)",
                self.stem, mp, geo.projector_type if geo else "unknown")
            return
        tokens = self.min_image_tokens
        cap = self.image_max_tokens
        if tokens and cap is not None and tokens > cap:
            logger.warning(
                "%s: min_image_megapixels=%g needs %d image tokens, above "
                "image_max_tokens=%d; the floor will be clamped",
                self.stem, mp, tokens, cap)

    def pass_through_metadata(self) -> dict:
        """Frontmatter fields exposed to clients, minus builder-consumed keys.

        The result is pass-through-by-default: any new field an agent writes in a
        sidecar flows through automatically. `capabilities` is builder-consumed
        (mapped to llama-swap's native capabilities block) and excluded here.
        Falsy-but-meaningful values (0, 0.0) are kept.
        """
        meta: dict = {}
        for k, v in self.frontmatter.items():
            if k in self.FIELDS or _CL_RE.match(k):
                continue
            if v is None or v == "" or (isinstance(v, (list, dict)) and len(v) == 0):
                continue
            if k not in self.KNOWN_METADATA:
                # difflib hint for likely typo
                import difflib
                close = difflib.get_close_matches(k, sorted(self.FIELDS | self.KNOWN_METADATA), n=1, cutoff=0.7)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                logger.warning("sidecar %s: unhandled frontmatter key %r%s -> passed through as metadata",
                               self.label, k, hint)
            meta[k] = copy.deepcopy(v)
        return meta

    def _param_counts(self) -> tuple[float, float]:
        """(total_B, active_B) in billions parsed from the `parameters` field."""
        raw = str(self.frontmatter.get("parameters", ""))
        nums = re.findall(r"(\d+(?:\.\d+)?)\s*([BM])", raw)
        if not nums:
            return (0.0, 0.0)

        def to_b(x: str, u: str) -> float:
            return float(x) * (1.0 if u == "B" else 1e-3)

        total = to_b(*nums[0])
        active = to_b(*nums[1]) if len(nums) > 1 else total
        return (total, active)

    def _quant_bits(self) -> float:
        """Approximate bits-per-weight for the `quantization` field."""
        q = str(self.frontmatter.get("quantization", "")).upper()
        q = re.sub(r"^(UD-|I1-|U-)?", "", q)
        table = {
            "Q2_K": 2.75, "Q3_K_S": 3.0, "Q3_K_M": 3.5, "Q3_K_L": 3.75,
            "Q4_0": 4.0, "Q4_1": 4.5, "Q4_K_S": 4.25, "Q4_K_M": 4.5, "Q4_K_XL": 4.5,
            "Q5_0": 5.0, "Q5_1": 5.5, "Q5_K_S": 5.25, "Q5_K_M": 5.5, "Q5_K_XL": 5.5,
            "Q6_K": 6.5, "Q8_0": 8.0, "Q8_K": 8.5,
            "F16": 16.0, "FP16": 16.0, "BF16": 16.0, "FP8": 8.0, "F32": 32.0,
            "IQ1": 1.5, "IQ2": 2.5, "IQ3": 3.5, "IQ4": 4.5,
        }
        for key, bits in table.items():
            if key in q:
                return bits
        return 0.0

    def _mtp_info(self) -> tuple[bool, int]:
        has_mtp = self.frontmatter.get("mtp")
        speculative = self.frontmatter.get("speculative")
        if not has_mtp and not (speculative
                                and "mtp" in _ref_name(speculative).lower()):
            return False, 0
        n_max = int(self.frontmatter.get("mtp_draft_n_max", _MTP_DRAFT_N_MAX))
        # Baked-in MTP (no companion GGUF): the target must actually
        # carry nextn layers.  Conversions sometimes strip them while
        # the sidecar keeps ``mtp:`` — llama-server then aborts on
        # gate feeds emission, measurement and throughput alike.
        if self.mtp is None and not self._gguf_has_real_mtp():
            return False, 0
        return True, n_max

    @property
    def mtp_baked_in(self) -> bool:
        """True when speculative decoding uses nextn layers in the main GGUF.

        The serve-correction table's ``mtp`` dimension means exactly this
        shape.  A separate draft companion is costed from file size by
        :meth:`vram.VramBudget.effective_static` at plan time, so a
        companion witness's delta must never be filed under (or looked up
        as) the baked-in row.  One predicate for both sides: the probe
        that writes the row and the packer that reads it.
        """
        return self.mtp is None and self._mtp_info()[0]

    @property
    def mtp_draft_p_min(self) -> float:
        """Min draft-token acceptance probability (`mtp_draft_p_min:`).

        Sidecar value wins, else the server default. Out-of-range or
        unreadable values warn and fall back to the default (never abort
        the run on a tuning knob).
        """
        raw = self.frontmatter.get("mtp_draft_p_min", _MTP_DRAFT_P_MIN)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = -1.0
        if not 0.0 <= value <= 1.0:
            logger.warning("%s: mtp_draft_p_min=%r outside [0, 1]; using %s",
                           self.stem, raw, _MTP_DRAFT_P_MIN)
            return float(_MTP_DRAFT_P_MIN)
        return value

    def _gguf_has_real_mtp(self) -> bool:
        """Header reality check for baked-in MTP; undecidable keeps intent."""
        path = self.gguf_path
        if path is None or not str(path).endswith(".gguf"):
            return True
        intr = self.file_intrinsics()
        if intr is not None and "mtp_baked" in intr:
            has = intr["mtp_baked"]
        else:
            has = utils.gguf_has_mtp_layers(str(path))
            self._stamp_file_value("mtp_baked", has)
        if has is False and not getattr(self, "_mtp_gate_logged", False):
            self._mtp_gate_logged = True
            logger.warning(
                "%s: sidecar declares mtp but the GGUF has no nextn layers "
                "(stripped by the conversion?) — serving without MTP; use a "
                "conversion that keeps them or declare the draft companion",
                self.stem)
        return has is not False

    def throughput_factor(self) -> float | None:
        """Heuristic relative throughput index (higher = faster). Not real tok/s.

        Combines MTP speedup (1 + draft_n * accept_prob) with a relative base from
        active param count and quantization bits. Use only for comparing models.
        """
        active = self._param_counts()[1]
        bits = self._quant_bits()
        if active <= 0 or bits <= 0:
            return None
        base = 54.0 / (active * bits)  # 12B Q4 ~= 1.0
        mtp_on, n_max = self._mtp_info()
        acc = self.frontmatter.get("mtp_accuracy")
        speedup = 1.0
        if mtp_on and acc is not None:
            try:
                speedup = 1.0 + float(n_max) * float(acc)
            except (TypeError, ValueError):
                speedup = 1.0
        return round(base * speedup, 3)


# ── File-type subclasses (chosen transparently by Model.from_file) ─────────
#
# Each parses its header once, lazily, into small scalars held in ``_header``
# — weight-file bytes are never cached. Tests register zero-IO fakes via
# Model.register_file_class() instead of touching disk.


class GGUFModel(Model):  # §SPEC_SPECIFICATION_METADATA_AUTHORED
    """Model backed by a GGUF file: arch/context/kind from one header walk."""

    def _load_header(self) -> tuple[str | None, bool, int | None]:
        """(arch, has_context_length, context_length), parsed once."""
        if not isinstance(self._header, tuple):
            path = self.gguf_path
            assert path is not None
            arch, has_ctx = utils.gguf_header_probe(path)
            ctx = utils.read_gguf_context_length(path)
            self._header = (arch, has_ctx, ctx)
        header: tuple[str | None, bool, int | None] = self._header
        return header

    @property
    def arch(self) -> str | None:
        return self._load_header()[0]

    @property
    def max_context(self) -> int | None:
        return self._load_header()[2]

    @property
    def kind(self) -> str:
        arch, has_ctx, _ = self._load_header()
        if arch:
            if any(rx.search(arch) for rx in _DIFFUSION_ARCH_RES):
                return "image"
            if has_ctx:
                return "text"
        return "unknown"


class SafetensorsModel(Model):  # §SPEC_SPECIFICATION_METADATA_AUTHORED
    """Model backed by a safetensors file: kind + VRAM numbers, parsed once."""

    def _load_header(self) -> dict:
        """``{"kind": ..., "nums": {cache_type: (mib, kv) or None}}``."""
        header = self._header
        if not isinstance(header, dict):
            path = self.gguf_path
            assert path is not None
            header = {"kind": utils.sniff_safetensors(path), "nums": {},
                      "path": path}
            self._header = header
        return header

    @property
    def kind(self) -> str:
        kind: str = self._load_header()["kind"]
        return kind

    def safetensors_numbers(self, cache_type: str = "q8_0") -> tuple[int, float] | None:
        header = self._load_header()
        nums: dict = header["nums"]
        if cache_type not in nums:
            try:
                nums[cache_type] = utils.estimate_safetensors(
                    header["path"], cache_type)
            except Exception:
                nums[cache_type] = None
        result: tuple[int, float] | None = nums[cache_type]
        return result