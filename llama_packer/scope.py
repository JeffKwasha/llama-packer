# llama_packer/scope.py
"""ScopeStack: the single select-and-set engine for sidecar data.

Every way llama-packer sets key/value pairs on a model's frontmatter is one
dumb algorithm applied at one of two precedence levels:

1. **defaults** — directory-scoped ``models.yaml`` mappings, folded
   outermost → innermost; the sidecar's own values win over all of them.
2. **rules** — pattern-scoped override rules (``when`` → settings), from
   ``profiles.yaml`` (global) and per-directory ``models.yaml``; last match
   wins per key, so inner scopes beat outer ones beat global.

A :class:`ScopeStack` is pushed once per scope during discovery's depth-first
walk (global rules first, then each ancestor directory), so both levels share
the same merge code and the same ordering.  After defaults and rules have had
their say, :meth:`ScopeStack.finalize` resolves backend inference and external
file references — the only remaining per-model step before planning.
"""

from __future__ import annotations

import logging

from llama_packer import roles, utils
from llama_packer.tasks import TaskCatalogue, resolve_tasks
from llama_packer.backends import BACKENDS, infer_backend, resolve_engines
from llama_packer.overrides import (
    compile_rule_list,
    resolve_setting_paths,
    rule_matches,
)

logger = logging.getLogger(__name__)


# Frontmatter keys whose correct value is a property of the model itself,
# not a serving choice.  They belong in sidecars (identity, file resolution,
# what the model *is*); fleet layers are for how it *behaves*.  Setting one
# in a scope's ``defaults:`` is legal but questionable — it papers over an
# incomplete sidecar — so it warns.  (Rules cannot set most of these at all;
# see the override rule key set in ``overrides``.)
INTRINSIC_KEYS = frozenset({
    "capabilities", "parameters", "quantization", "architecture",
    "base_model", "family", "finetune", "type",
})


class ScopeStack:  # §SPEC_SPECIFICATION_RULES
    """A depth-first stack of configuration scopes.

    Push one scope per level of the walk: the global ``overrides`` from
    profiles.yaml at the bottom, then each directory's ``models.yaml`` as
    discovery descends.  Defaults fold outermost → innermost with the sidecar
    on top; rules accumulate in application order so per-key last-match-wins
    naturally gives inner > outer > global.
    """

    def __init__(self, avail: dict | None = None, allowed: list[str] | None = None,
                 tasks=None):
        self._defaults: list[dict] = []          # one dict per open scope
        self._rule_counts: list[int] = []        # rules added by each scope
        self._rules: list[tuple] = []            # flat (when, settings), outer→inner
        # Backend-inference resources and enable/prefer list (profiles.yaml
        # ``backends:``); used by finalize().
        self.avail = avail or {}
        self.allowed = allowed
        #: Declared tasks (profiles.yaml ``tasks:``); finalize() reads the
        #: scheduling role a sidecar's task list implies.
        self.tasks = tasks if tasks is not None else TaskCatalogue.default()

    # ── scoping ──

    def push(self, cfg: dict | None, origin: str = "scope") -> None:
        """Enter a scope: layer its ``defaults`` and append its ``overrides``."""
        cfg = cfg or {}
        rules = compile_rule_list(cfg.get("overrides") or [], origin)
        defaults = cfg.get("defaults") or {}
        for k in defaults:
            if k in INTRINSIC_KEYS:
                logger.warning(
                    "%s defaults: %r is an intrinsic model property — "
                    "declare it in sidecars instead of layering it from "
                    "fleet config", origin, k)
        self._defaults.append(defaults)
        self._rule_counts.append(len(rules))
        self._rules.extend(rules)

    def pop(self) -> None:
        """Leave the most recent scope."""
        if not self._rule_counts:
            raise RuntimeError("ScopeStack.pop() with no pushed scope")
        n = self._rule_counts.pop()
        if n:
            del self._rules[-n:]
        self._defaults.pop()

    # ── layer 1: defaults ──

    @property
    def defaults(self) -> dict:
        """Folded defaults of every open scope, outermost → innermost.

        One merge rule everywhere (:func:`llama_packer.utils.merge_layer`):
        dicts merge per key, lists union-append, ``None`` deletes.
        """
        merged: dict = {}
        for d in self._defaults:
            merged = utils.merge_layer(merged, d, origin="defaults")
        return merged

    def merge_defaults(self, frontmatter: dict) -> dict:
        """Sidecar frontmatter layered over folded scope defaults.

        Same single merge rule: the sidecar wins per key/sub-key, appends
        to default lists, and deletes with ``None``.
        """
        return utils.merge_layer(self.defaults, frontmatter,
                                 origin="sidecar")

    # ── layer 2: rules ──

    def apply_rules(self, model) -> set[str]:
        """Apply every open scope's override rules to *model* in place.

        Last match wins per key across rules; the collected settings then
        merge over the frontmatter with the single merge rule (dicts merge,
        lists append, ``None`` deletes).  Returns the set of frontmatter
        keys that changed, so the caller can invalidate derived state (see
        :data:`COMPANION_KEYS`).
        """
        updates: dict = {}
        for when, settings in self._rules:
            if rule_matches(when, model):
                for k, v in settings.items():
                    prev = model.frontmatter.get(k)
                    if prev is not None and prev != v:
                        logger.debug("override: %s: %s %r -> %r",
                                     model.stem, k, prev, v)
                    updates[k] = v
        model.frontmatter = utils.merge_layer(model.frontmatter, updates,
                                              origin="override")
        return set(updates)

    # ── post-merge finalization ──

    def annotate_tasks(self, model) -> None:
        """Resolve the model's declared tasks before companions are built."""
        model.tasks_resolved = (
            resolve_tasks(model.task_ids, self.tasks, logger, stem=model.stem)
            if self.tasks else ())

    def _apply_placement(self, model) -> None:
        """Place a model from its role and the tasks it serves.

        Precedence: an explicit sidecar ``device:`` wins; otherwise a task's
        ``device:`` requirement, then the role's ``device:`` policy.  All
        three use :func:`llama_packer.utils.parse_device`: ``cpu`` or a GPU
        index; unset means "no explicit placement".
        """
        if model.frontmatter.get("device") is not None:
            side, _ = utils.parse_device(model.frontmatter.get("device"))
            catalogue = self.tasks
            declared = {t.device for t in ((catalogue.get(tid) if catalogue
                                           else None)
                                          for tid in model.task_ids)
                        if t is not None and t.device is not None}
            if len(declared) == 1:
                wanted = next(iter(declared))
                if wanted != side:
                    logger.warning(
                        "%s: sidecar device %s wins over the task's %s",
                        model.stem, side if side is not None else "auto",
                        wanted)
            return
        devices = {t.device for t in model.tasks_resolved
                   if t.device is not None}
        if len(devices) > 1:
            logger.warning("%s: tasks disagree on placement (%s); leaving "
                           "the device unset", model.stem,
                           ", ".join(sorted(map(str, devices))))
            return
        task_device = next(iter(devices), None)
        spec = roles.get(model.role)
        role_device = spec.device if spec is not None else None
        if (task_device is not None and role_device is not None
                and task_device != role_device):
            logger.warning(
                "%s: task requires device %s but role %r is %s; using %s",
                model.stem, task_device, model.role, role_device, task_device)
        chosen = task_device if task_device is not None else role_device
        if chosen is not None:
            model.frontmatter["device"] = chosen

    def finalize(self, model) -> None:
        """Backend selection/inference + external file resolution for *model*.

        Runs after defaults and rules are fully applied, so inference sees the
        final ``backend``/``hf_repo`` and path references resolve against the
        final values.  Models with unresolved errors are flagged with
        ``model._override_error`` (already logged) for the writer to skip.
        """
        errors: list[str] = []
        engines = model.engines
        backend_name = model.frontmatter.get("backend")
        if backend_name is not None:
            logger.warning("%s: backend: is not a sidecar key; declare "
                           "engines: [<engine>]", model.stem)
        if engines:
            resolved, reasons = resolve_engines(model, engines, self.avail,
                                                self.allowed)
            if resolved is not None:
                logger.debug("override: %s: engines: resolved to %r",
                             model.stem, resolved)
                model.frontmatter["backend"] = resolved
            else:
                detail = "; ".join(f"{name}: {why}"
                                   for name, why in reasons.items())
                errors.append(
                    f"engines: none of {', '.join(engines)} can serve "
                    f"{model.stem} (role {model.role}) — {detail}")
        elif not model.stub:
            sidecar = model.md_path.name if model.md_path else model.stem
            errors.append(
                f"engines: required — {sidecar} must declare the engines "
                "that can load it, e.g. engines: [llama-server]")
        else:
            inferred = infer_backend(model, self.avail, allowed=self.allowed)
            if inferred is not None:
                logger.debug("override: %s: inferred backend %r",
                             model.stem, inferred)
                model.frontmatter["backend"] = inferred
            else:
                model_file = str(model.gguf_path) if model.gguf_path else (
                    model.hf_repo or "no file")
                fmt = (model.gguf_path.suffix.lower() if model.gguf_path
                       else "hf_repo" if model.hf_repo else "none")
                reason = f"No backend supports {model_file} in {model.md_path} (role {model.role}, format {fmt!r})"
                needed = {t.endpoint for t in model.tasks_resolved}
                covered = [b for b in BACKENDS.values()
                           if fmt in b.formats and needed <= b.endpoints]
                if covered and not any(b.is_available(self.avail or {}) for b in covered):
                    logger.warning("%s — install the binary or pass "
                                   "--llama-server <path>", reason)
                else:
                    logger.info("%s", reason)
                model._override_error = reason

        self._apply_placement(model)
        errors += resolve_setting_paths(model)

        if errors:
            for e in errors:
                logger.error("override: skipping %s: %s", model.stem, e)
            model._override_error = errors[0]
