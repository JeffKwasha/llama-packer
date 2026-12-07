"""The task catalogue: what a model does, where it is served, how it is sized.

A task is declared in ``profiles.yaml tasks:``. It names one kind of work,
the endpoint that work is served at, the scheduling role it implies, and —
for chat-sized work — the serving demand the planner must meet. Tasks
sharing an endpoint are aliases of one serving: one process covers them,
and they evict each other by request rather than loading twice.

The code hardcodes only the contract a declaration is checked against: the
endpoint ids (:mod:`llama_packer.endpoints`) and the scheduling roles
(:mod:`llama_packer.roles`). The vocabulary of tasks belongs to the
operator; an undeclared id is not a task.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace
from typing import Mapping

from llama_packer.consts import KNOWN_CAPABILITIES
from llama_packer.endpoints import ENDPOINTS
from llama_packer.utils import parse_ctx_size, parse_device, slugify

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_SHORT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class Task:  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """One kind of work: an id, its endpoint, and its demand."""

    id: str
    endpoint: str
    intent: str = ""
    #: Placement requirement: ``cpu``, a GPU index, or None.
    device: str | int | None = None
    #: Minimum serving an entry must afford to satisfy this task.
    min_context: int = 0
    #: Ceiling on the served context for this task, in tokens.
    max_context: int | None = None
    min_parallel: int = 1
    require: frozenset[str] = frozenset()
    keep: frozenset[str] = frozenset()
    sacrifice: tuple[str, ...] | None = ()
    #: Slot exponent B for this task's solve; None falls back to
    #: ``matrix.parallel_power``.  High buys slots, low keeps context.
    parallel_power: float | None = None
    #: Idle-unload lifetime for an entry serving this task, in seconds.
    #: ``0`` means "no idle unload". Smallest declared lifetime wins.
    ttl: int | None = None
    #: Entry-id segment, when it differs from the slugged task id.
    short: str | None = None

    @property
    def id_segment(self) -> str:
        """The ``<category>`` segment an entry id carries for this task."""
        return self.short or slugify(self.id)

    def satisfied_by(self, ctx: int, parallel: int) -> bool:
        """True when an entry served at (ctx, parallel) meets this demand."""
        return ctx >= self.min_context and parallel >= self.min_parallel


@dataclass(frozen=True)
class TaskCatalogue:  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """The tasks declared in ``profiles.yaml tasks:``."""

    by_id: Mapping[str, Task] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.by_id)

    def get(self, name: str) -> Task | None:
        return self.by_id.get(name)

    def max_context_for(self, task_ids) -> int | None:
        """Tightest declared ``max_context`` among *task_ids*, or None."""
        caps = [t.max_context for t in (self.get(i) for i in task_ids)
                if t is not None and t.max_context is not None]
        return min(caps) if caps else None

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(self.by_id)

    @classmethod
    def default(cls) -> "TaskCatalogue":
        """The packaged task catalogue, used when no profiles file is given."""
        try:
            import importlib.resources

            import yaml

            path = importlib.resources.files("llama_packer").joinpath(
                "profiles.yaml")
            cfg = yaml.safe_load(path.read_text()) or {}
            return cls.from_cfg(cfg.get("tasks"))
        except Exception:
            return cls()

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "TaskCatalogue":
        """Parse ``tasks:`` from profiles.yaml.

        A malformed declaration is warned about and dropped rather than
        failing the pack: a bad task must not take the fleet offline.
        """
        by_id: dict[str, Task] = {}
        for name, spec in (cfg or {}).items():
            task = _parse(name, spec)
            if task is not None:
                by_id[task.id] = task
        seen: dict[str, str] = {}
        for task in by_id.values():
            prev = seen.get(task.id_segment)
            if prev is not None:
                log.warning("tasks: %s and %s share id segment %r; entry ids "
                            "will collide", prev, task.id, task.id_segment)
            else:
                seen[task.id_segment] = task.id
        return cls(by_id=by_id)


def _parse(name: object, spec: object) -> Task | None:
    if not isinstance(name, str) or not _ID_RE.match(name.strip()):
        log.warning("tasks: %r is not a task id (lowercase letters, digits, "
                    "'.', '-', '_'); ignoring it", name)
        return None
    task_id = name.strip()
    if isinstance(spec, int) and not isinstance(spec, bool):
        spec = {"min_context": spec}
    if not isinstance(spec, dict):
        log.warning("tasks: %s is not a mapping; ignoring it", task_id)
        return None
    endpoint = spec.get("endpoint")
    if endpoint not in ENDPOINTS:
        log.warning("tasks: %s.endpoint=%r is not an endpoint (one of %s); "
                    "ignoring the task", task_id, endpoint,
                    ", ".join(sorted(ENDPOINTS)))
        return None
    task = Task(task_id, str(endpoint))
    changes: dict = {}
    for key, value in spec.items():
        if key == "endpoint":
            continue
        if key == "intent":
            changes["intent"] = str(value)
        elif key == "device":
            dev, problem = parse_device(value)
            if problem:
                log.warning("tasks: %s.device=%r is %s; ignoring it",
                            task_id, value, problem)
                continue
            changes["device"] = dev
        elif key == "max_context":
            parsed = parse_ctx_size(value)
            if parsed is None or parsed <= 0:
                log.warning("tasks: %s.max_context=%r is not a positive size; "
                            "ignoring it", task_id, value)
                continue
            changes["max_context"] = parsed
        elif key == "min_context":
            parsed = parse_ctx_size(value)
            if parsed is None or parsed <= 0:
                log.warning("tasks: %s.min_context=%r is not a positive size; "
                            "ignoring it", task_id, value)
                continue
            changes["min_context"] = parsed
        elif key == "min_parallel":
            if not isinstance(value, int) or isinstance(value, bool) \
                    or value < 1:
                log.warning("tasks: %s.min_parallel=%r is not a positive "
                            "integer; ignoring it", task_id, value)
                continue
            changes["min_parallel"] = value
        elif key == "parallel_power":
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or value < 0):
                log.warning("tasks: %s.parallel_power=%r is not a non-negative "
                            "number; ignoring it", task_id, value)
                continue
            changes["parallel_power"] = float(value)
        elif key == "ttl":
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 0:
                log.warning("tasks: %s.ttl=%r is not a non-negative integer; "
                            "ignoring it", task_id, value)
                continue
            changes["ttl"] = value
        elif key == "short":
            if not isinstance(value, str) or not _SHORT_RE.fullmatch(value):
                log.warning("tasks: %s.short=%r must match "
                            "^[a-z0-9][a-z0-9_-]*$; ignoring it",
                            task_id, value)
                continue
            changes["short"] = value
        elif key in ("require", "keep"):
            if not isinstance(value, (list, tuple)):
                log.warning("tasks: %s.%s=%r is not a list of capabilities; "
                            "ignoring it", task_id, key, value)
                continue
            unknown = [str(v) for v in value
                       if str(v) not in KNOWN_CAPABILITIES]
            if unknown:
                log.warning("tasks: %s.%s names unknown capabilities %s; "
                            "ignoring them", task_id, key, ", ".join(unknown))
            changes[key] = frozenset(
                str(v) for v in value if str(v) in KNOWN_CAPABILITIES)
        elif key == "sacrifice":
            if not isinstance(value, (list, tuple)):
                log.warning("tasks: %s.sacrifice=%r is not a list; ignoring "
                            "it", task_id, value)
                continue
            changes[key] = tuple(str(v) for v in value)
        elif key == "role":
            log.warning("tasks: %s.role is retired; the model declares its "
                        "role (sidecar role: or dirs:)", task_id)
        else:
            log.warning("tasks: %s.%s is not a task key; ignoring it",
                        task_id, key)
    return replace(task, **changes)


def validate_task_ids(raw: object, catalogue: TaskCatalogue) -> list[str]:  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """Shape and vocabulary errors in a sidecar's ``tasks:`` value.

    Returns human messages (empty when sound).  Absence is not an error: a
    stub/orphan has no claim to make.
    """
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ["tasks: must be a list of task names"]
    if not raw:
        return ["tasks: must name at least one task"]
    problems: list[str] = []
    for name in raw:
        if not isinstance(name, str) or not name.strip():
            problems.append(f"tasks: {name!r} is not a task name")
        elif catalogue.get(name.strip()) is None:
            problems.append(f"tasks: {name!r} is not a declared task")
    return problems


def resolve_tasks(tags: object, catalogue: TaskCatalogue,  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
                  log_=None, stem: str | None = None) -> tuple[Task, ...]:
    """Resolve a sidecar's ``tasks:`` ids against the catalogue.

    An undeclared id is warned about and ignored, so the effective tasks
    are always exactly the subset of ``profiles.yaml`` the operator wrote.
    A bare string is one task; no tags means no demands.
    """
    log_ = log_ or log
    who = f"{stem}: tasks:" if stem else "tasks:"
    if tags is None:
        return ()
    if isinstance(tags, str):
        tags = [tags]
    if not isinstance(tags, (list, tuple)):
        log_.warning("%s %r is not a list of task names; ignoring it",
                     who, tags)
        return ()
    out: list[Task] = []
    for tag in tags:
        if not isinstance(tag, str):
            log_.warning("%s %r is not a task name; ignoring it", who, tag)
            continue
        task = catalogue.get(tag.strip())
        if task is None:
            log_.warning("%s %r is not a declared task; ignoring it "
                         "(declared: %s)", who, tag.strip(),
                         ", ".join(catalogue.order) or "(none)")
            continue
        if task not in out:
            out.append(task)
    return tuple(out)


def validate_short_ids(tasks_cfg: object) -> list[str]:  # §SPEC_SPECIFICATION_MANAGEMENT_TASKS
    """Authoring-time problems in ``tasks.<id>.short`` values.

    Invalid task ids are out of scope here: the runtime ``_parse`` drops them
    with a warning.
    """
    if tasks_cfg is None:
        return []
    if not isinstance(tasks_cfg, dict):
        return ["tasks: must be a mapping"]
    declared: dict[str, str] = {}
    problems: list[str] = []
    for name, spec in tasks_cfg.items():
        if not isinstance(name, str) or not _ID_RE.match(name.strip()):
            continue
        task_id = name.strip()
        if not isinstance(spec, dict):
            continue
        short = spec.get("short")
        if short is None:
            continue
        if not isinstance(short, str) or not _SHORT_RE.fullmatch(short):
            problems.append(f"tasks.{task_id}.short={short!r} must match "
                            "^[a-z0-9][a-z0-9_-]*$")
            continue
        declared[task_id] = short
    # Two collision theories, deliberately both kept: the effective map is the
    # segment actually emitted, while the full-slug loop is the authored id,
    # which a shortened other task never emits.  Skip a pair the map already
    # reported so one mistake gets one message.
    by_id: dict[str, str] = {}
    first_for: dict[str, str] = {}
    for name in tasks_cfg:
        if not isinstance(name, str) or not _ID_RE.match(name.strip()):
            continue
        task_id = name.strip()
        segment = declared.get(task_id, slugify(task_id))
        by_id[task_id] = segment
        prev = first_for.get(segment)
        if prev is not None:
            problems.append(f"tasks.{prev} and tasks.{task_id} share effective "
                            f"id segment {segment!r}")
        else:
            first_for[segment] = task_id
    for task_id, short in declared.items():
        for other in tasks_cfg:
            if not isinstance(other, str):
                continue
            other_id = other.strip()
            if other_id == task_id:
                continue
            if short == slugify(other_id):
                if by_id.get(task_id) == by_id.get(other_id):
                    continue
                problems.append(f"tasks.{task_id}.short={short!r} equals "
                                f"task {other_id!r}'s full id segment")
    return problems
