"""Model id shortening: the fleet token registry.

Codes and phrases are operator data from ``profiles.yaml id_tokens:``. The
transform is a pure function of that table and the input id: longest match
first, one left-to-right pass, untouched spans preserved byte for byte.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Mapping

log = logging.getLogger(__name__)

_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_PHRASE_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_TOKEN_RE = re.compile(r"[^-_.]+")
_KEYS = frozenset({"short", "drop", "legacy_aliases"})
_DROP = "drop"


@dataclass(frozen=True)
class _Registry:
    phrases: Mapping[tuple[str, ...], str]
    drop: frozenset[tuple[str, ...]]
    max_len: int


_EMPTY = _Registry({}, frozenset(), 1)
_registry = _EMPTY
_legacy = False


def _tokenize(text: str) -> tuple[list[str], list[str]]:
    tokens: list[str] = []
    seps: list[str] = []
    pos = 0
    for match in _TOKEN_RE.finditer(text):
        tokens.append(match.group())
        seps.append(text[pos:match.start()])
        pos = match.end()
    seps.append(text[pos:])
    return tokens, seps


def _match(tokens: list[str], i: int, registry: _Registry,
           disabled: frozenset[str]) -> tuple[int, str | None]:
    limit = min(registry.max_len, len(tokens) - i)
    for length in range(limit, 0, -1):
        phrase = tuple(token.lower() for token in tokens[i:i + length])
        if phrase in registry.phrases:
            code = registry.phrases[phrase]
            if code not in disabled:
                return length, code
            continue
        if phrase in registry.drop and _DROP not in disabled:
            return length, None
    return 0, None


def _shorten(text: str, disabled: frozenset[str] = frozenset()) -> str:
    tokens, seps = _tokenize(text)
    out: list[str] = []
    started = False
    i = 0
    while i < len(tokens):
        length, code = _match(tokens, i, _registry, disabled)
        if not length:
            out.append((seps[i] if started else "") + tokens[i])
            started = True
            i += 1
            continue
        if code is not None:
            out.append((seps[i] if started else "") + code)
            started = True
        i += length
    if started:
        out.append(seps[len(tokens)])
    return "".join(out)


def _applied_codes(text: str) -> list[str]:
    tokens, _seps = _tokenize(text)
    codes: list[str] = []
    i = 0
    while i < len(tokens):
        length, code = _match(tokens, i, _registry, frozenset())
        if not length:
            i += 1
            continue
        if code is None:
            codes.append(_DROP)
        else:
            codes.append(code)
        i += length
    return codes


def _phrases(raw: object) -> list[str] | None:
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    return None


def _contains_phrase(tokens: tuple[str, ...], phrases: set) -> bool:
    for i in range(len(tokens)):
        for length in range(1, len(tokens) - i + 1):
            if tokens[i:i + length] in phrases:
                return True
    return False


def _parse(cfg: dict | None) -> tuple[_Registry, bool]:
    if cfg is None:
        return _EMPTY, False
    if not isinstance(cfg, dict):
        log.warning("id_tokens: must be a mapping; ignoring it")
        return _EMPTY, False
    candidates: list[tuple[str, list[str]]] = []
    owners: dict[str, str] = {}
    short = cfg.get("short")
    if short is not None and not isinstance(short, dict):
        log.warning("id_tokens.short: must be a mapping; ignoring it")
    elif isinstance(short, dict):
        for code, raw in short.items():
            code_s = str(code)
            if not _CODE_RE.fullmatch(code_s):
                log.warning("id_tokens.short: code %r must match "
                            "^[a-z0-9][a-z0-9_-]*$; ignoring it", code)
                continue
            phrases = _phrases(raw)
            if not phrases:
                log.warning("id_tokens.short.%s: expected a phrase or a list "
                            "of phrases; ignoring it", code_s)
                continue
            good: list[str] = []
            skip = False
            for phrase in phrases:
                phrase_l = phrase.lower()
                if not _PHRASE_RE.fullmatch(phrase_l):
                    log.warning("id_tokens.short.%s: %r is not a phrase "
                                "(lowercase words joined by '-'); ignoring it",
                                code_s, phrase)
                    skip = True
                    break
                other = owners.get(phrase_l)
                if other is not None and other != code_s:
                    log.warning("id_tokens.short: phrase %r appears under %r "
                                "and %r; keeping %r", phrase_l, other, code_s,
                                other)
                    skip = True
                    break
                good.append(phrase_l)
            if skip or not good:
                continue
            for phrase_l in good:
                owners[phrase_l] = code_s
            candidates.append((code_s, good))
    drop: set[tuple[str, ...]] = set()
    raw_drop = cfg.get("drop")
    if raw_drop is not None:
        phrases = _phrases(raw_drop)
        if phrases is None:
            log.warning("id_tokens.drop: expected a phrase or a list; "
                        "ignoring it")
        else:
            for phrase in phrases:
                phrase_l = phrase.lower()
                if not _PHRASE_RE.fullmatch(phrase_l):
                    log.warning("id_tokens.drop: %r is not a phrase; ignoring "
                                "it", phrase)
                    continue
                if phrase_l in owners:
                    log.warning("id_tokens: %r is both shortened and dropped; "
                                "ignoring the drop", phrase_l)
                    continue
                drop.add(tuple(phrase_l.split("-")))
    phrase_map: dict[tuple[str, ...], str] = {}
    phrase_tokens = {tuple(p.split("-")) for p in owners}
    for code_s, phrases in candidates:
        code_tokens = tuple(re.split(r"[-_]", code_s))
        if _contains_phrase(code_tokens, phrase_tokens):
            log.warning("id_tokens.short: code %r contains a registered "
                        "phrase; ignoring it", code_s)
            continue
        for phrase in phrases:
            phrase_map[tuple(phrase.split("-"))] = code_s
    legacy = cfg.get("legacy_aliases", False)
    if not isinstance(legacy, bool):
        log.warning("id_tokens.legacy_aliases: %r is not a boolean; using "
                    "false", legacy)
        legacy = False
    max_len = max((len(p) for p in phrase_map), default=1)
    return _Registry(phrase_map, frozenset(drop), max_len), legacy


def configure(cfg: dict | None) -> None:  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Replace the registry from ``profiles.yaml id_tokens:``.

    Invalid entries warn and are skipped: ``check_profiles`` is the fatal
    gate for the CLI, and this stays usable for direct library callers.
    """
    global _registry, _legacy
    _registry, _legacy = _parse(cfg)


def reset() -> None:  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Restore the import-time empty registry."""
    global _registry, _legacy
    _registry = _EMPTY
    _legacy = False


def shorten(text: str) -> str:  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Replace registered phrases by their codes, preserving everything else."""
    return _shorten(text)


def validate(cfg: object) -> list[str]:  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Shape and vocabulary problems in an ``id_tokens`` block."""
    if cfg is None:
        return []
    if not isinstance(cfg, dict):
        return ["id_tokens: must be a mapping"]
    problems: list[str] = []
    for key in cfg:
        if key not in _KEYS:
            problems.append(f"id_tokens: unknown key {key!r}")
    owners: dict[str, str] = {}
    short = cfg.get("short")
    if short is not None:
        if not isinstance(short, dict):
            problems.append("id_tokens.short: must be a mapping of code to "
                            "phrases")
        else:
            for code, raw in short.items():
                code_s = str(code)
                if not _CODE_RE.fullmatch(code_s):
                    problems.append(
                        f"id_tokens.short.{code_s}: code must match "
                        "^[a-z0-9][a-z0-9_-]*$")
                    continue
                phrases = _phrases(raw)
                if not phrases:
                    problems.append(f"id_tokens.short.{code_s}: expected a "
                                    "phrase or a list of phrases")
                    continue
                for phrase in phrases:
                    phrase_l = phrase.lower()
                    if not _PHRASE_RE.fullmatch(phrase_l):
                        problems.append(
                            f"id_tokens.short.{code_s}: {phrase!r} is not a "
                            "phrase (lowercase words joined by '-')")
                        continue
                    other = owners.get(phrase_l)
                    if other is not None and other != code_s:
                        problems.append(
                            f"id_tokens.short: phrase {phrase_l!r} appears "
                            f"under {other!r} and {code_s!r}")
                    else:
                        owners[phrase_l] = code_s
    drop: list[str] = []
    raw_drop = cfg.get("drop")
    if raw_drop is not None:
        phrases = _phrases(raw_drop)
        if phrases is None:
            problems.append("id_tokens.drop: expected a phrase or a list")
        else:
            for phrase in phrases:
                phrase_l = phrase.lower()
                if not _PHRASE_RE.fullmatch(phrase_l):
                    problems.append(f"id_tokens.drop: {phrase!r} is not a "
                                    "phrase (lowercase words joined by '-')")
                    continue
                if phrase_l in owners:
                    problems.append(f"id_tokens: {phrase_l!r} is both "
                                    "shortened and dropped")
                drop.append(phrase_l)
    for code_s in {c for c in owners.values()}:
        code_tokens = tuple(re.split(r"[-_]", code_s))
        if _contains_phrase(code_tokens, {tuple(p.split("-"))
                                          for p in owners}):
            problems.append(f"id_tokens.short.{code_s}: a code may contain "
                            "a registered phrase as a token run")
    legacy = cfg.get("legacy_aliases")
    if legacy is not None and not isinstance(legacy, bool):
        problems.append("id_tokens.legacy_aliases: must be a boolean")
    return problems


def collapsing_codes(left: str, right: str, *,  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
                     left_shortenable: bool = True,
                     right_shortenable: bool = True) -> tuple[str, ...]:
    """Codes whose removal would stop *left* and *right* from collapsing.

    A non-shortenable side is an explicit ``model_id``: it is never
    re-shortened and never blamed for a collision.
    """
    if left == right:
        return ()
    sides = []
    if left_shortenable:
        sides.append(left)
    if right_shortenable:
        sides.append(right)
    applied: list[str] = []
    for text in sides:
        for code in _applied_codes(text):
            if code not in applied:
                applied.append(code)
    if not applied:
        return ()
    causes = tuple(code for code in applied
                   if any(_shorten(text, frozenset({code})) != _shorten(text)
                          for text in sides))
    return causes or tuple(applied)


def legacy_aliases() -> bool:  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Whether entries also carry their full pre-shorten id as an alias."""
    return _legacy


configure(None)
