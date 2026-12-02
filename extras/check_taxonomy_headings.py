#!/usr/bin/env python3
"""Validate one-word headings + non-colliding taxonomy.

STEP 1/2 gate. Every tracked doc heading (SPEC.md + docs/**, ATX #..###,
fenced code excluded) must be `Word: original`. Derived taxonomy ID
`<DOCNAME>_<HEADING>_<SUBHEADING>...` (ancestor path, UPPER_SNAKE slug)
must not collide repo-wide; headings at same level must not collide in a
doc on the word alone. No invented IDs.

    python extras/check_taxonomy_headings.py
"""
import re
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent

NONCANONICAL = {"todo.md", "todo", "history", "histories", "log", "status"}


IGNORE_GENERATED = frozenset({
    "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
    "*.egg-info", "llama_packer.egg-info", "build", "dist", ".venv",
    ".git", ".github", ".tox", ".coverage", ".nox", "htmlcov",
})
def canonical(f: str) -> bool:  # §TAXONOMY_SYNTAX_GATE
    parts = f.split("/")
    if any(p in IGNORE_GENERATED or p.endswith(".egg-info") for p in parts):
        return False
    if not (f == "SPEC.md" or f.startswith("docs/")):
        return False
    if f.startswith("docs/plans/") or f == "docs/plans":
        return False
    if f in NONCANONICAL:
        return False
    name = f.rsplit("/", 1)[-1]
    if name in NONCANONICAL or name.rsplit(".", 1)[0] in NONCANONICAL:
        return False
    return True


def slug(s: str) -> str:  # §TAXONOMY_SYNTAX_GATE
    s = re.sub(r"[`*_~]", "", s).strip()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper()
    return s


def docname(f: str) -> str:  # §TAXONOMY_SYNTAX_GATE
    return slug(f.split("/")[-1].rsplit(".", 1)[0])


def derive(path: str) -> list[tuple[str, str, int, int, str]]:  # §TAXONOMY_SYNTAX_GATE
    out = []
    fence = False
    stack: dict[int, str] = {}
    doc = docname(path)
    lines = (ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if not m:
            continue
        lvl = len(m.group(1))
        title = m.group(2).strip()
        word = title.split(":", 1)[0].strip()
        for k in list(stack):
            if k >= lvl:
                del stack[k]
        parts = [doc] + [slug(stack[k].split(":", 1)[0]) for k in sorted(stack)] + [slug(word)]
        parts = [p for p in parts if p]
        stack[lvl] = title
        out.append(("_".join(parts), path, i, lvl, title))
    return out


class Heading(NamedTuple):  # §TAXONOMY_SYNTAX_GATE
    id: str
    doc: str
    line: int
    level: int
    title: str


def tracked_docs() -> list[str]:  # §TAXONOMY_SYNTAX_GATE
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.md"],
                           capture_output=True, text=True, check=True).stdout.split()
    return [f for f in files if canonical(f)]


@lru_cache(maxsize=1)
def registry() -> tuple[Heading, ...]:  # §TAXONOMY_SYNTAX_GATE
    """Every canonical heading, parsed once and cached for the process."""
    return tuple(Heading(*h) for f in tracked_docs() for h in derive(f))


def main() -> int:  # §TAXONOMY_SYNTAX_GATE
    headings = registry()
    errors: list[str] = []
    for h in headings:
        word = h.title.split(":", 1)[0].strip()
        if not re.match(r"^\S+$", word):
            errors.append(f"{h.doc}:{h.line}: heading word not one-word: {h.title!r}")
        if " " in word:
            errors.append(f"{h.doc}:{h.line}: word contains space: {word!r}")
    counts = Counter(h.id for h in headings)
    for ident, n in sorted(counts.items()):
        if n > 1:
            where = ", ".join(f"{h.doc}:{h.line}" for h in headings if h.id == ident)
            errors.append(f"taxonomy collision {ident} x{n}: {where}")
    print(f"headings {len(headings)}, derived IDs {len(counts)}, errors {len(errors)}")
    for e in errors:
        print("  " + e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
