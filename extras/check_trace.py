#!/usr/bin/env python3
"""Verify docs-derived taxonomy IDs and their `§ID` citations. See docs/taxonomy.md.

    python extras/check_trace.py
"""
import ast
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRAS = ROOT / "extras"
if str(EXTRAS) not in sys.path:
    sys.path.insert(0, str(EXTRAS))

from check_taxonomy_headings import canonical, derive  # noqa: E402

ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:_[A-Z0-9_]+)+$")
CITE_RE = re.compile(r"§\s*\b([A-Z][A-Z0-9_]+_[A-Z0-9_]+)\b")
VALIDATES_RE = re.compile(r"\bValidates\s*:", re.IGNORECASE)


def tracked_docs() -> list[str]:
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.md"],
        capture_output=True, text=True, check=True).stdout.split()
    return [f for f in files if canonical(f)]


def doc_nodes() -> list[tuple[str, str, int]]:
    """(id, doc, line) for every canonical heading."""
    return [(ident, doc, line)
            for path in tracked_docs()
            for ident, doc, line, _lvl, _title in derive(path)]


def scan_tests() -> tuple[set[str], dict[str, set[str]], list[str]]:
    """Defined tests, `§ID`s on each test's name line, `Validates` remnants."""
    defined: set[str] = set()
    cited: dict[str, set[str]] = {}
    problems: list[str] = []
    for path in (ROOT / "tests").rglob("*.py"):
        text = path.read_text()
        lines = text.splitlines()
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.FunctionDef) \
                    or not node.name.startswith("test_"):
                continue
            defined.add(node.name)
            name_line = lines[node.lineno - 1] if node.lineno - 1 < len(lines) else ""
            cited[node.name] = set(CITE_RE.findall(name_line))
            source = ast.get_source_segment(text, node) or ""
            if VALIDATES_RE.search(source):
                problems.append(f"{node.name}: `Validates` removed; use `§ID` on the name line")
    return defined, cited, problems


def validate(entries: list[tuple[str, str, int]],
             cited: dict[str, set[str]], problems: list[str]) -> list[str]:
    errors: list[str] = list(problems)
    for ident, _doc, _line in entries:
        if not ID_RE.match(ident):
            errors.append(f"{ident}: malformed taxonomy ID")
    for ident, n in sorted(Counter(i for i, _d, _l in entries).items()):
        if n > 1:
            where = ", ".join(f"{d}:{line}"
                              for i, d, line in entries if i == ident)
            errors.append(f"{ident}: duplicate taxonomy ID x{n}: {where}")
    known = {ident for ident, _d, _l in entries}
    for test, found in cited.items():
        for ident in found:
            if ident not in known:
                errors.append(f"{test}: unknown taxonomy ID {ident}")
    return errors


def main() -> int:
    entries = doc_nodes()
    defined, cited, problems = scan_tests()
    errors = validate(entries, cited, problems)
    print(f"{len(set(i for i, _d, _l in entries))} requirements, "
          f"{len(defined)} tests defined")
    if errors:
        print("\nTAXONOMY ERRORS:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("trace is complete: every ID resolves and no test cites an unknown ID.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
