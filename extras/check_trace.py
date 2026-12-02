#!/usr/bin/env python3
"""Verify docs-derived taxonomy IDs and their `§ID` citations. See docs/taxonomy.md.

    python extras/check_trace.py
"""
import ast
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRAS = ROOT / "extras"
if str(EXTRAS) not in sys.path:
    sys.path.insert(0, str(EXTRAS))

from check_taxonomy_headings import Heading, registry  # noqa: E402

ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:_[A-Z0-9_]+)+$")
CITE_RE = re.compile(r"§\s*\b([A-Z][A-Z0-9_]+_[A-Z0-9_]+)\b")
VALIDATES_RE = re.compile(r"\bValidates\s*:", re.IGNORECASE)


def scan_tests() -> tuple[set[str], dict[str, set[str]], list[str]]:  # §TAXONOMY_SYNTAX_GATE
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
            if not cited[node.name]:
                problems.append(f"{node.name}: no §ID on the name line")
            source = ast.get_source_segment(text, node) or ""
            if VALIDATES_RE.search(source):
                problems.append(f"{node.name}: `Validates` removed; use `§ID` on the name line")
    return defined, cited, problems


def scan_source() -> list[str]:  # §TAXONOMY_SYNTAX_GATE
    """Public top-level source units without a `§ID` on the name line."""
    problems: list[str] = []
    for d in ("llama_packer", "extras"):
        for path in sorted((ROOT / d).rglob("*.py")):
            text = path.read_text()
            lines = text.splitlines()
            for node in ast.parse(text).body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                         ast.ClassDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                if "§" not in lines[node.lineno - 1]:
                    rel = path.relative_to(ROOT)
                    problems.append(f"{rel}:{node.lineno}: {node.name}: no §ID")
    return problems


def validate(entries: tuple[Heading, ...],  # §TAXONOMY_SYNTAX_GATE
             cited: dict[str, set[str]], problems: list[str]) -> list[str]:
    errors: list[str] = list(problems)
    for h in entries:
        if not ID_RE.match(h.id):
            errors.append(f"{h.id}: malformed taxonomy ID")
    for ident, n in sorted(Counter(h.id for h in entries).items()):
        if n > 1:
            where = ", ".join(f"{h.doc}:{h.line}"
                              for h in entries if h.id == ident)
            errors.append(f"{ident}: duplicate taxonomy ID x{n}: {where}")
    known = {h.id for h in entries}
    for test, found in cited.items():
        for ident in found:
            if ident not in known:
                errors.append(f"{test}: unknown taxonomy ID {ident}")
    return errors


def main() -> int:  # §TAXONOMY_SYNTAX_GATE
    entries = registry()
    defined, cited, problems = scan_tests()
    problems += scan_source()
    errors = validate(entries, cited, problems)
    print(f"{len(set(h.id for h in entries))} requirements, "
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
