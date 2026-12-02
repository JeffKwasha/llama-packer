#!/usr/bin/env python3
"""Verify the docs-derived taxonomy registry. See docs/taxonomy.md.

    python extras/check_trace.py [--write]
"""
import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRAS = ROOT / "extras"
if str(EXTRAS) not in sys.path:
    sys.path.insert(0, str(EXTRAS))

from check_taxonomy_headings import canonical, derive, slug  # noqa: E402


ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:_[A-Z0-9_]+)+$")
CITE_RE = re.compile(r"§\s*\b([A-Z][A-Z0-9_]+_[A-Z0-9_]+)\b")
VALIDATES_RE = re.compile(r"\bValidates\s*:", re.IGNORECASE)


@dataclass
class Node:  # §TAXONOMY_SYNTAX_GATE
    id: str
    doc: str = ""
    line: int = 0
    level: int = 0
    title: str = ""
    word: str = ""
    original: str = ""
    owner: str = ""
    requirement: str = ""
    tests: list[str] = field(default_factory=list)


def norm(s: str) -> str:  # §TAXONOMY_SYNTAX_GATE
    return slug(s)


def tracked_docs() -> list[str]:  # §TAXONOMY_SYNTAX_GATE
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.md"],
        capture_output=True, text=True, check=True).stdout.split()
    return [f for f in files if canonical(f) ]


def doc_nodes() -> list[Node]:  # §TAXONOMY_SYNTAX_GATE
    nodes: list[Node] = []
    for path in tracked_docs():
        for ident, doc, line, lvl, title in derive(path):
            word = title.split(":", 1)[0].strip()
            original = title.split(":", 1)[1].strip() if ":" in title else title.strip()
            nodes.append(Node(id=ident, doc=doc, line=line, level=lvl,
                              title=title, word=word, original=original,
                              requirement=title, owner=f"{doc} §{word}"))
    return nodes


def node_in_doc(doc: str, section: str, nodes: list[Node]) -> bool:  # §TAXONOMY_SYNTAX_GATE
    sec = section.strip()
    secn = norm(sec)
    text = (ROOT / doc).read_text(errors="replace") if (ROOT / doc).is_file() else ""
    for h in nodes:
        if h.doc != doc:
            continue
        if norm(h.word) == secn or norm(h.original) == secn or norm(h.title) == secn:
            return True
        if h.id == secn or h.id.endswith("_" + secn):
            return True
    return bool(sec) and sec in text


def owner_ok(owner: str, nodes: list[Node]) -> bool:  # §TAXONOMY_SYNTAX_GATE
    path_s, _, section = owner.partition(" §")
    doc = path_s.strip()
    if not (ROOT / doc).is_file():
        return False
    if not section.strip():
        return True
    return node_in_doc(doc, section.strip(), nodes)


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
            source = ast.get_source_segment(text, node) or ""
            if VALIDATES_RE.search(source):
                problems.append(f"{node.name}: `Validates` removed; use `§ID` on the name line")
    return defined, cited, problems


def validate(known: dict[str, Node], cited: dict[str, set[str]],  # §TAXONOMY_SYNTAX_GATE
             problems: list[str], nodes: list[Node], write: bool) -> list[str]:
    errors: list[str] = list(problems)
    for ident, node in known.items():
        if not ID_RE.match(ident):
            errors.append(f"{ident}: malformed taxonomy ID")
        if node.owner and not owner_ok(node.owner, nodes):
            errors.append(f"{ident}: owner does not resolve: {node.owner}")
    for test, found in cited.items():
        for ident in found:
            if ident not in known:
                errors.append(f"{test}: unknown taxonomy ID {ident}")
    return errors


def main() -> int:  # §TAXONOMY_SYNTAX_GATE
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="(no-op; docs are the source of truth)")
    args = parser.parse_args()
    nodes = doc_nodes()
    known = {n.id: n for n in nodes}
    _defined, cited, problems = scan_tests()
    errors = validate(known, cited, problems, nodes, args.write)
    print(f"{len(known)} requirements, {len(_defined)} tests defined")
    if errors:
        print("\nTAXONOMY ERRORS:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("trace is complete: every ID resolves and no test cites an unknown ID.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
