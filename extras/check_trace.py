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

from check_taxonomy_headings import derive, slug  # noqa: E402

TRACE = ROOT / "docs/plans/requirement-trace.md"
INDEX = ROOT / "docs/requirement-index.md"
GENERATED = {"docs/requirement-index.md"}

ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:_[A-Z0-9_]+)+$")
CITE_RE = re.compile(r"§\s*\b([A-Z][A-Z0-9_]+_[A-Z0-9_]+)\b")
VALIDATES_RE = re.compile(r"\bValidates\s*:", re.IGNORECASE)
TEST_RE = re.compile(r"`(test_[A-Za-z0-9_]+)`")
ROW_RE = re.compile(
    r"^\| ([A-Z_]+) \| ([^|]+?) \| ([^|]*?) \| (.+?) \| (.+?) \|$")
SATISFIES_RE = re.compile(r"\b[A-Z][A-Z0-9_]{4,}\b")


@dataclass
class Node:
    id: str
    doc: str = ""
    line: int = 0
    level: int = 0
    title: str = ""
    word: str = ""
    original: str = ""
    owner: str = ""
    satisfies: str = ""
    requirement: str = ""
    tests: list[str] = field(default_factory=list)
    current: bool = False


def norm(s: str) -> str:
    return slug(s)


def tracked_docs() -> list[str]:
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.md"],
        capture_output=True, text=True, check=True).stdout.split()
    return [f for f in files
            if (f == "SPEC.md" or f.startswith("docs/"))
            and f not in GENERATED
            and f != TRACE.relative_to(ROOT).as_posix()]


def doc_nodes() -> list[Node]:
    nodes: list[Node] = []
    for path in tracked_docs():
        for ident, doc, line, lvl, title in derive(path):
            word = title.split(":", 1)[0].strip()
            original = title.split(":", 1)[1].strip() if ":" in title else title.strip()
            nodes.append(Node(id=ident, doc=doc, line=line, level=lvl,
                              title=title, word=word, original=original,
                              requirement=title, owner=f"{doc} §{word}"))
    return nodes


def parse_registry(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.startswith("| ID |") or line.startswith("|---"):
            continue
        match = ROW_RE.match(line)
        if not match:
            continue
        ident, owner, satisfies, requirement, tests = (
            part.strip() for part in match.groups())
        rows.append({
            "id": ident, "owner": owner, "satisfies": satisfies,
            "requirement": requirement, "tests": TEST_RE.findall(tests),
        })
    return rows


def current_rows() -> list[dict]:
    if not TRACE.exists():
        return []
    return parse_registry(TRACE.read_text())


def node_in_doc(doc: str, section: str, nodes: list[Node]) -> bool:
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


def owner_ok(owner: str, nodes: list[Node]) -> bool:
    path_s, _, section = owner.partition(" §")
    doc = path_s.strip()
    if not (ROOT / doc).is_file():
        return False
    if not section.strip():
        return True
    return node_in_doc(doc, section.strip(), nodes)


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
                problems.append(f"{node.name}: `Validates:` removed; use `§ID` on the name line")
    return defined, cited, problems


def merge(nodes: list[Node], rows: list[dict]) -> dict[str, Node]:
    known: dict[str, Node] = {n.id: n for n in nodes}
    for row in rows:
        ident = row["id"]
        node = known.get(ident) or Node(id=ident)
        node.owner = row["owner"] or node.owner
        node.satisfies = row["satisfies"]
        node.requirement = row["requirement"] or node.requirement
        node.tests = list(row["tests"])
        node.current = True
        known[ident] = node
    return known


def validate(known: dict[str, Node], defined: set[str], cited: dict[str, set[str]],
             problems: list[str], nodes: list[Node], write: bool) -> list[str]:
    errors: list[str] = list(problems)
    by_test: dict[str, set[str]] = {}
    for ident, node in known.items():
        if not ID_RE.match(ident):
            errors.append(f"{ident}: malformed taxonomy ID")
        if node.owner and not owner_ok(node.owner, nodes):
            errors.append(f"{ident}: owner does not resolve: {node.owner}")
        for want_id in SATISFIES_RE.findall(node.satisfies):
            if want_id not in known:
                errors.append(f"{ident}: unknown satisfied ID {want_id}")
        if node.current and not node.tests:
            errors.append(f"{ident}: no test named")
        for test in node.tests:
            if test not in defined:
                errors.append(f"{ident}: test not defined: {test}")
            by_test.setdefault(test, set()).add(ident)
    for test, wanted in by_test.items():
        found = cited.get(test, set())
        if not found & wanted:
            errors.append(
                f"{test}: cites {sorted(found) or 'nothing'}; "
                f"expected one of {sorted(wanted)}")
    for test, found in cited.items():
        for ident in found:
            if ident not in known:
                errors.append(f"{test}: unknown taxonomy ID {ident}")
    ordered = [known[k] for k in sorted(known)]
    body = "\n".join(
        f"| {n.id} | {n.owner} | {n.requirement} | "
        f"{', '.join(f'`{t}`' for t in sorted(set(n.tests) | {x for x, ids in cited.items() if n.id in ids}))} |"
        for n in ordered)
    expected = (
        "# Requirement index\n\nGenerated by `extras/check_trace.py --write`.\n\n"
        "| ID | Owner | Requirement | Tests |\n"
        "|---|---|---|---|\n" + body + "\n")
    if write:
        INDEX.write_text(expected)
    elif not INDEX.exists() or INDEX.read_text() != expected:
        errors.append("requirement index is stale; run --write")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="regenerate docs/requirement-index.md")
    args = parser.parse_args()
    nodes = doc_nodes()
    known = merge(nodes, current_rows())
    defined, cited, problems = scan_tests()
    errors = validate(known, defined, cited, problems, nodes, args.write)
    print(f"{len(known)} requirements, {len(defined)} tests defined")
    if errors:
        print("\nTAXONOMY ERRORS:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("trace is complete: every ID has a resolvable owner and a citing test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
