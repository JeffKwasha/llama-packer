#!/usr/bin/env python3
"""Ban code comments (ratchet).

Comments are banned except a small allowlist: shebangs, tool-parsable
directives (`# noqa`, `# type:`, `# pragma`, `# nosec`, `# fmt`, `# pylint`,
`# mypy`, `# ruff`, `# flake8`, `# coding`, `# isort`, `# nocover`,
`# pyright`, `# fmt:`, `# noqa:`), Sphinx doc-comments (`#:`), and taxonomy
citations
(`§ID`, `SPEC §...`, `SPEC.md`,
`docs/...`, `SPEC.md, 'Section'`, `docs/..., 'Section'`). `Validates`
is rejected. Repo policy:
comments for unexpected constraints/external quirks/invariants belong in an
ADR (docs/adr/) or a taxonomy-cited docstring, not inline.

RATCHET: `extras/comment_baseline.json` records the current per-file count of
non-allowlisted comments. A file may not exceed its baseline; a new file may
not have any. Lower counts always pass. Regenerate with --update-baseline.
Docstrings and Sphinx doc-comments (`#:`) are documentation and are not
counted.

    python extras/check_no_comments.py [paths...] [--update-baseline]
"""
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "extras" / "comment_baseline.json"

SHEBANG = re.compile(r"^#!")
DIRECTIVE = re.compile(
    r"^\s*#\s*(noqa\b|type:|pragma\b|nosec\b|fmt\b|fmt:|pylint\b|mypy\b|"
    r"ruff\b|flake8\b|coding[=:]|isort\b|nocover\b|pyright\b|noqa:|nosec:|"
    r"pyre\b|noqa-file\b|noqa-all\b)",
    re.IGNORECASE,
)
TAXID = re.compile(r"§\s*[A-Z][A-Z0-9_]+_[A-Z0-9_]+")
DOCCOMMENT = re.compile(r"^\s*#:")
CITATION = re.compile(
    r"SPEC\s*§|SPEC\.md\s*§|docs/\S*\s*§|SPEC\.md\s*,|"
    r"docs/\S+\s*,|SPEC\s+§|SPEC\.md\b|docs/",
    re.IGNORECASE,
)


def allowed(text: str) -> bool:  # §DEVELOPMENT_CODEBASE_COMMENTS
    """Tool directive, taxonomy citation, or `comment-lint: allow`."""
    if re.search(r"\bValidates\s*:", text, re.IGNORECASE):
        return False
    return bool(
        SHEBANG.match(text)
        or DIRECTIVE.match(text)
        or TAXID.search(text)
        or CITATION.search(text)
    )


def count_comments(path: Path) -> list[tuple[int, str]]:  # §DEVELOPMENT_CODEBASE_COMMENTS
    """Non-allowlisted comment tokens in a Python file: (line, text)."""
    try:
        src = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    hits: list[tuple[int, str]] = []
    lines = src.splitlines()
    doc_until = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.COMMENT:
                continue
            line = tok.start[0]
            if DOCCOMMENT.match(tok.string):
                leading = lines[line - 1][:tok.start[1]].strip() == ""
                doc_until = line if leading else 0
                continue
            if doc_until and line == doc_until + 1:
                doc_until = line
                continue
            doc_until = 0
            if not allowed(tok.string):
                hits.append((line, tok.string))
    except tokenize.TokenError:
        pass
    return hits


def tracked_py_files() -> list[Path]:  # §DEVELOPMENT_CODEBASE_COMMENTS
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.py"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return [ROOT / f for f in out]


def main(argv: list[str]) -> int:  # §DEVELOPMENT_CODEBASE_COMMENTS
    update = "--update-baseline" in argv
    argv = [a for a in argv if a != "--update-baseline"]
    if argv:
        files = [Path(a).resolve() for a in argv]
    else:
        files = tracked_py_files()
    # never lint this file's own rule text or generated caches
    files = [f for f in files if f.name != "check_no_comments.py"]

    current: dict[str, int] = {}
    hits_by_file: dict[str, list[tuple[int, str]]] = {}
    for f in files:
        hits = count_comments(f)
        if not hits:
            continue
        try:
            rel = str(f.relative_to(ROOT))
        except ValueError:
            rel = str(f)
        current[rel] = len(hits)
        hits_by_file[rel] = hits

    if update:
        BASELINE.write_text(json.dumps(dict(sorted(current.items())), indent=1) + "\n")
        print(f"wrote {BASELINE.relative_to(ROOT)} ({sum(current.values())} comments, "
              f"{len(current)} files)")
        return 0

    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    total_now = sum(current.values())
    total_base = sum(baseline.values())
    print(f"non-allowlisted comments: {total_now} (baseline {total_base})")
    violations = [
        rel for rel, n in sorted(current.items())
        if n > baseline.get(rel, 0)
    ]
    if violations:
        print("comment ratchet violated: these files have comments above "
              "baseline; new comments are not allowed (use a docstring, "
              "ADR, or taxonomy citation). Offending lines:", file=sys.stderr)
        for rel in violations:
            n = current[rel]
            allowed_n = baseline.get(rel, 0)
            print(f"\n  {rel}: {n} comments > baseline {allowed_n} "
                  f"(+{n - allowed_n})", file=sys.stderr)
            for line, text in sorted(hits_by_file[rel]):
                shown = " ".join(text.split())
                if len(shown) > 160:
                    shown = shown[:157] + "..."
                print(f"    {rel}:{line}: {shown}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
