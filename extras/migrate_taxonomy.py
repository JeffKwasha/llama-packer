#!/usr/bin/env python3
"""One-time migration from numbered requirements to named taxonomy IDs.

    python extras/migrate_taxonomy.py

Idempotent: once the registry has no numbered rows it exits without changes.
The number -> name map lives here, never in the registry or the docs.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACE = ROOT / "docs/plans/requirement-trace.md"
TESTS = ROOT / "tests"

NAMES = {
    1: "SPEC_SPECIFICATION_MANAGEMENT_TASKS", 2: "SPEC_SPECIFICATION_MANAGEMENT_TASKS",
    3: "SPEC_SPECIFICATION_MANAGEMENT_TASKS", 4: "SPEC_SPECIFICATION_MANAGEMENT_TASKS",
    5: "SPEC_SPECIFICATION_MANAGEMENT_TASKS", 6: "SPEC_SPECIFICATION_MANAGEMENT_TASKS",
    7: "SPEC_SPECIFICATION_TIERS", 8: "SPEC_SPECIFICATION_TIERS",
    9: "SPEC_SPECIFICATION_TIERS", 10: "SPEC_SPECIFICATION_TIERS",
    11: "SPEC_SPECIFICATION_TIERS",
    12: "SPEC_SPECIFICATION_TIERS",
    13: "SPEC_SPECIFICATION_TIERS",
    14: "SPEC_SPECIFICATION_TIERS",
    15: "SPEC_SPECIFICATION_TIERS",
    16: "SPEC_SPECIFICATION_TIERS",
    17: "SPEC_SPECIFICATION_TIERS",
    18: "SPEC_SPECIFICATION_TIERS",
    19: "SPEC_SPECIFICATION_MANAGEMENT_FORMULA",
    20: "SPEC_SPECIFICATION_MANAGEMENT_FORMULA",
    21: "SPEC_SPECIFICATION_MANAGEMENT_FORMULA",
    22: "SPEC_SPECIFICATION_MANAGEMENT_FORMULA",
    23: "SPEC_SPECIFICATION_MANAGEMENT_FORMULA",
    24: "VISION_CONTEXT_LLAMA_CPP",
    25: "VISION_CONTEXT_LLAMA_CPP",
    26: "VISION_CONTEXT_LLAMA_CPP",
    27: "VISION_CONTEXT_LLAMA_CPP",
    28: "VISION_CONTEXT_LLAMA_CPP",
    29: "VISION_CONTEXT_LLAMA_CPP",
    30: "VISION_CONTEXT_LLAMA_CPP",
    31: "SPEC_SPECIFICATION_FORMAT",
    32: "SPEC_SPECIFICATION_FORMAT",
    33: "SPEC_SPECIFICATION_FORMAT",
    34: "SPEC_SPECIFICATION_FORMAT",
    35: "SPEC_SPECIFICATION_ALLOCATION",
    36: "SPEC_SPECIFICATION_ALLOCATION",
    37: "SPEC_SPECIFICATION_ALLOCATION",
    38: "SPEC_SPECIFICATION_ALLOCATION",
    39: "ALLOCATION_ALLOCATION_AUCTION",
    40: "ALLOCATION_ALLOCATION_AUCTION",
    43: "ALLOCATION_ALLOCATION_AUCTION",
    44: "ALLOCATION_ALLOCATION_AUCTION",
    45: "INSTALL_SYSTEMD",
    46: "INSTALL_SYSTEMD",
    47: "INSTALL_SYSTEMD",
    48: "INSTALL_SYSTEMD",
    49: "INSTALL_SYSTEMD",
    50: "INSTALL_SYSTEMD",
    51: "INSTALL_SYSTEMD",
    52: "INSTALL_SYSTEMD",
    53: "INSTALL_SYSTEMD",
    54: "INSTALL_SYSTEMD",
    55: "INSTALL_SYSTEMD",
    56: "SPEC_SPECIFICATION_METADATA",
    57: "SPEC_SPECIFICATION_METADATA",
    58: "SPEC_SPECIFICATION_LEVELS",
    59: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    60: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    61: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    62: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    63: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    64: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    65: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    94: "SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS",
    66: "DEVELOPMENT_CODEBASE_CLAIMS",
    67: "DEVELOPMENT_CODEBASE_CLAIMS",
    68: "DEVELOPMENT_CODEBASE_CLAIMS",
    69: "DEVELOPMENT_CODEBASE_CLAIMS",
    70: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    71: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    72: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    73: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    74: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    75: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    76: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    77: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    78: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    79: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    80: "SPEC_SPECIFICATION_ALLOCATION_CPU",
    88: "PROFILES_AUTHORING_PROFILES_YAML",
    89: "PROFILES_AUTHORING_PROFILES_YAML",
    106: "PROFILES_AUTHORING_PROFILES_YAML",
    107: "PROFILES_AUTHORING_PROFILES_YAML",
    108: "PROFILES_AUTHORING_PROFILES_YAML",
    109: "PROFILES_AUTHORING_PROFILES_YAML",
    110: "PROFILES_AUTHORING_PROFILES_YAML",
    90: "ARCHITECTURE_ARCHITECTURE_ENDPOINTS",
    95: "SPEC_SPECIFICATION_BACKEND",
    96: "SPEC_SPECIFICATION_BACKEND",
    97: "SPEC_SPECIFICATION_BACKEND",
    98: "SPEC_SPECIFICATION_MANAGEMENT_TASKS",
    99: "SPEC_SPECIFICATION_MANAGEMENT_TASKS",
    100: "SPEC_SPECIFICATION_ALLOCATION_ROUTING",
    101: "SPEC_SPECIFICATION_ALLOCATION_ROUTING",
    102: "SPEC_SPECIFICATION_ALLOCATION_ROUTING",
    103: "SPEC_SPECIFICATION_ALLOCATION_ROUTING",
}

OWNERS = {
    "The task is a declaration": "SPEC.md §Tasks",
    "Vision and the ladder": "SPEC.md §Context Tiers",
    "Context floors": "SPEC.md §Context calculation formula",
    "Image resolution budget": "docs/models/vision-context.md",
    "Entry ids": "SPEC.md §Output Format",
    "VRAM safety": "SPEC.md §VRAM Allocation",
    "Allocation": "docs/allocation.md §The auction",
    "Deploy": "docs/install.md",
    "Model listing limits": "SPEC.md §Model Metadata",
    "Log levels": "SPEC.md §Log Levels",
    "CPU-residency measurement (SPEC.md §Host pool)": "SPEC.md §Host pool",
    "Measurement failure evidence": "SPEC.md §Measurement via `llama-fit-params`",
    "A diagnostic names its subject": "docs/development.md §Claims",
    "Host budget (SPEC.md §Host pool)": "SPEC.md §Host pool",
    "Alien keys": "docs/profiles-authoring.md",
    "Roles (docs/architecture.md §Models, tasks, engines and endpoints)":
        "docs/architecture.md §Models, tasks, engines and endpoints",
    "Engine declaration (SPEC.md §Backend Selection)": "SPEC.md §Backend Selection",
    "Endpoint registry (SPEC.md §Backend support matrix)":
        "SPEC.md §Backend Selection",
    "Task catalogue (SPEC.md §Tasks)": "SPEC.md §Tasks",
    "Declared task vocabulary (SPEC.md §Tasks)": "SPEC.md §Tasks",
    "Per-category context cap (SPEC.md §VRAM Allocation)":
        "SPEC.md §VRAM Allocation",
    "Capacity routing (SPEC.md §Capacity routing)": "SPEC.md §Capacity routing",
}

ROW = re.compile(r"^\| (\d+) \| (.+?) \| (.+?) \|$")
TEST = re.compile(r"`(test_[A-Za-z0-9_]+)`")


def migrate_trace() -> dict[str, str]:
    text = TRACE.read_text()
    sections = dict(OWNERS)
    by_number: dict[int, tuple[str, str]] = {}
    out: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        if line.startswith("| "):
            match = ROW.match(line)
            if match:
                number = int(match.group(1))
                name = NAMES[number]
                owner = sections.get(section, OWNERS.get(section, "SPEC.md"))
                by_number[number] = (name, owner)
                out.append(f"| {name} | {owner} |  | {match.group(2)} | "
                           f"{match.group(3)} |")
                continue
            if line.startswith("| # | Requirement | Test |"):
                out.append("| ID | Owner | Satisfies | Requirement | Tests |")
                continue
            if re.fullmatch(r"\|[-| ]+\|", line):
                out.append("|---|---|---|---|---|")
                continue
        out.append(line)
    header = (
        "Every traced rule has a named ID, an owner doc section and a test.\n"
        "See docs/taxonomy.md for the ID scheme; `python extras/check_trace.py`\n"
        "verifies the registry, citations and generated index."
    )
    body = "\n".join(out)
    body = re.sub(r"Every rule the design states.*?carries a `Validates:` citation\.",
                  header, body, count=1, flags=re.S)
    TRACE.write_text(body.rstrip() + "\n")
    return {name: owner for name, owner in by_number.values()}


def migrate_tests(by_number: dict[int, tuple[str, str]],
                  by_test: dict[str, tuple[str, str]]) -> None:
    unresolved: list[str] = []
    for path in sorted(TESTS.rglob("test_*.py")):
        lines = path.read_text().splitlines(keepends=True)
        current = ""
        changed = False
        for i, line in enumerate(lines):
            if line.startswith("def test_"):
                current = line.split("(")[0][4:]
            if "requirement #" not in line:
                continue
            resolved = None
            for raw in re.findall(r"(\d+)", line.split("requirement #", 1)[1]):
                number = int(raw)
                if number in by_number:
                    resolved = by_number[number]
                    break
                if current in by_test:
                    resolved = by_test[current]
                    break
            if resolved is None:
                unresolved.append(f"{path.name}:{i + 1}")
                continue
            name, owner = resolved
            indent = line[:len(line) - len(line.lstrip())]
            marker = "# Validates:" if line.lstrip().startswith("#") \
                else "Validates:"
            lines[i] = f"{indent}{marker} {name} — {owner}\n"
            changed = True
        if changed:
            path.write_text("".join(lines))
    if unresolved:
        raise SystemExit(f"unresolved numeric citations: {unresolved}")


def main() -> int:
    if not re.search(r"^\| \d+ \|", TRACE.read_text(), re.MULTILINE):
        print("taxonomy already migrated")
        return 0
    missing = set(ROW.findall(TRACE.read_text())) - set(map(str, NAMES))
    if missing:
        raise SystemExit(f"no name for requirements: {sorted(missing)}")
    by_number: dict[int, tuple[str, str]] = {}
    sections = dict(OWNERS)
    section = ""
    for line in TRACE.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        match = ROW.match(line)
        if match:
            number = int(match.group(1))
            by_number[number] = (
                NAMES[number], sections.get(section, "SPEC.md"))
    by_test: dict[str, tuple[str, str]] = {}
    for line in TRACE.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        match = ROW.match(line)
        if match:
            for test in TEST.findall(match.group(3)):
                by_test.setdefault(test, by_number[int(match.group(1))])
    migrate_trace()
    migrate_tests(by_number, by_test)
    print(f"migrated {len(by_number)} requirements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
