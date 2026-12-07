"""The log level a pack run sets — SPEC.md, 'Log Levels'."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_SIDECAR = """---
name: dummy
context_length: 32768
usage: chat
engines: [llama-server]
---
"""


def _run(tmp_path: Path, *extra: str,
         vram: str = "24576m") -> subprocess.CompletedProcess:
    """Pack a one-model tree; return the finished run.

    A subprocess, because the level the CLI sets is the level the user sees.
    The model is a one-byte file — the pack sizes it from the sidecar.  The
    budget is given (``--vram``) so the run does not depend on the machine's
    GPU, and ``llama-server`` is a dummy path because the pack only has to
    resolve it.
    """
    models = tmp_path / "models" / "chat"
    models.mkdir(parents=True)
    (models / "dummy.gguf").write_bytes(b"x")
    (models / "dummy.md").write_text(_SIDECAR)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "llama_packer",
         "--models-dir", str(tmp_path / "models"),
         "--output", str(tmp_path / "config.yaml"),
         "--llama-server", str(server),
         "--vram", vram,
         *extra],
        cwd=str(ROOT), env=env, capture_output=True, text=True)


def _lines_at(stderr: str, level: str) -> list[str]:
    """The run's messages at *level* — the log format is "I | message"."""
    return [ln for ln in stderr.splitlines() if ln.startswith(f"{level} | ")]


def test_pack_run_is_quiet_by_default(tmp_path):  # §SPEC_SPECIFICATION_LEVELS
    proc = _run(tmp_path)
    # Silence is what a *finished* run sounds like, not what a run that died
    # on entry sounds like.
    assert proc.returncode == 0, proc.stderr
    assert _lines_at(proc.stderr, "I") == [], proc.stderr


def test_verbose_flag_lifts_the_level(tmp_path):  # §SPEC_SPECIFICATION_LEVELS
    proc = _run(tmp_path, "-v")
    assert proc.returncode == 0, proc.stderr
    assert _lines_at(proc.stderr, "I"), proc.stderr


def test_dry_run_preview_is_visible_without_a_flag(tmp_path):  # §SPEC_SPECIFICATION_LEVELS
    proc = _run(tmp_path, "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert [ln for ln in _lines_at(proc.stderr, "I") if "would " in ln], proc.stderr


def test_bare_vram_is_a_clean_fatal(tmp_path):  # §SPEC_SPECIFICATION_LEVELS
    proc = _run(tmp_path, vram="24576")
    assert proc.returncode == 1, proc.stderr
    assert "needs a unit suffix" in proc.stderr
    assert _lines_at(proc.stderr, "C"), proc.stderr
    assert "Traceback" not in proc.stderr


def test_bare_spare_is_a_clean_fatal(tmp_path):  # §SPEC_SPECIFICATION_LEVELS
    proc = _run(tmp_path, "--spare", "1024")
    assert proc.returncode == 1, proc.stderr
    assert "needs a unit suffix" in proc.stderr
    assert _lines_at(proc.stderr, "C"), proc.stderr
    assert "Traceback" not in proc.stderr
