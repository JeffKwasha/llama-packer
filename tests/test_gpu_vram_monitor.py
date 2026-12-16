"""Per-process VRAM from DRM fdinfo, without root."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

EXTRAS = Path(__file__).resolve().parents[1] / "extras"
_spec = importlib.util.spec_from_file_location(
    "gpu_vram_monitor", EXTRAS / "gpu_vram_monitor.py")
mon = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mon
_spec.loader.exec_module(mon)


def _proc(tmp_path, pid, *, client="100", vram="711892 KiB",
          gtt="11384 KiB", fds=2):
    root = tmp_path / str(pid)
    fd_dir = root / "fd"
    fd_dir.mkdir(parents=True)
    info_dir = root / "fdinfo"
    info_dir.mkdir()
    node = tmp_path / "renderD128"
    node.write_text("")
    for n in range(3, 3 + fds):
        os.symlink(node, fd_dir / str(n))
        (info_dir / str(n)).write_text(
            f"pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\n"
            f"drm-client-id:\t{client}\npasid:\t{int(client) - 1}\n"
            f"drm-total-vram:\t{vram}\ndrm-resident-vram:\t{vram}\n"
            f"drm-total-gtt:\t{gtt}\ndrm-resident-gtt:\t{gtt}\n")
    (root / "comm").write_text("llama-server\n")
    return root


def test_split_target_parses_path_and_first_query_value():  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    assert mon.split_target("/history?from=1.5&to=2.5") == (
        "/history", {"from": "1.5", "to": "2.5"})
    assert mon.split_target("/history?from&to=") == (
        "/history", {"from": "", "to": ""})
    assert mon.split_target("/history?a=1&a=2") == ("/history", {"a": "1"})
    assert mon.split_target("/health") == ("/health", {})
    assert mon.split_target("http://h:1/history?x=1") == ("/history", {"x": "1"})


def test_split_target_decodes_query_components():  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    assert mon.split_target("/history?from=1%2E5&to=a+b") == (
        "/history", {"from": "1.5", "to": "a b"})
    assert mon.split_target("/history?x=%E2%9C%93") == (
        "/history", {"x": "✓"})


def _do_get(monkeypatch, path, monitor):
    handler = object.__new__(mon.Handler)
    handler.path = path
    handler.monitor = monitor
    out = []
    monkeypatch.setattr(mon.Handler, "_respond",
                        lambda self, code, body: out.append((code, body)))
    handler.do_GET()
    return out


def test_do_get_routes_and_rejects_bad_bounds(  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
        monkeypatch):
    seen = {}
    monitor = SimpleNamespace(
        current=lambda: {"vram_mib": 1},
        history=lambda f, t: seen.update(from_=f, to=t) or [])
    assert _do_get(monkeypatch, "/health", monitor) == [(200, {"status": "ok"})]
    assert _do_get(monkeypatch, "/nope", monitor) == [
        (404, {"error": "not found"})]
    code, body = _do_get(monkeypatch, "/history?from=1&to=2", monitor)[0]
    assert code == 200 and body["count"] == 0
    assert (seen["from_"], seen["to"]) == (1.0, 2.0)
    assert _do_get(monkeypatch, "/history?from=x", monitor)[0][0] == 400


def test_fdinfo_reports_per_process_vram(tmp_path):  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    _proc(tmp_path, 4242)
    procs = mon.sample_gpu_processes_fdinfo(tmp_path)
    assert len(procs) == 1
    assert procs[0]["pid"] == 4242
    assert procs[0]["name"] == "llama-server"
    assert procs[0]["vram_mib"] == 695.2
    assert procs[0]["gtt_mib"] == 11.1


def test_fdinfo_counts_a_client_once_across_fds(tmp_path):  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    _proc(tmp_path, 4242, fds=3)
    assert len(mon.sample_gpu_processes_fdinfo(tmp_path)) == 1
    assert mon.sample_gpu_processes_fdinfo(tmp_path)[0]["vram_mib"] == 695.2


def test_fdinfo_sums_distinct_clients_in_one_process(tmp_path):  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    root = _proc(tmp_path, 4242, client="100", vram="1024 KiB", fds=1)
    extra = root / "fdinfo" / "9"
    extra.write_text("drm-client-id:\t101\ndrm-resident-vram:\t2048 KiB\n"
                     "drm-resident-gtt:\t0 KiB\n")
    os.symlink(tmp_path / "renderD128", root / "fd" / "9")
    procs = mon.sample_gpu_processes_fdinfo(tmp_path)
    assert procs[0]["vram_mib"] == 3.0


def test_attribution_reports_incomplete_when_gpu_is_busy_but_unreadable(  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
        monkeypatch, tmp_path):
    monkeypatch.setattr(mon, "sample_gpu_processes_with_source",
                        lambda: ([], "none"))
    monkeypatch.setattr(mon, "read_sysfs", lambda p: 8 * 1024**3
                        if p == mon.VRAM_USED else 32 * 1024**3)
    sample = mon.take_sample()
    assert sample["attribution"]["complete"] is False
    assert "other users" in sample["attribution"]["note"]
    assert sample["attribution"]["source"] == "none"


def test_attribution_names_fdinfo_when_it_reports_vram(monkeypatch):  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    monkeypatch.setattr(mon, "sample_gpu_processes_with_source",
                        lambda: ([{"pid": 1, "vram_mib": 695.2}], "fdinfo"))
    monkeypatch.setattr(mon, "read_sysfs", lambda p: None)
    sample = mon.take_sample()
    assert sample["attribution"]["source"] == "fdinfo"
    assert sample["attribution"]["complete"] is True


def test_fdinfo_ignores_unreadable_and_non_gpu_fds(tmp_path):  # §MEMORY_AND_EVICTION_EVICTION_ATTRIBUTION
    root = _proc(tmp_path, 4242, vram="no such value", fds=1)
    (root / "fd" / "3").unlink()
    os.symlink(tmp_path / "renderD128", root / "fd" / "3")
    (root / "fdinfo" / "3").unlink()
    assert mon.sample_gpu_processes_fdinfo(tmp_path) == []
