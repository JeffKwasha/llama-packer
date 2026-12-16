"""Contract tests for hardware detection and GpuProfile construction.

These pin observable behavior: tool-output parsing (including unified-memory
sentinels), detection precedence, and the ``GpuProfile.from_args`` precedence
contract (explicit args > YAML > auto-detect).  External tools are stubbed at
``subprocess.run``; the "check=True raises on failure" semantics are emulated so
detectors are exercised the way the real subprocess would.
"""

from __future__ import annotations

import subprocess

import pytest

from llama_packer import hardware
from llama_packer.hardware import (
    _UNIFIED_SYSTEM_RESERVE_DEFAULT,
    GpuProfile,
    HostProfile,
)


_real_detect_used = hardware.detect_vram_baseline_mb
_real_fetch = hardware._fetch_models_payload


@pytest.fixture(autouse=True)
def _no_live_swap(monkeypatch):
    monkeypatch.setattr(hardware, "_fetch_models_payload", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "detect_vram_baseline_mb", lambda: None)


def test_fetch_models_payload_resolves_proxies_like_urllib(  # §SPEC_SPECIFICATION_DETECTION
        monkeypatch):
    import requests

    seen = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": []}

    def fake_get(url, timeout=None, proxies=None):
        seen["proxies"] = proxies
        return _Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    for var in ("http_proxy", "https_proxy", "all_proxy", "no_proxy",
                "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1")
    assert _real_fetch() == {"data": []}
    assert not any(seen["proxies"].values())

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    assert _real_fetch() == {"data": []}
    assert seen["proxies"]["http"] == "http://127.0.0.1:9"

    monkeypatch.setenv("no_proxy", "127.0.0.1/8")
    assert _real_fetch() == {"data": []}
    assert not any(seen["proxies"].values())


def test_fetch_models_payload_returns_none_on_failure(  # §SPEC_SPECIFICATION_DETECTION
        monkeypatch):
    import requests

    class _Resp:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            if isinstance(self.payload, Exception):
                raise self.payload
            return self.payload

    def unreachable(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", unreachable)
    assert _real_fetch() is None

    for payload in (["not", "a", "dict"], ValueError("not json")):
        monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(payload))
        assert _real_fetch() is None


_MEMINFO = ("MemTotal:       65536000 kB\n"
            "MemFree:       10485760 kB\n"
            "MemAvailable:  41943040 kB\n")
_ZONEINFO = ("  DMA:\n"
             "      high  100\n"
             "  Normal:\n"
             "      high  200\n")


def _proc_fixture(monkeypatch, tmp_path, *, zoneinfo=_ZONEINFO,
                  meminfo=_MEMINFO, min_free="1024", cgroup_span_pid=77):
    """Point the host-detection readers at fixture files."""
    meminfo_path = tmp_path / "meminfo"
    meminfo_path.write_text(meminfo)
    monkeypatch.setattr(hardware, "_PROC_MEMINFO", meminfo_path)
    zi = tmp_path / "zoneinfo"
    zi.write_text(zoneinfo if zoneinfo is not None else "")
    monkeypatch.setattr(hardware, "_PROC_ZONEINFO", zi)
    vm = tmp_path / "min_free_kbytes"
    vm.write_text(min_free)
    monkeypatch.setattr(hardware, "_VM_MIN_FREE", vm)
    monkeypatch.setattr(hardware, "_find_llama_swap_pid", lambda: None)


def test_pressure_zone_from_zoneinfo(monkeypatch, tmp_path, caplog):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """The zone `high` sum feeds the sysctl arm, raised to the
    min_free_kbytes floor when the watermark sum is lower."""
    _proc_fixture(monkeypatch, tmp_path)
    hp = HostProfile.detect(stable=False)
    assert hp.provenance["pressure"] == "sysctl"
    assert hp.pressure_zone_mb == 1
    assert hp.sys_free_mb == 40960 - 1
    assert hp.pool_mb == 40960 - 1

    _proc_fixture(monkeypatch, tmp_path, zoneinfo="  Normal:\n    high 4000000\n",
                  min_free="1024")
    hp = HostProfile.detect(stable=False)
    assert hp.pressure_zone_mb == 4000000 // 1024


def test_pressure_zone_fallback_is_logged(monkeypatch, tmp_path, caplog):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """unreadable zoneinfo is the declared fallback trigger: 25% of total,
    and the log names the arm — a silent fallback is a bug."""
    _proc_fixture(monkeypatch, tmp_path, zoneinfo="no zones here\n")
    with caplog.at_level("INFO"):
        hp = HostProfile.detect(stable=False)
    assert hp.provenance["pressure"] == "fallback-25%"
    assert hp.pressure_zone_mb == 64000 // 4
    assert any("fallback-25" in r.message for r in caplog.records)


def test_pressure_zone_override_asserted(monkeypatch, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    _proc_fixture(monkeypatch, tmp_path)
    hp = HostProfile.detect(yaml_hw={"host_pressure": "4G"})
    assert hp.pressure_zone_mb == 4096
    assert hp.provenance["pressure"] == "declared"

    hp = HostProfile.detect(yaml_hw={"host_pressure": "25%"})
    assert hp.pressure_zone_mb == 64000 // 4
    assert hp.provenance["pressure"] == "fallback-25%"


def test_host_pool_mixed_terms(monkeypatch, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Both terms bind: the pool is the smaller of sys_free and the
    service cgroup headroom."""
    _proc_fixture(monkeypatch, tmp_path)
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.high").write_text(f"{32 * 1024**3}")
    (cgroup / "memory.max").write_text(f"{40 * 1024**3}")
    (cgroup / "memory.current").write_text(f"{4 * 1024**3}")
    monkeypatch.setattr(hardware, "_find_llama_swap_pid", lambda: 77)
    monkeypatch.setattr(hardware, "_service_cgroup_path", lambda pid: cgroup)
    hp = HostProfile.detect(stable=False)
    assert hp.cgroup_free_mb == 28 * 1024
    assert hp.pool_mb == 28 * 1024
    assert hp.provenance["cgroup"] == "detected"


def test_host_pool_ignores_reclaimable_page_cache(monkeypatch, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """A warm cache is not memory pressure: the cgroup term counts only
    what cannot be reclaimed."""
    _proc_fixture(monkeypatch, tmp_path)
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.high").write_text(f"{32 * 1024**3}")
    (cgroup / "memory.current").write_text(f"{29 * 1024**3}")
    (cgroup / "memory.stat").write_text(
        f"anon {1 * 1024**3}\nfile {28 * 1024**3}\nshmem 0\n"
        f"kernel {64 * 1024**2}\nsock 0\n")
    monkeypatch.setattr(hardware, "_find_llama_swap_pid", lambda: 77)
    monkeypatch.setattr(hardware, "_service_cgroup_path", lambda pid: cgroup)
    hp = HostProfile.detect(stable=False)
    assert hp.cgroup_free_mb == 32 * 1024 - 1088
    assert hp.pool_mb == 32 * 1024 - 1088


def test_host_pool_overrides_arm(monkeypatch, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    _proc_fixture(monkeypatch, tmp_path)
    hp = HostProfile.detect(yaml_hw={"host_pool": "16G"})
    assert hp.pool_mb == 16 * 1024
    assert hp.provenance["pool"] == "declared"
    hp = HostProfile.detect(yaml_hw={"host_pool": "50%"})
    assert hp.pool_mb == 32000
    hp = HostProfile.detect(yaml_hw={})
    assert hp.provenance["pool"] == "sys_free"


def test_cgroup_missing_service_skips_term(monkeypatch, tmp_path, caplog):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    _proc_fixture(monkeypatch, tmp_path)
    with caplog.at_level("WARNING"):
        hp = HostProfile.detect(stable=False)
    assert hp.cgroup_free_mb is None
    assert hp.pool_mb == hp.sys_free_mb
    assert hp.provenance["cgroup"] == "skipped-cgroup"
    assert any("skipped-cgroup" in r.message for r in caplog.records)


def test_host_pool_clamps_to_zero(monkeypatch, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """sys_free may go negative (requirement 8); the POOL is where the
    floor lives — a squeezed box plans no CPU models rather than a
    negative budget."""
    _proc_fixture(monkeypatch, tmp_path, meminfo="MemTotal: 65536000 kB\n"
                                                "MemAvailable: 100 kB\n")
    monkeypatch.setattr(hardware, "_find_llama_swap_pid", lambda: None)
    hp = HostProfile.detect(yaml_hw={"host_pressure": "4G"}, stable=False)
    assert hp.sys_free_mb == 100 // 1024 - 4096
    assert hp.pool_mb == 0
    assert hp.provenance["pool"] == "sys_free"


class Completed:
    def __init__(self, rc: int = 0, out: str = ""):
        self.returncode = rc
        self.stdout = out
        self.stderr = ""


def stub_run(dispatch):
    """subprocess.run replacement; *dispatch* maps argv -> Completed."""
    def run(cmd, **kw):
        resp = dispatch(list(cmd))
        if kw.get("check") and resp.returncode != 0:
            raise subprocess.CalledProcessError(resp.returncode, cmd)
        return resp
    return run


def tool_dispatch(amd=None, rocm=None, nvidia=None, free=None):
    fallback = Completed(1)
    table = {"amd-smi": amd, "rocminfo": rocm, "nvidia-smi": nvidia, "free": free}
    return lambda cmd: table.get(cmd[0]) or fallback


def boom(*_a, **_k):
    raise AssertionError("auto-detection must not run when vram is explicit")


def test_vendor_prefers_amd_smi(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(0, "{}"))))
    assert hardware.detect_gpu_vendor() == "amd"


def test_vendor_falls_back_to_rocminfo(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               rocm=Completed(0))))
    assert hardware.detect_gpu_vendor() == "amd"


def test_vendor_falls_back_to_nvidia(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               rocm=Completed(1),
                                               nvidia=Completed(0, "8192"))))
    assert hardware.detect_gpu_vendor() == "nvidia"


def test_vendor_nvidia_without_output_is_cpu(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               rocm=Completed(1),
                                               nvidia=Completed(0, ""))))
    assert hardware.detect_gpu_vendor() == "cpu"


def test_vendor_nothing_available_is_cpu(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run", stub_run(tool_dispatch()))
    assert hardware.detect_gpu_vendor() == "cpu"


def test_env_var_amd(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(0, "{}"))))
    assert hardware.detect_gpu_env_var() == "ROCR_VISIBLE_DEVICES"


def test_env_var_nvidia(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               nvidia=Completed(0, "8192"))))
    assert hardware.detect_gpu_env_var() == "CUDA_VISIBLE_DEVICES"


def test_env_var_inconclusive_defaults_to_rocm(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run", stub_run(tool_dispatch()))
    assert hardware.detect_gpu_env_var() == "ROCR_VISIBLE_DEVICES"


@pytest.mark.parametrize("out,expected", [
    ("8192", 8192),
    ("N/A", None),
    ("[N/A]", None),
    ("Not Supported", None),
    ("", None),
])
def test_nvidia_vram_sentinels(monkeypatch, out, expected):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(nvidia=Completed(0, out))))
    assert hardware._detect_vram_nvidia() == expected


def test_amd_vram_from_amd_smi_json(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    payload = '{"gpu_data":[{"mem_usage":{"total_vram":{"value":24576}}}]}'
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(0, payload))))
    assert hardware._detect_vram_amd() == 24576


def test_baseline_from_amd_smi(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    payload = '{"gpu_data":[{"mem_usage":{"used_vram":{"value":1234}}}]}'
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(0, payload))))
    assert _real_detect_used() == 1234


def test_baseline_from_nvidia(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               nvidia=Completed(0, "512"))))
    assert _real_detect_used() == 512


def test_baseline_nvidia_not_supported_is_none(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(amd=Completed(1),
                                               nvidia=Completed(0, "Not Supported"))))
    assert _real_detect_used() is None


def test_baseline_no_tools_is_none(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware.subprocess, "run", stub_run(tool_dispatch()))
    assert _real_detect_used() is None


def test_scanout_sums_connected_displays(tmp_path):  # §SPEC_SPECIFICATION_DETECTION
    on = tmp_path / "card0-HDMI-A-1"
    on.mkdir()
    (on / "status").write_text("connected\n")
    (on / "modes").write_text("3840x2160\n1920x1080\n")
    off = tmp_path / "card0-DP-1"
    off.mkdir()
    (off / "status").write_text("disconnected\n")
    (off / "modes").write_text("")
    assert hardware.detect_scanout_mib(tmp_path) == 95


def test_scanout_missing_dir_falls_back(tmp_path):  # §SPEC_SPECIFICATION_DETECTION
    assert (hardware.detect_scanout_mib(tmp_path / "absent")
            == hardware._RESERVE_SCANOUT_FALLBACK_MIB)


def test_scanout_bad_mode_falls_back(tmp_path):  # §SPEC_SPECIFICATION_DETECTION
    d = tmp_path / "card0-HDMI-A-1"
    d.mkdir()
    (d / "status").write_text("connected\n")
    (d / "modes").write_text("garbage\n")
    assert (hardware.detect_scanout_mib(tmp_path)
            == hardware._RESERVE_SCANOUT_FALLBACK_MIB)


def test_scanout_ignores_a_trailing_interlace_marker(tmp_path):  # §SPEC_SPECIFICATION_DETECTION
    d = tmp_path / "card0-HDMI-A-1"
    d.mkdir()
    (d / "status").write_text("connected\n")
    (d / "modes").write_text("1920x1080i\n")
    assert (hardware.detect_scanout_mib(tmp_path)
            == round(1920 * 1080 * 12 / 1048576))


def test_loaded_model_mib_counts_loaded_gpu_models_once():  # §SPEC_SPECIFICATION_DETECTION
    import json
    from pathlib import Path
    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "llama_swap_models.json")
        .read_text())
    assert hardware.loaded_model_mib(payload) == 29833


def test_other_use_subtracts_the_loaded_models():  # §SPEC_SPECIFICATION_DETECTION
    assert hardware.other_use_mib(32365, 29833) == (2532, "measured")


def test_other_use_precedence():  # §SPEC_SPECIFICATION_DETECTION
    assert hardware.other_use_mib(1437, 400) == (1037, "measured")
    assert hardware.other_use_mib(None, 0) == (None, "buckets")
    assert hardware.other_use_mib(400, 1000) == (0, "measured")


def test_system_ram_parsed_from_free(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    out = ("              total        used        free\n"
           "Mem:          131072       1000       90000\n")
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(free=Completed(0, out))))
    assert hardware._detect_system_ram_mb() == 131072


def test_pool_prefers_discrete_amd(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_vram_amd", lambda: 24576)
    monkeypatch.setattr(hardware, "_detect_vram_nvidia", lambda: 8192)
    assert hardware._detect_pool_mb() == (24576, False)


def test_pool_uses_discrete_nvidia(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_vram_amd", lambda: None)
    monkeypatch.setattr(hardware, "_detect_vram_nvidia", lambda: 8192)
    assert hardware._detect_pool_mb() == (8192, False)


def test_pool_unified_when_nvidia_reports_na(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_vram_amd", lambda: None)
    monkeypatch.setattr(hardware, "_detect_vram_nvidia", lambda: None)
    monkeypatch.setattr(hardware, "_detect_system_ram_mb", lambda: 122880)
    monkeypatch.setattr(hardware.subprocess, "run",
                        stub_run(tool_dispatch(nvidia=Completed(0, "NVIDIA GB10"))))
    assert hardware._detect_pool_mb() == (122880, True)


def test_pool_falls_back_to_system_ram_without_tools(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_vram_amd", lambda: None)
    monkeypatch.setattr(hardware, "_detect_vram_nvidia", lambda: None)
    monkeypatch.setattr(hardware, "_detect_system_ram_mb", lambda: 65536)
    monkeypatch.setattr(hardware.subprocess, "run", stub_run(tool_dispatch()))
    assert hardware._detect_pool_mb() == (65536, True)


def test_pool_raises_clean_systemexit_when_undetectable(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_vram_amd", lambda: None)
    monkeypatch.setattr(hardware, "_detect_vram_nvidia", lambda: None)
    monkeypatch.setattr(hardware.subprocess, "run", stub_run(tool_dispatch()))
    monkeypatch.setattr(hardware, "_detect_system_ram_mb",
                        lambda: (_ for _ in ()).throw(RuntimeError("no ram")))
    with pytest.raises(SystemExit):
        hardware._detect_pool_mb()


def test_detect_vram_mb_returns_pool_total(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (12345, True))
    assert hardware.detect_vram_mb() == 12345


def test_from_args_explicit_vram_skips_detection(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_pool_mb", boom)
    assert GpuProfile.from_args(vram="32G").vram_mb == 32 * 1024


def test_from_args_yaml_vram_used_when_no_cli(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_pool_mb", boom)
    assert GpuProfile.from_args(yaml_hw={"vram": "16G"}).vram_mb == 16 * 1024


def test_from_args_autodetects_when_unset(monkeypatch):  # §SPEC_SPECIFICATION_DETECTION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (24576, False))
    monkeypatch.setattr(hardware, "detect_scanout_mib", lambda *a, **k: 0)
    p = GpuProfile.from_args()
    assert p.vram_mb == 24576
    assert p.other_use_mib == 768
    assert p.other_use_source == "buckets"


def test_from_args_family_precedence():  # §SPEC_SPECIFICATION_DETECTION
    assert GpuProfile.from_args(vram="1G", gpu_family="rocm7",
                                yaml_hw={"gpu_family": "cuda12"}).family == "rocm7"
    assert GpuProfile.from_args(vram="1G",
                                yaml_hw={"gpu_family": "cuda12"}).family == "cuda12"
    assert GpuProfile.from_args(vram="1G").family == "default"


def test_from_args_yaml_baseline_when_no_cli():  # §SPEC_SPECIFICATION_ALLOCATION
    p = GpuProfile.from_args(vram="1G", yaml_hw={"baseline": "4G"})
    assert p.other_use_mib == 4 * 1024
    assert p.other_use_source == "explicit"


def test_from_args_cli_baseline_beats_yaml():  # §SPEC_SPECIFICATION_ALLOCATION
    p = GpuProfile.from_args(vram="1G", baseline="2G",
                             yaml_hw={"baseline": "4G"})
    assert p.other_use_mib == 2 * 1024
    assert p.other_use_source == "explicit"


def test_from_args_unified_uses_system_knob(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (122880, True))
    p = GpuProfile.from_args()
    assert p.other_use_mib == _UNIFIED_SYSTEM_RESERVE_DEFAULT
    assert p.other_use_source == "unified"


def test_from_args_unified_system_knob_cli_beats_yaml(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (122880, True))
    p = GpuProfile.from_args(unified_system_mb="16G",
                             yaml_hw={"unified_system": "32G"})
    assert p.other_use_mib == 16 * 1024
    assert p.other_use_source == "unified"


def test_from_args_explicit_baseline_beats_unified(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (122880, True))
    p = GpuProfile.from_args(baseline="2G")
    assert p.other_use_mib == 2 * 1024
    assert p.other_use_source == "explicit"


def test_detect_discrete_reports_measured_other_use(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (24576, False))
    monkeypatch.setattr(hardware, "detect_vram_baseline_mb", lambda: 777)
    p = GpuProfile.detect()
    assert (p.vram_mb, p.other_use_mib, p.other_use_source) == (
        24576, 777, "measured")


def test_detect_unified_uses_system_knob(monkeypatch):  # §SPEC_SPECIFICATION_ALLOCATION
    monkeypatch.setattr(hardware, "_detect_pool_mb", lambda: (122880, True))
    p = GpuProfile.detect()
    assert p.other_use_mib == _UNIFIED_SYSTEM_RESERVE_DEFAULT
    assert p.other_use_source == "unified"
