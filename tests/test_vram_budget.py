"""solve_context budget math under the affine VRAM law:

    VRAM(C, p) = model_mib + compute_mib + c*C + p*D

with C the total KV pool (= per-slot context X times parallel) and X the
solved, emitted value.
"""

from __future__ import annotations

import json
import os
import shlex
import struct

import pytest

from _gguf import write_gguf
from llama_packer import gpu_state, vram
from llama_packer.consts import _MIN_CTX_SIZE
from llama_packer.vram import (FitParams, parse_device_buffers,
                               parse_fit_log, parse_host_buffers,
                               parse_spill_mib)



def test_parse_device_buffers_sums_device_only():  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Real Dirk (-text) numbers: weights max, both contexts' KV/RS/compute,
    host-visible buffers excluded."""
    text = """\
0.00.437 I load_tensors:      Vulkan0 model buffer size =     0.00 MiB
0.24.044 I load_tensors:   CPU_Mapped model buffer size =   994.63 MiB
0.24.044 I load_tensors:      Vulkan0 model buffer size = 18904.68 MiB
0.28.744 I llama_kv_cache:    Vulkan0 KV buffer size =  8704.00 MiB
0.29.025 I llama_kv_cache:    Vulkan0 KV buffer size =  1024.00 MiB
0.28.115 I llama_memory_recurrent:    Vulkan0 RS buffer size =   448.88 MiB
0.28.928 I sched_reserve:    Vulkan0 compute buffer size =  1552.33 MiB
0.28.928 I sched_reserve: Vulkan_Host compute buffer size =  1104.34 MiB
0.894.943 I sched_reserve:    Vulkan0 compute buffer size =  1312.06 MiB
0.00.440 I llama_context: Vulkan_Host  output buffer size =     0.95 MiB
"""
    b = parse_device_buffers(text)
    assert b["weights"] == pytest.approx(18904.68)  # max, not sum; host/CPU out
    assert b["kv"] == pytest.approx(8704.00 + 1024.00)  # main + draft contexts
    assert b["rs"] == pytest.approx(448.88)
    assert b["compute"] == pytest.approx(1552.33 + 1312.06)  # host excluded
    assert b["output"] == 0.0  # host-visible → excluded


def test_parse_device_buffers_empty_log():  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    assert parse_device_buffers("garbage") == {
        "weights": 0.0, "kv": 0.0, "rs": 0.0, "compute": 0.0, "output": 0.0}



#: Real Qwen3-Reranker-0.6B CPU-shaped serve log (2026-10-23 probe): the
#: projection pass (`load_mode = none`) prints real compute sizes, so a
#: whole-log sum would double count; each pass ends in a breakdown table.
_CPU_SERVE_LOG = """\
0.00.174.400 I load_tensors:          CPU model buffer size =     0.00 MiB
0.00.176.135 I llama_context:        CPU  output buffer size =     0.58 MiB
0.00.176.234 I llama_kv_cache:        CPU KV buffer size =     0.00 MiB
0.00.182.992 I sched_reserve:        CPU compute buffer size =    36.10 MiB
0.00.183.066 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free    self   model   context   compute    unaccounted |
0.00.183.066 I common_memory_breakdown_print: |   - Host               |                  978 =   466 +     476 +      36                |
0.05.260.351 I load_tensors:   CPU_Mapped model buffer size =     0.00 MiB
0.05.260.351 I load_tensors:   CPU_Mapped model buffer size =   121.50 MiB
0.05.260.351 I load_tensors:   CPU_Mapped model buffer size =   344.78 MiB
0.05.263.659 I llama_context:        CPU  output buffer size =     0.58 MiB
0.05.263.779 I llama_kv_cache:        CPU KV buffer size =   476.00 MiB
0.05.466.825 I sched_reserve:        CPU compute buffer size =    36.10 MiB
"""


def test_parse_host_buffers_reads_final_pass():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Host sums from the final pass only: pass-1's real compute (36.10)
    must not double count, and the host weights equal the breakdown's
    model column (two CPU_Mapped buffers sum, 121.50 + 344.78)."""
    host = parse_host_buffers(_CPU_SERVE_LOG)
    assert host["weights"] == pytest.approx(121.50 + 344.78)
    assert host["kv"] == pytest.approx(476.00)
    assert host["rs"] == 0.0
    assert host["compute"] == pytest.approx(36.10)  # final pass, not 2x
    assert host["output"] == pytest.approx(0.58)


def test_parse_host_buffers_headerless_log_parses_whole():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    text = """\
0.05.260.351 I load_tensors:   CPU_Mapped model buffer size =   344.78 MiB
0.05.263.779 I llama_kv_cache:        CPU KV buffer size =   476.00 MiB
"""
    host = parse_host_buffers(text)
    assert host["weights"] == pytest.approx(344.78)
    assert host["kv"] == pytest.approx(476.00)


def test_parse_device_buffers_whole_log_device_path():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Device sums are unchanged by this refactor: host-side values of a
    CPU-shaped run contribute nothing to them (excluded upstream by the
    spill check)."""
    device = parse_device_buffers(_CPU_SERVE_LOG)
    assert device == {
        "weights": 0.0, "kv": 0.0, "rs": 0.0, "compute": 0.0, "output": 0.0}


def test_parse_spill_rejects_vulkanless_fullcpu_launch():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """A `-ngl 999` run that never got the GPU serves the full-CPU shape;
    the device-shaped spill formula sees host-visible KV and refuses."""
    assert parse_spill_mib(_CPU_SERVE_LOG) == pytest.approx(476.00)


def test_run_measure_server_cpu_shape_returns_host_buffers(  # §SPEC_SPECIFICATION_ALLOCATION_CPU
        make_model, tmp_path, guard_env):
    model = make_model("a", device="cpu")
    stub = _stub_server(
        tmp_path,
        "printf '%s\\n' \"$@\" > \"$0.args\"\n"
        + "".join(f"echo '{line}'\n" for line in _CPU_SERVE_LOG.splitlines())
        + "echo listening on http://127.0.0.1:1\nexec sleep 30\n")
    buffers = model.vram._run_measure_server(stub, "q8_0", 8192, 1, "")
    assert buffers is not None
    assert buffers["kv"] == pytest.approx(476.00)
    assert buffers["weights"] == pytest.approx(466.28)
    args = (tmp_path / "stub-measure-server.sh.args").read_text().splitlines()
    assert args.count("--n-gpu-layers") == 1  # the shape adds nothing
    assert args[args.index("--n-gpu-layers") + 1] == "0"
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "ok"


def test_run_measure_server_gpu_refuses_vulkanless_fullcpu(  # §SPEC_SPECIFICATION_ALLOCATION_CPU
        make_model, tmp_path, guard_env):
    model = make_model("a")
    stub = _stub_server(
        tmp_path,
        "printf '%s\\n' \"$@\" > \"$0.args\"\n"
        + "".join(f"echo '{line}'\n" for line in _CPU_SERVE_LOG.splitlines())
        + "echo listening on http://127.0.0.1:1\nexec sleep 30\n")
    assert model.vram._run_measure_server(stub, "q8_0", 8192, 1, "") is None
    args = (tmp_path / "stub-measure-server.sh.args").read_text().splitlines()
    assert args[args.index("-ngl") + 1] == "999"
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "spill"


def test_parse_fit_log_host_row_fallback():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Captured CPU-shaped fit-params run: the affine report row is named
    ``Host`` — today the parse rejects the whole run."""
    text = """\
0.04.426.841 D load_tensors:          CPU model buffer size =     0.00 MiB
0.04.428.293 D llama_kv_cache:        CPU KV buffer size =     0.00 MiB
0.04.428.298 D llama_kv_cache: size =  476.00 MiB (  8192 cells,  28 layers,  1/1 seqs), K (q8_0):  238.00 MiB, V (q8_0):  238.00 MiB
0.04.434.024 D sched_reserve:        CPU compute buffer size =   316.33 MiB
0.00.422.303 I common_memory_breakdown_print: |   - Host               |                 1258 =   466 +     476 +     316                |
Host 466 476 316
"""
    parsed = parse_fit_log(text)
    assert parsed is not None
    assert parsed["model"] == 466
    assert parsed["context"] == 476
    assert parsed["compute"] == 316
    assert parsed["kv"] == pytest.approx(476.00)
    assert parsed["rs"] == 0.0 and parsed["rs_cells"] == 0


def test_parse_fit_log_prefers_device_row():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    text = """\
Vulkan0 18904 8704 1552
Host 466 476 316
"""
    parsed = parse_fit_log(text)
    assert parsed is not None
    assert parsed["model"] == 18904
    assert (parsed["context"], parsed["compute"]) == (8704, 1552)


def test_parse_fit_log_prefers_host_when_asked():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    text = """\
Vulkan0 18904 8704 1552
Host 466 476 316
"""
    parsed = parse_fit_log(text, prefer_host=True)
    assert parsed is not None
    assert parsed["model"] == 466
    assert (parsed["context"], parsed["compute"]) == (476, 316)


def test_cpu_fit_prefers_host_row(make_model, tmp_path):  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """With both report rows present, a CPU-placed model is measured from
    Host and a GPU model from the device row."""
    stub = tmp_path / "stub-fit.sh"
    stub.write_text("#!/bin/sh\necho 'Vulkan0 18904 8704 1552'\n"
                    "echo 'Host 466 476 316'\n")
    stub.chmod(0o755)
    cpu = make_model("row-cpu", device="cpu", context_length=8192)
    parsed = cpu.vram.fit_params(str(stub), fit_ctx=4096)
    assert parsed is not None
    assert (parsed["model"], parsed["compute"]) == (466, 316)
    gpu = make_model("row-gpu", context_length=8192)
    parsed = gpu.vram.fit_params(str(stub), fit_ctx=4096)
    assert parsed is not None
    assert (parsed["model"], parsed["compute"]) == (18904, 1552)


def test_measure_affine_trio_cpu_shape_persists_host_quad(  # §SPEC_SPECIFICATION_ALLOCATION_CPU
        make_model, tmp_path):
    """Stub fit-params replays the three captured CPU-shaped runs
    (8192/1, 8192/2, 4096/1); c = (476−238)/4096, D = 0, weights 466.
    The persisted block carries the CPU device in its shape stamp."""
    stub = _stub_fit_run(tmp_path)
    model = make_model("a", device="cpu", context_length=8192)
    model.vram.remeasure = False
    params = model.vram.fit_params_static(
        stub, cache_type="q8_0", llama_args="--n-gpu-layers 0",
        allow_cpu=True)
    assert params is not None
    assert params.model_mib == 466
    assert params.kv_per_token_mib == pytest.approx(
        (476.0 - 238.0) / (8192 - 4096))
    assert params.slot_mib == 0.0
    assert params.compute_mib == 316
    assert params.source == "fit-estimate"
    assert params.shape == "--n-gpu-layers 0"
    # persisted under the same shape → a later call reuses it unchanged
    again = model.vram.fit_params_static(stub, cache_type="q8_0",
                                         llama_args="--n-gpu-layers 0",
                                         allow_cpu=True)
    assert again == params


def test_host_measurement_does_not_leak_into_vram_pricing(make_model,  # §SPEC_SPECIFICATION_ALLOCATION_CPU
                                                         tmp_path):
    # measurement (allow_cpu=True, the host ledger) caches the same quad; a
    # VRAM-priced call must still see None, or the CPU-served model is charged
    # to the chat solve after all.
    stub = _stub_fit_run(tmp_path)
    model = make_model("a", device="cpu", context_length=8192)
    model.vram.remeasure = False
    assert model.vram.fit_params_static(
        stub, cache_type="q8_0", llama_args="--n-gpu-layers 0",
        allow_cpu=True) is not None
    assert model.vram.fit_params_static(
        stub, cache_type="q8_0", llama_args="--n-gpu-layers 0") is None


#: Captured CPU-shaped llama-fit-params runs (Qwen3-Reranker-0.6B-Q6_K,
#: q8_0, `--n-gpu-layers 0`, 2026-10-23 probe): the affine trio replays.
_P1_RUN = """\
0.04.426.841 D load_tensors:          CPU model buffer size =     0.00 MiB
0.04.428.293 D llama_kv_cache:        CPU KV buffer size =     0.00 MiB
0.04.428.298 D llama_kv_cache: size =  476.00 MiB (  8192 cells,  28 layers,  1/1 seqs), K (q8_0):  238.00 MiB, V (q8_0):  238.00 MiB
0.04.434.024 D sched_reserve:        CPU compute buffer size =   316.33 MiB
0.00.422.303 I common_memory_breakdown_print: |   - Host               |                 1258 =   466 +     476 +     316                |
Host 466 476 316
"""

_P2_RUN = """\
0.00.165.274 D load_tensors:          CPU model buffer size =     0.00 MiB
0.00.166.729 D llama_kv_cache:        CPU KV buffer size =     0.00 MiB
0.00.171.332 D llama_kv_cache: size =  476.00 MiB (  8192 cells,  28 layers,  1/2 seqs), K (q8_0):  238.00 MiB, V (q8_0):  238.00 MiB
0.00.171.728 D sched_reserve:        CPU compute buffer size =   312.33 MiB
0.00.172.375 I common_memory_breakdown_print: |   - Host               |                 1254 =   466 +     476 +     312                |
Host 466 476 312
"""

_R3_RUN = """\
0.00.164.528 D load_tensors:          CPU model buffer size =     0.00 MiB
0.00.165.665 D llama_kv_cache:        CPU KV buffer size =     0.00 MiB
0.00.165.670 D llama_kv_cache: size =  238.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (q8_0):  119.00 MiB, V (q8_0):  119.00 MiB
0.00.171.438 D sched_reserve:        CPU compute buffer size =   312.33 MiB
0.00.171.438 I common_memory_breakdown_print: |   - Host               |                 1016 =   466 +     238 +     312                |
Host 466 238 312
"""


def _stub_fit_run(tmp_path):
    """Fake llama-fit-params: replays the captured CPU trio, selected by
    the `-c`/`--parallel` value it was invoked with."""
    for name, text in (("p1", _P1_RUN), ("p2", _P2_RUN), ("r3", _R3_RUN)):
        (tmp_path / f"fit-{name}.out").write_text(text)
    stub = tmp_path / "stub-fit-params.sh"
    stub.write_text(
        "#!/bin/sh\n"
        'c=""; p=""; prev=""\n'
        'for arg in "$@"; do\n'
        '  [ "$prev" = "-c" ] && c="$arg"\n'
        '  [ "$prev" = "--parallel" ] && p="$arg"\n'
        '  prev="$arg"\n'
        'done\n'
        f'if [ "$c" = "4096" ]; then exec cat "{tmp_path}/fit-r3.out"; fi\n'
        f'if [ "$p" = "2" ]; then exec cat "{tmp_path}/fit-p2.out"; fi\n'
        f'exec cat "{tmp_path}/fit-p1.out"\n')
    stub.chmod(0o755)
    return str(stub)






def test_parse_spill_mib_host_kv_is_spill():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Host KV = the capacity-spill signature; structural CPU-mapped
    weights (<= 2 GiB) and host compute/output staging are not spill."""
    text = """\
0.00.437 I load_tensors:      Vulkan0 model buffer size = 18904.68 MiB
0.24.044 I load_tensors:   CPU_Mapped model buffer size =   994.63 MiB
0.28.744 I llama_kv_cache:    Vulkan0 KV buffer size =  4352.00 MiB
0.28.745 I llama_kv_cache: Vulkan_Host KV buffer size =  4352.00 MiB
0.28.928 I sched_reserve: Vulkan_Host compute buffer size =  1104.34 MiB
0.00.440 I llama_context: Vulkan_Host  output buffer size =     0.95 MiB
"""
    assert parse_spill_mib(text) == pytest.approx(4352.00)


def test_parse_spill_mib_cpu_map_is_not_spill():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """CPU_Mapped weights are deliberate mmap placement, whatever their size."""
    text = """\
0.02.680.381 I load_tensors:      Vulkan0 model buffer size = 24172.64 MiB
0.02.680.381 I load_tensors:   CPU_Mapped model buffer size =   515.31 MiB
0.02.680.382 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
"""
    assert parse_spill_mib(text) == 0.0


def test_parse_spill_mib_exact_cpu_weights_beyond_tolerance():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    """Weights on the exact CPU device above the structural headroom spill."""
    text = """\
0.00.437 I load_tensors:      Vulkan0 model buffer size =  8000.00 MiB
0.24.044 I load_tensors:          CPU model buffer size = 12000.00 MiB
0.24.044 I load_tensors:   CPU_Mapped model buffer size =  6000.00 MiB
0.28.744 I llama_kv_cache:    Vulkan0 KV buffer size =  1000.00 MiB
"""
    assert parse_spill_mib(text) == pytest.approx(12000.00 - 2048.0)


def test_parse_spill_mib_clean_log_is_zero():  # §SPEC_SPECIFICATION_ALLOCATION_CPU
    text = """\
0.00.437 I load_tensors:      Vulkan0 model buffer size = 18904.68 MiB
0.28.744 I llama_kv_cache:    Vulkan0 KV buffer size =  8704.00 MiB
0.28.928 I sched_reserve:    Vulkan0 compute buffer size =  1552.33 MiB
0.28.928 I sched_reserve: Vulkan_Host compute buffer size =  1104.34 MiB
0.00.440 I llama_context: Vulkan_Host  output buffer size =     0.95 MiB
"""
    assert parse_spill_mib(text) == 0.0



def _stub_server(tmp_path, body: str) -> str:
    path = tmp_path / "stub-measure-server.sh"
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


_OK_BODY = """\
echo '0.00.437 I load_tensors:      Vulkan0 model buffer size = 18904.68 MiB'
echo '0.28.744 I llama_kv_cache:    Vulkan0 KV buffer size =  8704.00 MiB'
echo '0.28.928 I sched_reserve:    Vulkan0 compute buffer size =  1552.33 MiB'
echo listening on http://127.0.0.1:1
exec sleep 30
"""


@pytest.fixture
def guard_env(tmp_path, monkeypatch):
    """Clear pre-flight, tmp cache dir, fast stall window."""
    monkeypatch.setattr(vram.gpu_state, "llama_processes", lambda: [])
    monkeypatch.setattr(vram, "_MEASURE_STALL_S", 1)
    monkeypatch.setenv("LLAMA_PACKER_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_run_measure_server_ok_and_child_dead(make_model, tmp_path, guard_env):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("a")
    buffers = model.vram._run_measure_server(
        _stub_server(tmp_path, _OK_BODY), "q8_0", 8192, 1, "")
    assert buffers is not None
    assert buffers["kv"] == pytest.approx(8704.0)
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "ok" and entry["pid"]
    with pytest.raises(ProcessLookupError):
        os.killpg(entry["pid"], 0)  # our child died with its measurement


def test_run_measure_server_rejects_spill(make_model, tmp_path, guard_env):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    body = ("echo '0.00 I llama_kv_cache: Vulkan_Host KV buffer size = "
            "8704.00 MiB'\necho listening on http://127.0.0.1:1\nexec sleep 30\n")
    model = make_model("a")
    assert model.vram._run_measure_server(
        _stub_server(tmp_path, body), "q8_0", 8192, 1, "") is None
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "spill"


def test_run_measure_server_refused_beside_processes(make_model, tmp_path,  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
                                                    monkeypatch):
    monkeypatch.setattr(vram.gpu_state, "llama_processes",
                        lambda: ["123 jk /x/llama-server -m y"])
    monkeypatch.setenv("LLAMA_PACKER_CACHE_DIR", str(tmp_path / "cache"))
    model = make_model("a")
    # A nonexistent binary proves the refusal happened before any spawn.
    assert model.vram._run_measure_server(
        str(tmp_path / "never-spawned"), "q8_0", 8192, 1, "") is None
    entry = json.loads((tmp_path / "cache" / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "refused-processes"


def test_run_measure_server_stall_abandons_quickly(make_model, tmp_path,  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
                                                   guard_env):
    model = make_model("a")
    stub = _stub_server(tmp_path, "echo starting\nexec sleep 60\n")
    buffers = model.vram._run_measure_server(stub, "q8_0", 8192, 1, "")
    assert buffers is None  # well under _MEASURE_TIMEOUT_S
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "stall"
    with pytest.raises(ProcessLookupError):
        os.killpg(entry["pid"], 0)


def test_run_measure_server_exit_detected(make_model, tmp_path, guard_env):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("a")
    stub = _stub_server(tmp_path, "exit 1\n")
    assert model.vram._run_measure_server(stub, "q8_0", 8192, 1, "") is None
    entry = json.loads((guard_env / "measure-journal.jsonl")
                       .read_text().splitlines()[-1])
    assert entry["outcome"] == "exited"




def test_solve_context_fits_design(make_model, fit_params_block):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    model = make_model("a", **{"derived": fit_params_block})
    ctx = model.vram.solve_context(32768, fit_bin="unused")
    # available = 32768 - 2048 = 30720; remaining = 30720 - 10000 - 1000 = 19720
    # design cost = (0.5*32768 + 0) * 1 = 16384 <= 19720 -> design context
    assert ctx == 32768


def test_solve_context_scales_down_and_rounds(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    fm = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 1000, "cache_type": "q8_0", "source": "llama-server", "shape": ""}
    model = make_model("b", **{"derived": fm})
    ctx = model.vram.solve_context(32768, fit_bin="unused")
    # remaining = 30720 - 26000 = 4720; X = 4720/(0.5*1) = 9440 -> rounded 8192
    assert ctx == 8192


def test_solve_context_slot_mib_charged_per_slot(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    # A nonzero D is charged once per slot: at p=2 the KV pool doubles AND
    # the slot cost doubles, so the affordable per-slot context shrinks.
    fm = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 300.0,
          "compute_mib": 1000, "cache_type": "q8_0", "source": "llama-server", "shape": ""}
    model = make_model("b2", **{"derived": fm})
    p1 = model.vram.solve_context(32768, fit_bin="unused", parallel=1)
    p2 = model.vram.solve_context(32768, fit_bin="unused", parallel=2)
    # p=1: X = (4720 - 300)/0.5 = 8840 -> 8192
    # p=2: X = (4720 - 600)/(0.5*2) = 4120 -> 4096
    assert p1 == 8192
    assert p2 == 4096

def test_solve_context_floors_at_min(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    import logging

    fm = {"model_mib": 32000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 0, "cache_type": "q8_0",
          "source": "llama-server", "shape": ""}
    model = make_model("c", **{"derived": fm})
    with caplog.at_level(logging.WARNING):
        ctx = model.vram.solve_context(32768, fit_bin="unused", spare_mb=1024)
    assert ctx == _MIN_CTX_SIZE
    # The warning must say what the user gets and why: needs vs budget and
    # the verdict (the model cannot load — the planner disables it).
    msg = next(r.message for r in caplog.records
               if "need" in r.message and "budget" in r.message)
    assert "32000" in msg         # needs MiB
    assert "30656" in msg         # budgeted MiB (32768 - 1088 - 1024)
    assert "cannot load" in msg
    # The budget verdict is recorded for the planner's gating check.
    assert model.vram.over_budget_reason is not None
    assert "32000" in model.vram.over_budget_reason
    assert model.vram.vram_squeezed is False


def test_solve_context_never_reports_a_context_it_cannot_afford(make_model,  # §SPEC_SPECIFICATION_ALLOCATION
                                                           caplog):
    """The invariant: an emitted entry must never need more VRAM than exists.

    The window this covers is narrow — the model loads,
    so ``remaining > 0`` and no over-budget fires, but the honest context
    left is below the minimum; ``_auto_parallel`` infers feasibility from
    ``ctx >= floor``, so a fabricated value would be accepted as a real slot
    count.

    VRAM than exists.
    """
    import logging
    from llama_packer.vram import _MIN_CTX_SIZE

    fm = {"model_mib": 20471, "kv_per_token_mib": 0.02743133544921875,
          "slot_mib": 448.87, "compute_mib": 1174, "source": "llama-server",
          "cache_type": "q8_0", "shape": ""}
    model = make_model("tight", **{"derived": fm})

    # 24576 - reserve(2048) - weights(20471) - compute(1174) leaves ~883 MiB.
    with caplog.at_level(logging.WARNING):
        ctx = model.vram.solve_context(24576, fit_bin="unused", spare_mb=0,
                                  parallel=4, design_ctx=202752)
    assert ctx < _MIN_CTX_SIZE, "reported a servable context"
    assert model.vram.over_budget_reason is not None
    assert "below the" in model.vram.over_budget_reason


def test_solve_context_serves_normally_when_the_minimum_is_reachable(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """One MiB more budget and the same model serves -- so the guard above
    is a threshold, not a blanket refusal."""
    fm = {"model_mib": 20471, "kv_per_token_mib": 0.02743133544921875,
          "slot_mib": 448.87, "compute_mib": 1174, "source": "llama-server",
          "cache_type": "q8_0", "shape": ""}
    model = make_model("roomy", **{"derived": fm})
    ctx = model.vram.solve_context(24576, fit_bin="unused", spare_mb=0,
                              parallel=1, design_ctx=202752)
    assert ctx >= 4096
    assert model.vram.over_budget_reason is None


def test_solve_context_applies_spare(make_model, fit_params_block):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    model = make_model("d", **{"derived": fit_params_block})
    ctx = model.vram.solve_context(32768, fit_bin="unused", spare_mb=3072)
    # available = 32768 - 2048 - 3072 = 27648; remaining = 27648-11000 = 16648
    # design cost = 16384 <= 16648 -> design still fits
    assert ctx == 32768




def test_solve_context_over_budget_when_available_nonpositive(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    import logging

    fm = {"model_mib": 1000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 100, "cache_type": "q8_0",
          "source": "llama-server", "shape": ""}
    model = make_model("nb", **{"derived": fm})
    with caplog.at_level(logging.WARNING):
        ctx = model.vram.solve_context(32768, fit_bin="unused", spare_mb=40000)
    assert ctx == _MIN_CTX_SIZE
    assert model.vram.over_budget_reason is not None
    assert "exhausted" in model.vram.over_budget_reason
    assert model.vram.vram_squeezed is False


def test_solve_context_squeezed_flag_when_design_does_not_fit(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    # Weights fit but the full 32768 design context does not: the solve
    # falls back smaller and flags the squeeze for the description note.
    fm = {"model_mib": 32000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 100, "cache_type": "q8_0",
          "source": "llama-server", "shape": ""}
    model = make_model("sq", **{"derived": fm})
    ctx = model.vram.solve_context(49152, fit_bin="unused", spare_mb=0)
    # available = 47104; remaining = 47104 - 32100 = 15004
    # design cost = 16384 > 15004 -> squeezed; not over budget.
    assert ctx < 32768
    assert model.vram.over_budget_reason is None
    assert model.vram.vram_squeezed is True


def test_solve_context_flags_reset_between_calls(make_model, fit_params_block):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """Flags are per-solve: a tight call's verdict must not leak into the
    next call's plan (groups may carry different spare)."""
    tight = make_model("r1", **{"derived": {
        "model_mib": 50000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
        "compute_mib": 100, "cache_type": "q8_0",
        "source": "llama-server", "shape": ""}})
    tight.vram.solve_context(49152, fit_bin="unused", spare_mb=0)
    assert tight.vram.over_budget_reason is not None

    # Same budget object, looser effective budget via the fitting block:
    # swap the measured quad for one that fits and the flags must clear.
    tight.vram.effective_static = lambda *a, **k: (
        1000, 0.5, 0.0, 100)
    ctx = tight.vram.solve_context(49152, fit_bin="unused", spare_mb=0)
    assert tight.vram.over_budget_reason is None
    assert tight.vram.vram_squeezed is False
    assert ctx >= _MIN_CTX_SIZE


def test_solve_context_zero_kv_exact_fit_serves_design(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    fm = {"model_mib": 2000, "kv_per_token_mib": 0.0, "slot_mib": 0.0,
          "compute_mib": 814, "cache_type": "q8_0",
          "source": "llama-server", "shape": ""}
    model = make_model("zk", context_length=32768, **{"derived": fm})
    ctx = model.vram.solve_context(3902, fit_bin="unused", reserve_mib=1088)
    assert ctx == 32768
    assert model.vram.over_budget_reason is None


def test_solve_context_kv_exact_fit_still_cannot_load(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    fm = {"model_mib": 2000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 814, "cache_type": "q8_0",
          "source": "llama-server", "shape": ""}
    model = make_model("kv", context_length=32768, **{"derived": fm})
    ctx = model.vram.solve_context(3902, fit_bin="unused", reserve_mib=1088)
    assert ctx == _MIN_CTX_SIZE
    assert model.vram.over_budget_reason is not None


def test_solve_context_takes_the_resolved_reserve(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    fm = {"model_mib": 50000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
          "compute_mib": 1000, "cache_type": "q8_0", "source": "llama-server", "shape": ""}
    model = make_model("mm", **{"derived": fm})
    plain = model.vram.solve_context(65536, fit_bin="unused", reserve_mib=0)
    margined = model.vram.solve_context(65536, fit_bin="unused",
                                        reserve_mib=1088)
    assert plain == 28672
    assert margined == 24576




def test_shape_key_strips_only_known_logging_flags():  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    # is the single decision point for what counts as a VRAM shape change.
    assert vram.shape_key("--flash-attn on -lv 5") == "--flash-attn on"
    assert vram.shape_key("-lv 5 --log-file x.log --flash-attn on") == \
        "--flash-attn on"
    assert vram.shape_key("-v --log-prefix --flash-attn on") == \
        "--flash-attn on"
    # Unknown flags are kept: a new memory-relevant flag is never ignored.
    assert vram.shape_key("--new-memory-flag on -lv 5") == \
        "--new-memory-flag on"
    # Quoted values survive the stamp round trip.
    quoted = vram.shape_key('--foo "a b" --flash-attn on')
    assert shlex.split(quoted) == ['--foo', 'a b', '--flash-attn', 'on']


def test_derived_block_reused_when_only_logging_flag_changes(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
        make_model, monkeypatch):
    # verbose server logs fleet-wide must not force a fleet re-measure.
    vb = make_model("s").vram
    seen = []

    def fake_trio(design, cache_type, llama_args, source, fit_bin):
        seen.append(llama_args)
        return FitParams(1000, 0.1, 10, 100, source, cache_type,
                         vram.shape_key(llama_args))

    monkeypatch.setattr(vb, "_measure_affine_trio", fake_trio)
    monkeypatch.setattr(vb, "_persist", lambda params: None)
    plain = vb.fit_params_static("unused", llama_args="--flash-attn on")
    verbose = vb.fit_params_static("unused",
                                   llama_args="--flash-attn on -lv 5")
    assert plain is verbose
    assert plain.shape == "--flash-attn on"
    assert len(seen) == 1
    # A real memory flag still re-measures.
    changed = vb.fit_params_static("unused",
                                   llama_args="--flash-attn off -lv 5")
    assert changed is not plain
    assert len(seen) == 2




def test_solve_context_unestimable_falls_back_to_design(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    """No measurement source -> design ctx + unestimated flag, never raise."""
    import logging

    model = make_model("ue", context_length=32768)
    model.vram.effective_static = lambda *a, **k: None
    model.vram._last_fit_failure = {
        "outcome": "crash", "rc": 1, "brief": "CUDA error: OOM"}
    with caplog.at_level(logging.WARNING, logger="llama_packer.vram"):
        ctx = model.vram.solve_context(32768, fit_bin="unused")
    assert ctx == 32768
    assert model.vram.unestimated_reason is not None
    failed = [r.message for r in caplog.records if "probe failed" in r.message]
    # device, the model, the probe's exit code, the guess, and how to diagnose.
    assert len(failed) == 1
    assert failed[0] == (
        "GPU0 probe failed for ue: fit-params -> 1: CUDA error: OOM; "
        "serving at 32k context (no VRAM estimate). Check fit-params logs in "
        "~/.cache/llama-packer/fit-params-failures/ or run "
        "`llama-packer --check -V`")
    # The warning is deduped: a repeat solve logs it once.
    model.vram.solve_context(32768, fit_bin="unused")
    assert sum("probe failed" in r.message for r in caplog.records) == 1


def test_fit_params_undecodable_output_returns_none(make_model, monkeypatch,  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
                                                    caplog):
    import logging
    import subprocess

    model = make_model("uf")
    budget = model.vram

    def fake_run(cmd, **kw):
        raise UnicodeDecodeError("utf-8", b"\xc4", 0, 1,
                                 "invalid continuation byte")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with caplog.at_level(logging.WARNING, logger="llama_packer.vram"):
        assert budget.fit_params("fit-bin", fit_ctx=1024) is None
    assert any("fit-params failed" in r.message for r in caplog.records)


def test_solve_context_vllm_no_estimate_returns_design(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_SOLVE
    # vLLM model with no estimator and no local safetensors: graceful fallback.
    model = make_model("f", backend="vllm", hf_repo="org/model",
                       context_length=65536)
    ctx = model.vram.solve_context(32768, fit_bin="unused")
    assert ctx == 65536




def test_fit_params_static_derives_affine_pair(make_model, monkeypatch):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("ap", **{"derived": None})

    def fake_pair(fit_bin, cache_type, llama_args=""):
        return FitParams(model_mib=18905, kv_per_token_mib=0.0332,
                         slot_mib=448.25, compute_mib=4036,
                         source="fit-estimate", cache_type=cache_type)

    monkeypatch.setattr(model.vram, "_fit_params_serve", fake_pair)
    fp = model.vram.fit_params_static("/bin/fit", cache_type="q8_0")
    assert fp is not None
    assert fp.source == "fit-estimate"
    # v3 block persisted with the calibrated estimate
    block = model.measured_block()
    assert block["kv_per_token_mib"] == 0.0332
    assert block["slot_mib"] == 448.25
    assert block["source"] == "fit-estimate"
    assert "ctx_factor" not in block and "parallel" not in block


def test_fit_params_static_measure_failure_uses_transient_fit_params(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
        make_model, monkeypatch):
    model = make_model("ap2", **{"derived": None})
    c_true, d_true = 0.0332, 150.0

    def fake_fit_params(*, fit_bin, fit_ctx, cache_type, parallel,
                        model_path=None, label=None, llama_args=""):
        # The KV pool line carries the per-slot cost (SWA ring / RS cells)
        # exactly as the real -lv 5 log does.
        return {"model": 18114, "context": 500, "compute": 505,
                "kv": c_true * fit_ctx + d_true * parallel,
                "rs": 0.0, "rs_cells": 0}

    monkeypatch.setattr(model.vram, "_fit_params_serve",
                        lambda *a, **k: None)
    monkeypatch.setattr(model.vram, "fit_params", fake_fit_params)
    fp = model.vram.fit_params_static("/bin/fit", cache_type="q8_0")
    assert fp is not None
    assert fp.source == "fit-params"
    assert fp.kv_per_token_mib == pytest.approx(c_true, abs=2e-3)
    assert fp.slot_mib == pytest.approx(d_true, abs=2e-2)
    # Transient: never persisted — the next run retries the calibrated path.
    assert model.measured_block() is None


def test_fit_params_static_vram_mib_prediction(make_model, fit_params_block):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    """The persisted constants predict memory for any (context, slots)."""
    model = make_model("pred", **{"derived": fit_params_block})
    fp = model.vram.fit_params_static("unused")
    # model + compute + c*pool + p*D
    assert fp.vram_mib(ctx_per_slot=8192, parallel=4) == int(
        10000 + 1000 + 0.5 * (8192 * 4) + 0.0 * 4)


def test_fit_params_static_pair_failure_falls_back(make_model, monkeypatch):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("pf", **{"derived": None})
    monkeypatch.setattr(model.vram, "fit_params", lambda *a, **k: None)
    assert model.vram.fit_params_static("/bin/fit") is None




def test_legacy_block_stale_and_rewritten(make_model, fit_params_block):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    legacy = dict(fit_params_block)
    legacy.pop("kv_per_token_mib")
    legacy.pop("slot_mib")
    legacy["ctx_factor"] = 0.5
    legacy["parallel"] = 8
    model = make_model("lg", **{"fit-params": legacy})
    # The pre-affine block cannot be decomposed into (c, D): stale.
    assert model.vram.saved_for("q8_0") is None
    assert model.vram.fit_params_static("unused") is None  # binary unusable


def test_fit_params_static_cache_type_mismatch_remeasures(  # §SPEC_SPECIFICATION_CACHETYPE
        make_model, fit_params_block):
    model = make_model("s", **{"derived": fit_params_block})
    assert model.vram.fit_params_static("unused", cache_type="q8_0") is not None
    # A different cache type has no readable block and no binary: None.
    assert model.vram.fit_params_static("unused", cache_type="f16") is None



def _vision(make_model, tmp_path, stem, fit, **extra):
    """Vision model (mmproj companion) with a fit-params block."""
    (tmp_path / f"{stem}-mmproj.gguf").write_bytes(b"mm")
    block = {"file": f"{stem}-mmproj.gguf", "capabilities": ["image"]}
    tokens = {k: v for k, v in extra.items()
              if k in ("image_min_tokens", "image_max_tokens")}
    rest = {k: v for k, v in extra.items() if k not in tokens}
    block.update(tokens)
    fm = {"derived": fit, "mmproj": block}
    fm.update(rest)
    return make_model(stem, **fm)


def test_solve_context_image_floor_raises_ctx(make_model, tmp_path):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    # A declared image budget plus the output reserve must fit the solved
    # context: the ctx is raised from the rounded-down value to the floor
    # when affordable.
    fit = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
           "compute_mib": 1000, "cache_type": "q8_0",
           "source": "llama-server", "shape": ""}
    model = _vision(make_model, tmp_path, "i", fit, image_max_tokens=7500)
    ctx = model.view_for(True).vram.solve_context(
        32768, fit_bin="unused", include_mmproj=True)
    # remaining = 30720 - 26000 - mmproj(0 + 150) = 4570; affordable 9140
    # tokens; rounded ctx 8192 -> raised to 7500 + 1024 reserve = 8524
    assert ctx == 8524


def test_solve_context_image_floor_unaffordable_warns(make_model, tmp_path, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    import logging

    fit = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
           "compute_mib": 1000, "cache_type": "q8_0",
           "source": "llama-server", "shape": ""}
    model = _vision(make_model, tmp_path, "i", fit, image_max_tokens=16384)
    with caplog.at_level(logging.WARNING):
        ctx = model.view_for(True).vram.solve_context(
            32768, fit_bin="unused", include_mmproj=True)
    # floor 16384 > affordable 11060: ctx raised to what fits, warning
    assert ctx == 11060
    assert any("large images may still not fit" in r.message
               for r in caplog.records)


def test_solve_context_image_floor_native_vision(make_model, tmp_path):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    """Native vision (no mmproj file) must still get the image floor.

    Qwen3-VL / Gemma3 have vision baked into the main weights. image_max_tokens
    is set, image tokens count against context, and the per-slot floor applies.

    """
    fit = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
           "compute_mib": 1000, "cache_type": "q8_0",
           "source": "llama-server", "shape": ""}
    model = make_model("i", **{"derived": fit, "image_max_tokens": 9440})
    ctx = model.vram.solve_context(32768, fit_bin="unused", include_mmproj=True)
    assert ctx >= 9440


def test_solve_context_text_variant_ignores_image_floor(make_model, tmp_path):  # §SPEC_SPECIFICATION_MANAGEMENT_SIDECARS
    # The -text variant serves no vision, so the floor must not apply.
    fit = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
           "compute_mib": 1000, "cache_type": "q8_0",
           "source": "llama-server", "shape": ""}
    model = _vision(make_model, tmp_path, "i", fit, image_max_tokens=9440)
    ctx = model.vram.solve_context(32768, fit_bin="unused", include_mmproj=False)
    assert ctx == 8192


def _write_mmproj(path, *, patch=16, merge=2, projector="qwen3vl_merger"):
    """Write a minimal but valid GGUF carrying clip vision geometry."""
    kv = {"clip.vision.patch_size": patch, "clip.projector_type": projector}
    if merge:
        kv["clip.vision.spatial_merge_size"] = merge
    write_gguf(path, arch="clip", context_length=None, kv=kv)


def _vision_geom(make_model, tmp_path, stem, fit, *, patch=16, merge=2,
                 projector="qwen3vl_merger", **extra):
    """Vision model whose mmproj carries real clip geometry."""
    p = tmp_path / f"{stem}-mmproj.gguf"
    _write_mmproj(p, patch=patch, merge=merge, projector=projector)
    fm = {"derived": fit, "mmproj": {"file": p.name,
                                     "capabilities": ["image"]}}
    fm.update(extra)
    return make_model(stem, **fm)


_FIT = {"model_mib": 25000, "kv_per_token_mib": 0.5, "slot_mib": 0.0,
        "compute_mib": 1000, "cache_type": "q8_0",
        "source": "llama-server", "shape": ""}


def test_min_image_megapixels_converts_through_geometry(make_model, tmp_path):  # §VISION_CONTEXT_LLAMA_CPP
    """2 megapixels at 1024 pixels/token is 1953 image tokens.

    """
    model = _vision_geom(make_model, tmp_path, "i", _FIT,
                         min_image_megapixels=2)
    assert model.vision_geometry.pixels_per_token == 1024
    assert model.min_image_tokens == 1953
    assert model.image_output_reserve_tokens == 1024


def test_min_image_megapixels_floor_includes_output_reserve(make_model, tmp_path):  # §VISION_CONTEXT_LLAMA_CPP
    """The floor is image tokens plus room to answer, not the image alone.

    """
    model = _vision_geom(make_model, tmp_path, "i", _FIT,
                         min_image_megapixels=1, image_output_reserve=2048)
    assert model.min_image_tokens == 977
    assert model.view_for(True).vram._image_floor_tokens(True) == 977 + 2048


def test_min_image_megapixels_ignored_on_non_proportional(make_model, tmp_path,  # §VISION_CONTEXT_LLAMA_CPP
                                                            caplog):
    """A projector that does not scale with pixels cannot honour the knob.

    """
    import logging
    model = _vision_geom(make_model, tmp_path, "i", _FIT, patch=14, merge=1,
                         projector="minicpmv4_6", min_image_megapixels=2)
    assert model.min_image_tokens is None
    with caplog.at_level(logging.WARNING):
        model.image_budget_warnings()
    assert any("does not scale with resolution" in r.message
               for r in caplog.records)


def test_min_image_megapixels_too_large_warns(make_model, tmp_path, caplog):  # §VISION_CONTEXT_LLAMA_CPP
    """A budget above the declared cap is reported, then clamped.

    """
    import logging
    model = _vision_geom(make_model, tmp_path, "i", _FIT,
                         min_image_megapixels=20, image_max_tokens=16384)
    assert model.min_image_tokens == 19531          # 20 MP at 1024 px/token
    with caplog.at_level(logging.WARNING):
        model.image_budget_warnings()
    assert any("above image_max_tokens" in r.message for r in caplog.records)
    assert model.view_for(True).vram._image_floor_tokens(True) == 16384 + 1024


def test_min_image_megapixels_zero_allows_shedding(make_model, tmp_path, caplog):  # §VISION_CONTEXT_LLAMA_CPP
    """0 means vision is not required; it may be shed, and that warns.

    """
    import logging
    model = _vision_geom(make_model, tmp_path, "i", _FIT,
                         min_image_megapixels=0)
    assert model.min_image_tokens is None
    with caplog.at_level(logging.WARNING):
        model.image_budget_warnings()
    assert any("vision is not required" in r.message for r in caplog.records)




def test_measure_affine_trio_small_design_exact(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("t", context_length=6144)
    pools = {6144: 400.0, 3072: 220.0}  # 180 MiB linear over 3072 tokens

    def fake_fit_params(*, fit_bin="", fit_ctx=0, cache_type="q8_0",
                        parallel=1, llama_args="", **kw):
        return {"model": 1000, "kv": pools[fit_ctx], "rs": 0.0,
                "compute": 100}

    model.vram.fit_params = fake_fit_params
    fp = model.vram._measure_affine_trio(6144, "q8_0", "", "fit-estimate",
                                         "unused")
    assert fp is not None
    assert fp.kv_per_token_mib == pytest.approx(180 / 3072)
    assert fp.model_mib == 1000 and fp.compute_mib == 100
    assert fp.slot_mib == 0.0 and fp.source == "fit-estimate"


def test_measure_affine_trio_sub4k_design_still_measures(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    """Even a sub-4k design (an error or a testcase for text models) now
    measures exactly instead of returning None — no per-run retry tax."""
    model = make_model("t", context_length=4096)
    pools = {4096: 300.0, 2048: 200.0}  # 100 MiB over 2048 tokens

    def fake_fit_params(*, fit_bin="", fit_ctx=0, cache_type="q8_0",
                        parallel=1, llama_args="", **kw):
        return {"model": 900, "kv": pools[fit_ctx], "rs": 0.0,
                "compute": 50}

    model.vram.fit_params = fake_fit_params
    fp = model.vram._measure_affine_trio(4096, "q8_0", "", "fit-estimate",
                                         "unused")
    assert fp is not None
    assert fp.kv_per_token_mib == pytest.approx(100 / 2048)


def test_measure_affine_trio_zero_kv_pooling_arch(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("emb", context_length=262144)

    def fake_fit_params(*, fit_bin="", fit_ctx=0, cache_type="q8_0",
                        parallel=1, llama_args="", **kw):
        return {"model": 1200, "kv": 0.0, "rs": 0.0, "compute": 200}

    model.vram.fit_params = fake_fit_params
    fp = model.vram._measure_affine_trio(262144, "q8_0", "", "fit-estimate",
                                         "unused")
    assert fp is not None
    assert fp.kv_per_token_mib == 0.0
    assert fp.slot_mib == 0.0
    assert fp.model_mib == 1200 and fp.compute_mib == 200
    assert fp.source == "fit-estimate"


def test_measure_affine_trio_zero_kv_with_recurrent_state_is_none(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    model = make_model("hyb", context_length=262144)

    def fake_fit_params(*, fit_bin="", fit_ctx=0, cache_type="q8_0",
                        parallel=1, llama_args="", **kw):
        return {"model": 1200, "kv": 0.0, "rs": 50.0, "compute": 200}

    model.vram.fit_params = fake_fit_params
    assert model.vram._measure_affine_trio(262144, "q8_0", "",
                                           "fit-estimate", "unused") is None


def test_design_context_sub4k_text_warns(make_model, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT
    """A text model with a sub-4k context ceiling is almost certainly a
    mislabeled/corrupt GGUF — one note, not a crash."""
    import logging

    m = make_model("tiny", context_length=2048)
    with caplog.at_level(logging.WARNING):
        assert m.design_context == 2048
        assert m.design_context == 2048  # second read: no repeat
    notes = [r for r in caplog.records if "sub-4k" in r.message]
    assert len(notes) == 1
    # embed/rerank models are legitimate at small contexts: no note
    e = make_model("emb", role="embeddings", context_length=2048)
    with caplog.at_level(logging.WARNING):
        assert e.design_context == 2048
    assert not [r for r in caplog.records if "sub-4k" in r.message
                and "emb" in r.message]




def test_vram_mb_pin_is_authoritative(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    model = make_model("s", backend="whisper-server", vram_mb=1280,
                       context_length=8192)
    # Pinned: the pin IS the sizing — weights, zero KV terms, zero compute.
    assert model.vram.effective_static("unused") == (1280, 0.0, 0.0, 0)


def test_vram_mb_pin_invalid_ignored(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    model = make_model("s", backend="whisper-server", vram_mb="big",
                       context_length=8192)
    quad = model.vram.effective_static("unused")
    # Falls back to file size (dummy bytes -> 0 MB) + whisper compute buffer.
    assert quad[0] == 0 and quad[1] == 0.0 and quad[2] == 0.0
    assert quad[3] == 100  # _WHISPER_COMPUTE_MB


def test_whisper_fixed_compute_is_small(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT
    model = make_model("s", backend="whisper-server", context_length=8192)
    # Measured on Vulkan (nemo-speech): footprint ~= sum of files, so the
    # per-model buffer is small — not the 512 MB sd-server constant.
    quad = model.vram.effective_static("unused")
    assert quad[3] == 100


def test_sidecar_ceiling_binds_in_the_squeeze_branch(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    """The operator's pin must bind whether or not the design context fits.

    SPEC spells out both clamps, and the caller cannot recover it --
    _bounded_ctx passes design_context, which prefers the GGUF header over
    the sidecar.

    both branches, not only the one that fits.
    """
    fm = {"model_mib": 4000, "kv_per_token_mib": 0.10, "slot_mib": 0.0,
          "compute_mib": 500, "source": "llama-server", "cache_type": "q8_0",
          "shape": ""}
    model = make_model("pinned", context_length=32768, **{"derived": fm})

    roomy = model.vram.solve_context(24576, fit_bin="unused", parallel=1,
                               design_ctx=131072)
    assert roomy == 32768

    tight = model.vram.solve_context(16384, fit_bin="unused", parallel=1,
                               design_ctx=131072)
    assert tight <= 32768, f"squeeze ignored the sidecar pin: {tight}"
    assert model.vram.vram_squeezed is True


def test_sidecar_ceiling_is_a_min_not_a_fixed_cap(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_FORMULA
    """The ceiling must only ever lower the ceiling, never impose one.

    Worth asserting explicitly because make_model seeds every sidecar with
    ``context_length: 32768`` -- so a loose pin has to be able to raise the
    served context above that, or "no pin" and "pinned at 32k" look
    identical in the fixtures.

    """
    fm = {"model_mib": 4000, "kv_per_token_mib": 0.10, "slot_mib": 0.0,
          "compute_mib": 500, "source": "llama-server", "cache_type": "q8_0",
          "shape": ""}
    model = make_model("unpinned", context_length=131072, **{"derived": fm})
    ctx = model.vram.solve_context(24576, fit_bin="unused", parallel=1,
                              design_ctx=131072)
    assert ctx == 131072


def test_serve_measurement_mirrors_draft_at_any_parallel(make_model):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    # probe keeps a dflash/dspark draft at every slot count, as emitted.
    model = make_model("m", mtp=True, mtp_spec_type="draft-dspark")
    assert "--spec-type" in model.vram._mtp_measure_flags()


def _corr_params():
    from llama_packer.vram import FitParams
    return FitParams(model_mib=1000, kv_per_token_mib=0.5, slot_mib=100.0,
                     compute_mib=200, source="fit-estimate",
                     cache_type="q8_0", shape="")


def _reset_corr(monkeypatch):
    from llama_packer import vram as vram_mod
    monkeypatch.setattr(vram_mod, "_CORRECTIONS", None)
    vram_mod._CORR_WARNED.clear()
    vram_mod._FLOOR_WARNED.clear()
    return vram_mod


def _write_corrections(rows):
    import json
    from llama_packer import gpu_state
    path = gpu_state.cache_dir() / "serve-corrections.json"
    path.write_text(json.dumps(rows))


def test_fit_params_serve_applies_a_matching_correction(make_model, monkeypatch):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    _reset_corr(monkeypatch)
    model = make_model("m")
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    key = f"{model.arch}|q8_0|{int(model.mtp_baked_in)}"
    _write_corrections({key: {"delta_fixed": 50, "delta_c": -0.1,
                              "delta_d": 20, "shape": ""}})
    got = model.vram._fit_params_serve("unused", "q8_0", "")
    assert got.model_mib == 1000
    assert got.compute_mib == 250
    assert got.kv_per_token_mib == pytest.approx(0.4)
    assert got.slot_mib == pytest.approx(120.0)
    assert got.source == "fit-estimate"


def test_fit_params_serve_ignores_a_legacy_row_without_shape(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
        make_model, monkeypatch, caplog):
    _reset_corr(monkeypatch)
    model = make_model("m")
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    key = f"{model.arch}|q8_0|{int(model.mtp_baked_in)}"
    _write_corrections({key: {"delta_fixed": 10, "delta_c": 0.0,
                              "delta_d": 0.0}})
    with caplog.at_level("WARNING"):
        got = model.vram._fit_params_serve("unused", "q8_0", "")
    assert got.compute_mib == 200
    assert "estimate uncorrected" in caplog.text


def test_fit_params_serve_shape_mismatch_keeps_the_estimate_and_warns(  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
        make_model, monkeypatch, caplog):
    _reset_corr(monkeypatch)
    model = make_model("m")
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    key = f"{model.arch}|q8_0|{int(model.mtp_baked_in)}"
    _write_corrections({key: {"delta_fixed": 50, "delta_c": -0.1,
                              "delta_d": 20, "shape": "other"}})
    with caplog.at_level("WARNING"):
        got = model.vram._fit_params_serve("unused", "q8_0", "")
    assert got.compute_mib == 200
    assert got.kv_per_token_mib == pytest.approx(0.5)
    assert "estimate uncorrected" in caplog.text


def test_fit_params_serve_warns_once_without_a_row(make_model, monkeypatch, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    _reset_corr(monkeypatch)
    model = make_model("m")
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    with caplog.at_level("WARNING"):
        model.vram._fit_params_serve("unused", "q8_0", "")
        model.vram._fit_params_serve("unused", "q8_0", "")
    assert caplog.text.count("estimate uncorrected") == 1


def test_apply_correction_never_touches_weights(caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    from llama_packer.vram import _apply_correction
    got = _apply_correction(_corr_params(), {"delta_fixed": -500}, "m|q8_0|1")
    assert got.compute_mib == 0
    assert got.model_mib == 1000
    small = _corr_params()
    small = small.__class__(model_mib=400, kv_per_token_mib=0.0,
                            slot_mib=0.0, compute_mib=200,
                            source="fit-estimate", cache_type="q8_0", shape="")
    with caplog.at_level("WARNING"):
        got = _apply_correction(small, {"delta_fixed": -1615}, "x|q8_0|0")
        _apply_correction(small, {"delta_fixed": -1615}, "x|q8_0|0")
    assert got.model_mib == 400
    assert got.compute_mib == 0
    assert caplog.text.count("1615") == 1


def test_fit_params_serve_leaves_cpu_and_pooling_quiet(make_model, monkeypatch, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    _reset_corr(monkeypatch)
    model = make_model("c", device="cpu", tasks=["embeddings"])
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    key = f"{model.arch}|q8_0|{int(model.mtp_baked_in)}"
    _write_corrections({key: {"delta_fixed": 50, "delta_c": -0.1,
                              "delta_d": 20}})
    with caplog.at_level("WARNING"):
        got = model.vram._fit_params_serve("unused", "q8_0", "")
    assert got.compute_mib == 200
    assert got.kv_per_token_mib == pytest.approx(0.5)
    assert "estimate uncorrected" not in caplog.text


def test_fit_params_serve_skips_a_pooling_gpu_row(make_model, monkeypatch, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    _reset_corr(monkeypatch)
    model = make_model("p", tasks=["embeddings"])
    monkeypatch.setattr(model.vram, "_measure_affine_trio",
                        lambda *a, **k: _corr_params())
    key = f"{model.arch}|q8_0|{int(model.mtp_baked_in)}"
    _write_corrections({key: {"delta_fixed": 50, "delta_c": -0.1,
                              "delta_d": 20}})
    with caplog.at_level("WARNING"):
        got = model.vram._fit_params_serve("unused", "q8_0", "")
    assert got.compute_mib == 200
    assert got.kv_per_token_mib == pytest.approx(0.5)
    assert got.slot_mib == pytest.approx(100.0)
    assert "estimate uncorrected" not in caplog.text


def test_corrupt_corrections_file_warns_and_loads_empty(monkeypatch, caplog):  # §SPEC_SPECIFICATION_MANAGEMENT_LLAMA_FIT_PARAMS
    from llama_packer import gpu_state
    from llama_packer import vram as vram_mod
    monkeypatch.setattr(vram_mod, "_CORRECTIONS", None)
    (gpu_state.cache_dir() / "serve-corrections.json").write_text("{not json")
    with caplog.at_level("WARNING"):
        assert vram_mod._load_corrections() == {}
    assert "unreadable" in caplog.text
