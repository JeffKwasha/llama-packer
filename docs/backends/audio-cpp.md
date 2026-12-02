# Backend: audio-cpp

Text-to-speech (`t2s`) and speech-to-text (`s2t`) via the native ggml
[audio.cpp](https://github.com/0xShug0/audio.cpp) engine (`audiocpp_server`).

- **Engine:** audio.cpp · **Transports:** host (`audio-cpp`); a container transport is future/optional.
- **Endpoints:** `openai.audio.transcriptions`, `openai.audio.speech`.
- **Formats:** `.gguf`, `.safetensors`, `hf_repo`.
- **Proxied:** yes — `proxy` + `checkEndpoint: /health`.
- **Binary:** `--audio-cpp-server` > `profiles.yaml audio_cpp.bin` >
  `$AUDIOCPP_BIN_DIR` > the run directory > `audiocpp_server` on `PATH`.

audio.cpp is a pure-C++ ggml engine for audio models — TTS, ASR, VAD, voice
conversion, music, separation — spanning 80+ families / 120+ variants
(0.8.0, verified 2026-09-16). It
**replaces `kokoro-podman`** (its native `kokoro_tts` family supersedes the
containerized Kokoro-FastAPI backend).

## Roles: Roles

audio.cpp `task` values map onto llama-packer roles:

| audio.cpp tasks | role | `capabilities.in` → `out` |
|---|---|---|
| `tts`, `clon`, `music`, `sfx`, `dialogue`, `edit`, `design`, `ctrl` | `t2s` | text → audio |
| `asr` | `s2t` | audio → text |
| `vad`, `align`, `diar` | `s2t` | audio → text (metadata) |
| `vc`, `s2s` | `vc` (later) | audio → audio |
| `sep` | (later) | audio → audio × tracks |

Shipped now: `t2s` + `s2t` (the default roles). Role labels are
operator data, so another label is free; a new audio behaviour is a contract
change, not a schema change.

## Sidecar: Sidecar

```yaml
tasks: [t2s]                   # or [s2t]
audio_cpp:
  family: kokoro_tts           # required — audio.cpp resolves package specs by family
  task: tts                    # default per family (see below), else by role
  options: { guidance_scale: 0.5, temperature: 0.8, top_p: 0.8 }   # → default_request_options
  load_options: { language: english }        # load-time (e.g. pocket_tts language)
  session_options: { language: english }     # session-time pass-through
  voice: af_heart              # preset name / voice_dir wav / model-native voice id
  voice_ref: voices/jk.wav     # path or {type: base64, data} — wins over `voice`
  reference_text: transcript   # only with voice_ref (clone reference transcript)
  voice_presets: {narrator: {voice_id: alba}}
  model_spec_override: /specs  # tensor-only/legacy GGUFs (standalone GGUFs need nothing)
  backend: cpu                 # per-model pin (wins over CLI/profiles/auto)
  device: 0
  threads: 4
vram_mb: 4096                  # fixed-overhead pin (existing key)
```

`voice`/`voice_ref` map onto upstream `default_voice_preset`:
`voice_ref` (path or `{type: base64, data}`) emits the object form (with
`reference_text`); `voice` emits the string form (upstream resolves a
configured preset name, a `voice_dir` wav basename, or the model-native
cached voice id). `voice_ref` wins, matching upstream precedence.

Default `task` per verified family: `kokoro_tts→tts`, `chatterbox→clon`
(base chatterbox is clone-only — no zero-shot `tts`; use
`chatterbox_turbo→tts`), `qwen3_tts→tts`, `pocket_tts→tts`,
`qwen3_asr→asr`, `parakeet_tdt→asr`, `nemotron_asr→asr`; unknown families
fall back to the role default (`t2s→tts`, `s2t→asr`) with a warning.

## profiles.yaml: profiles.yaml

```yaml
audio_cpp:
  bin: audiocpp_server         # or absolute path
  backend: auto                # auto | cuda | vulkan | cpu | metal | hip (rocm alias); auto: NVIDIA→cuda, AMD→vulkan, else cpu
  device: 0
  tmpdir: /tmp/audiocpp-llama-swap   # optional: shields /tmp/audiocpp-gguf extraction cache from other-uid wedges (emitted as TMPDIR=… in the entry env)
  # applied to every emitted server.json:
  # max_loaded_models, idle_unload_ms, busy_timeout_ms, min_free_memory_mb, voice_dir (absolutized), model_spec_override
```

Precedence for the backend: sidecar `audio_cpp.backend` > `--audio-cpp-backend`
CLI > profiles.yaml `audio_cpp.backend` > vendor auto > cpu. The packer probes
the binary's compiled backends once (`--list-devices`) and warns when an
emitted backend is missing from the probe (the ubuntu-x64 prebuilt reports
`cpu,vulkan` only; `cuda`/`hip` need a matching build).

## entry: Emitted entry

One `audiocpp_server` process per sidecar (1:1) — llama-packer's
"one entry = one process with a fixed command line" invariant; switching
models reloads audio.cpp completely (accepted). The `cmd:` is a `sh -c`
heredoc that writes a `server.json` (the port is llama-swap's `${PORT}`) and
execs the binary:

```yaml
"kokoro-82m":
  capabilities: { in: [text], out: [audio] }
  checkEndpoint: /health
  cmd: |
    sh -c 'mkdir -p /tmp/llama-swap && cat > /tmp/llama-swap/audiocpp-kokoro-${PORT}.json <<JSON
    {"host":"127.0.0.1","port":${PORT},"backend":"vulkan","lazy_load":true,"device":0,"threads":4,
     "models":[{"id":"kokoro-82m","family":"kokoro_tts","path":"…","task":"tts","mode":"offline"}]}
    JSON
    exec /opt/audiocpp_server --config /tmp/llama-swap/audiocpp-kokoro-${PORT}.json'
  proxy: "http://127.0.0.1:${PORT}"
```

`lazy_load: true` is always emitted: the model id registers at server start
and the framework load happens on the first request, matching llama-swap's
load-on-swap semantics. `voice_dir` from profiles.yaml is absolutized
(upstream resolves relative paths against the config file's directory,
`/tmp/llama-swap/`). A profiles.yaml `audio_cpp.tmpdir` is emitted as
`exec env TMPDIR=…` to shield the engine's sidecar-extraction cache
(`/tmp/audiocpp-gguf`) from other-uid ownership wedges on shared boxes.

The heredoc newlines are load-bearing: the writer emits multi-line `cmd`
values as YAML literal blocks (`|`), never folded, so the round-trip is
exact. The per-port `server.json` is rewritten on every model load under
`/tmp/llama-swap/` (flat; `mkdir -p` in the `cmd` creates it).

Standalone GGUFs (the `audio-cpp/audio.cpp-gguf` packages) embed the package
spec and every required sidecar, so no companion layout is needed;
tensor-only/legacy GGUFs are handled with `model_spec_override`. HF snapshot
GGUFs must be **hard links**, not symlinks into extensionless blobs — the
engine resolves the path and rejects extensionless targets with
`unsupported tensor source format` (use `extras/hardlink-audio.py`).

## Classification: Classification

Two layers keep audio GGUFs off the chat path and whisper models out of
audio.cpp:

1. **Directory authority** — audio models are under the directories their
   roles own (`t2s/`, `s2t/`, …; the default roles own them, and `backends:`
   enables the engine). A `.gguf` in `chat/` is never an audio model.
2. **Role + formats** — audio.cpp serves only `t2s`/`s2t` for
   `.gguf`/`.safetensors`/`hf_repo`, so llama.cpp's `.gguf` chat selection
   cannot claim them. whisper `.bin` models are not in its formats, so they
   stay on [`whisper-server`](whisper-server.md).

## VRAM: VRAM

Fixed overhead: `model_mib = file size + buffer`, `compute_mib` a
family-dependent constant (`_AUDIO_CPP_COMPUTE_MB`, default 1024 MB), so
`vram_mb = model_mib + compute_mib`. The range spans ~200 MB (pocket_tts) to
~19 GB (7B F32). Sidecar `vram_mb:` pins the exact figure.

## Matrix: Matrix

Declare audio as co-load sets ([`matrix:`](../../profiles.yaml.example)):

```yaml
matrix:
  sets:
    voice: "t2s & s2t"
  sets:
    rag:   "chat & embeddings & rerank"
    voice: "chat & s2t"
    talk:  "chat & t2s"
```

A set names roles (or literal entry ids); the chat solve reserves the most
expensive model each named role can contribute. `tts` and `stt` are separate
sets because switching between them forces a reload. A task
with `device: cpu` (the audio-cpp default here) places its models on the host,
so they cost RAM rather than VRAM.

## install: Build / install

**llama-packer does not build audio.cpp** — but `extras/update.py audio`
downloads the official prebuilt binary, so obtaining one is a command rather
than a build. Point the backend at whichever you end up with; resolution is
`--audio-cpp-server` > `profiles.yaml audio_cpp.bin` >
`$AUDIOCPP_BIN_DIR` > the run directory > `audiocpp_server` on `PATH`.

```sh
./extras/update.py audio                          # -> ./audiocpp_server
./extras/update.py audio --audio-cpp-version v0.9.2
```

It is **opt-in** because upstream publishes no `checksums.txt`: the install
prints an unverified warning rather than pretending to a sha256 check it
cannot do. The asset naming follows llama.cpp's
(`audio-v0.9.2-bin-ubuntu-x64-vulkan-portable.tar.gz`), and there is **no
ROCm/HIP build** — the AMD path is the Vulkan one, which is what this box runs.

**Install the `-portable` build, and treat it as a bundle.** Two measured
facts, both from this host:

- The plain `ubuntu-x64-vulkan` build of v0.9.2 answers `/health` and then
  dies with **SIGILL on the first synthesis request**. The `-vulkan-portable`
  build of the same tag returns a valid 24 kHz WAV. The portable builds
  target a baseline instruction set, so they cannot be what dies there.
  `update.py` therefore selects `-portable`; an earlier version of it
  deliberately excluded that variant, which is how a hand-copied portable
  build ended up serving while the updater installed the crashing one.
- The portable tarball's `audiocpp_server` loads `libggml-vulkan.so` and the
  CPU backend variants **from its own directory** (`libggml-cpu-haswell.so`
  et al), so the whole directory is installed beside the versioned name and
  the stable `audiocpp_server` symlink points *into* it. Copying out the
  binary alone yields a server that starts and cannot find a backend. The
  release tarball also carries a source tree, which is not installed.

**Backend on this fleet: `cpu`, not `vulkan`.** Under the service namespace
audio.cpp's Vulkan backend enumerates zero devices —

```
Vulkan backend requested but registry 'Vulkan' has no device 0
(available: CPU:0 "CPU" [CPU])
```

— while llama.cpp offloads normally from the same account, the same `/dev`
and the same unit (verified: `/sys/class/drm/card1/.../mem_info_vram_used`
shows a loaded model), so it is audio.cpp's device enumeration rather than
a permission problem. Measured CPU cost: parakeet ASR RTF 0.076, kokoro
synthesis comfortably under real time. To settle it properly, watch
`journalctl -u llama-swap -f` (as a user in `systemd-journal`) while making a
TTS request and compare audio.cpp's device-init line with llama-server's
`ggml_vulkan: Found N Vulkan devices`.

- **Source build (operator-managed):** upstream `docs/build/linux.md` — GCC 13+,
  CMake; `-DENGINE_ENABLE_CUDA=ON` (NVIDIA), `-DENGINE_ENABLE_VULKAN=ON`
  (portable AMD path), `-DENGINE_ENABLE_HIP=ON` (ROCm, mutually exclusive
  with CUDA), CPU always on. On GB10, pin `CUDAToolkit_ROOT` +
  `CMAKE_CUDA_COMPILER` to avoid a mixed-toolkit build.
- **Prebuilt:** `./extras/update.py audio` (the `-portable` bundle above), or
  the llama-swap unified image (`unified-cuda13`, `unified-cuda`,
  `unified-vulkan`) which bundles it; official ubuntu-x64 packages ship
  CPU+Vulkan.

A container transport (podman/docker) may be added later; it is not part of the
current host-only support.

## whisper.cpp: vs whisper.cpp

audio.cpp and whisper.cpp overlap in **task** (`s2t`, OpenAI transcriptions,
ggml, proxyable) but not in **models**: audio.cpp has no whisper family and
cannot load GGML `.bin`. whisper is transcribe-only; audio.cpp adds voice
generation (TTS, zero-shot cloning, voice conversion, speech-to-speech)
whisper fundamentally cannot provide. Keep `whisper-server` for whisper
maturity; use `audio-cpp` for breadth or a unified TTS+ASR service.

## sources: History / sources

The research brief this landed from is preserved in git history: upstream
`app/server/README.md`, `docs/gguf.md`, `docs/build/linux.md`, and the working
config in llama-swap issue #36 (`@dkruyt`, 2026-07-03).

**2026-09-16 rework (0.8.0):** all emitted-key claims verified against the
0.8.0 server README + current binary (AMD R9700 / RADV Vulkan): `hip`/`rocm`
backend, `lazy_load`, `default_voice_preset`/`voice_presets`,
`load_options`/`session_options`, `model_spec_override`, embedded package
specs in standalone GGUFs, symlinked-blob rejection. Verified on hardware:
kokoro `tts`, chatterbox_turbo `tts`, chatterbox `clon`, parakeet_tdt `asr`,
nemotron_asr `asr`.
