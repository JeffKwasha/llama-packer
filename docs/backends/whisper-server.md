# Backend: whisper-server

Speech-to-text via whisper.cpp's `examples/server` (the long-lived analog of
`llama-server`; `whisper-cli` is one-shot and cannot be proxied).

- **Engine:** whisper.cpp · **Transports:** host (`whisper-server`).
- **Endpoints:** `openai.audio.transcriptions`.
- **Formats:** `.bin` (GGML). There is no header fingerprint for GGML, so the
  directory is authoritative.
- **Proxied:** yes — `proxy` + `checkEndpoint: "/"`.
- **Binary:** `--whisper-server` > `profiles.yaml whisper.bin` >
  `$WHISPER_BIN_DIR` > the run directory > `whisper-server` on `PATH`.
- **Opt-in:** enable `whisper-server` in `backends:`; the default `s2t`
  role owns `s2t/` (`s2t: {dir: s2t}`). Each model needs an authored
  same-stem sidecar (e.g. `ggml-large-v3.md` beside `ggml-large-v3.bin`). Exposes OpenAI-compatible
  `POST /v1/audio/transcriptions`.

## install: Build / install

llama-packer does not build whisper.cpp, but `extras/update.py whisper`
downloads the official prebuilt server:

```sh
./extras/update.py whisper                       # -> ./whisper-server
./extras/update.py whisper --whisper-version b5454
```

Two things about that are not obvious from the release page:

- **Binaries are on the `bNNNN` tags, not the `v1.9.x` ones.** Each release
  publishes both, and only the build tag carries assets, so "latest" is the
  wrong answer. The updater scans for a tag matching `^b[0-9]+$` that has an
  asset for this arch.
- **The tarball is a bundle, not a single file.** The prebuilt server is
  linked against ~40 sibling `.so` files and locates them through
  `RUNPATH=$ORIGIN`, so copying out the binary alone yields one that dies
  with `libwhisper.so.1: cannot open shared object file`. The updater
  installs the whole directory as `whisper-server-<tag>/` and symlinks
  `whisper-server` into it.

As with audio.cpp, upstream publishes no `checksums.txt`, so the install is
**unverified** — opt-in for that reason, and the warning is printed rather
than swallowed.

## shape: Command shape

```
<whisper_bin> --host 0.0.0.0 --port ${PORT} --model <file.bin> --parallel <N>
  [--language en ...]        # whisper.args; per-model cli_args wins per flag
```

`parallel` maps to concurrent transcription workers.

## profiles.yaml: profiles.yaml

- `whisper: {bin, args}` — `args` are fleet-wide flags (e.g. `--flash-attn on`).

## VRAM: VRAM

Fixed overhead — weights + `_WHISPER_COMPUTE_MB` — excluded from the shared
chat matrix. Sidecar `vram_mb:` pin overrides the estimate.

## audio-cpp: Relationship to audio-cpp

[`audio-cpp`](audio-cpp.md) is an ASR engine too, but **model overlap is zero**:
audio.cpp has no whisper family and only loads its own `audiocpp.model_spec`
packages, so GGML `.bin` whisper models cannot run on it. `whisper-server`
stays for whisper maturity (multilingual parity, word timing, remsky-era
workflows); use `audio-cpp` for family breadth (`qwen3_asr`, `nemotron_asr`,
`voxtral_realtime`, …) or a unified TTS+ASR service.

## also: See also

- [`SPEC.md` → Audio Backend (whisper-server)](../../SPEC.md#audio-backend-whisper-server)
- [Backend: audio-cpp](audio-cpp.md)
