# AGENTS.md — Model Sidecars

Write one `.md` sidecar per model. `llama-packer` reads them to generate the
llama-swap `config.yaml`; agents read the same fields to choose among models.

## Naming and layout

### Sidecar filename

`{FAMILY}{VERSION}-{SIZE}-{ETC}.md` — e.g. `qwen3-30b-a3b-nail.md`,
`gemma4-12b.md`. Allowed characters: `[A-Za-z0-9._-]`. The stem doubles as the
default `model_id`, so write it the way you want the id to read. It must match
the model file next to it; if the name can't be shared (e.g. HF snapshot
names), point at the file with `model:`.

### Directory layout

A sidecar is YAML frontmatter (between `---` lines) in a `.md` file whose stem
matches the model file next to it. A role owns a directory with `dir:`; the
table below shows the default roles, not a code table.

| Directory | Task | Notes |
|-----------|------|-------|
| `chat/` (`t2t/`) | chat | text-output model |
| `vision/` | chat | + colocated `*mmproj*.gguf` companion |
| `doc/` (`ocr/`) | chat | OCR/extraction |
| `embed/` | embeddings | nested dirs keep the role |
| `rerank/` | rerank | |
| `img/` | image | sd-server; opt-in with a role that has `dir: img` |
| `s2t/` | s2t | whisper.cpp `.bin` (whisper-server) or audio.cpp GGUFs (audio-cpp); opt-in; `.bin` needs an authored sidecar |
| `t2s/` | t2s | audio-cpp; opt-in; sidecar declares `audio_cpp: {family, task}` |
| (any) `<name>.safetensors` | by dir or `tasks:` | vLLM |
| (any) `<name>.md` | — | sidecar for the model file above |

Orphan files under `embed/`/`rerank`/`doc/` are served with built-in defaults
(the role comes from the tree its `dir:` owns, not any stub). Pass `--create-stubs` to
`llama-packer` if you want an empty stub written beside each one to fill in. Whisper `.bin` models are
never stubbed — write the sidecar yourself. Other subdirs (`misc/`, `tmp/`,
`hf_hub/`, … — and `img/`, `s2t/`, `t2s/` when no role owns them) are not
served — give a role that `dir:` (skipped dirs are listed in the run log). A
file directly at the models root belongs to a role only if one owns `.` or the
sidecar sets `role:`; otherwise the run stops. A `.modelignore` at a models
root excludes files/subtrees in place (one glob per line, `#` comments).

### Companions

Companions sit next to their parent (or in the same HF snapshot) and are
referenced by filename from the parent sidecar — they are never main models:

| Companion | Field |
|-----------|-------|
| `*mmproj*.gguf` (vision projection) | `mmproj:` mapping (see below) |
| `*.mtp.gguf` / `*-mtp.gguf` (MTP draft) | `speculative: <file>` |

Set `mtp: true` when MTP heads are baked into the main GGUF (no companion).

`mmproj:` is a mapping, not a bare filename (bare filenames are an error —
a filename alone records no purpose). `file:` locates the companion; every
other key is served only while the companion is served:

```yaml
mmproj:
  file: model-mmproj.gguf
  capabilities: [image]   # what serving this file adds
```

A draft-head projector instead declares its draft purpose:

```yaml
mmproj:
  file: model-mtp.gguf
  mtp: true
  mtp_spec_type: draft-mtp
```

Block keys must be builder-consumed serving keys — `name`, `model`,
`ignore`, `mmproj`, `hf_repo`, `backend`, `engines`, `role` are model-level and rejected
in the block, as are intrinsic properties (`parameters`, `quantization`,
`architecture`, …), which belong in the sidecar.

## Classify before you fill

Before filling, confirm what the file actually is — filenames lie, headers
don't. A diffusion tree (several subdirs: `checkpoints/`, `diffusion_models/`,
`text_encoders/`) holds generative assets; everything else is a text model.
How to check:

| Check | Command / method |
|-------|------------------|
| GGUF architecture | `gguf-dump --metadata <f>.gguf \| grep general.architecture` (or read the header: diffusion archs are `flux*`, `sdxl`, `sd3*`, `wan*`, `chroma`, …; LLM archs declare `<arch>.context_length`) |
| Safetensors kind | Diffusion weights use DiT/UNet tensor blocks (`double_blocks.*`, `input_blocks.*`, VAE); LLMs use `layers.*.self_attn`/`k_proj`/`lm_head` |
| HF model card | Locally cached snapshots carry `README.md` with a YAML frontmatter `pipeline_tag:` (`text-generation` vs `text-to-image`/`text-to-audio`) — offline and authoritative |
| Not cached locally | `hf models info <org/repo>` or search hf.co (online) |

Diffusion/image-generation weights placed under a served text role are excluded
from the config with an error in the pack log — move them to the image tree
(`img/` with a role that has `dir: img` and `backends: [sd-server]`) or set
`ignore: true`. Filenames prove nothing: classify by headers.

## Engines (required)

`engines:` is the sidecar's compatibility claim: the engines that can load
these weights, in preference order. Write bare engine names — `vllm`, never
`vllm-podman`: the transport (host/podman/docker) is the registry's choice,
not a model fact.

| Weights | Engine |
|---|---|
| `.gguf` (chat, vision, doc, embed, rerank) | `llama-server` |
| `.gguf` with an `audio_cpp:` block (s2t/t2s) | `audio-cpp` |
| `.bin` (s2t) | `whisper-server` |
| `.safetensors` or `hf_repo` | `vllm` |
| image task (`img/` or `tasks: [image]`) | `sd-server` |

```yaml
engines: [llama-server]        # one claim
engines: [vllm, llama-server]  # preference order: first that can serve wins
```

Resolution takes the first declared engine that is enabled in
`profiles.yaml backends:`, available (binary/image/runtime present), can load
the file format, and serves the task's endpoint. When none can, the model is
skipped and the log names each engine with its reason. A sidecar must declare
`engines:`; only an orphan model (no sidecar) is inferred from its file
format.

## Sidecar format

Frontmatter must start with `---` on line 1 and end with `---`. Only `model_id`
is validated; every other key is optional — a sidecar with no `name:` still
serves (identity falls back to the stem). For an HF-cache GGUF: `parameters`
from the size in the filename (`31B`), `quantization` is the exact suffix after
the last `-` (`...i1-Q4_K_M.gguf` → `Q4_K_M`), `context_length` is the GGUF
header value (`262144` for gemma4 — matches `ls` filename and `README.md`),
`model:` is the snapshot filename (or a `Subdir/file` relative path when the
file sits in a snapshot subdirectory), `hf_repo:`/`hf_url:` is the repo id.

```yaml
---
# --- identity ---
name: "Model Name"           # display label — keep ≤30 chars, no quant suffix; opencode shows model_id, not this
model_id: qwen3-30b-a3b-nail # optional — canonical id for logs/tools/swap; defaults to the file stem; MUST be unique
parameters: 12B              # "12B" or MoE "26B-A4B" (total-active); from filename
quantization: Q4_K_M         # exact suffix from snapshot filename: Q4_K_M, Q6_K, IQ1_S …
context_length: 262144       # architectural max (from GGUF header; gemma4 = 262144)
description: "one-line summary."
# --- file & huggingface ---
model: model.gguf            # snapshot filename (or Subdir/file path) when the file lives in the HF cache (with hf_repo:)
hf_repo: org/model           # HF cache repo id — required with model: for cache files
hf_url: https://huggingface.co/org/model  # alternative to hf_repo; keep on one line
# mmproj:                       # only if the snapshot actually contains *mmproj*.gguf
#   file: model-mmproj.gguf
#   capabilities: [image]       # + image_max_tokens etc. while served
# speculative: model.mtp.gguf  # only if the snapshot actually contains *mtp*.gguf
# mtp: true                  # only when MTP heads are baked into the main GGUF
# --- serving ---
tasks: [chat]                # claims from profiles.yaml tasks: — e.g. chat, coding, qa, aux, describe, embeddings, rerank, image, s2t, t2s
engines: [llama-server]      # REQUIRED: engines that can load these weights, in preference order
#                            #   llama-server | vllm | sd-server | whisper-server | audio-cpp
#                            #   bare engine names — the transport is the registry's choice
# cli_args: "--vae ae.safetensors --lora my.safetensors"  # extra backend flags (unstructured)
# vram_mb: 1280              # fixed-overhead backends (s2t/image/t2s): pin total process VRAM
# audio_cpp:                 # role t2s/s2t only (audio.cpp engine)
#   family: kokoro_tts       # required: audio.cpp family (resolves package specs)
#                            # verified: kokoro_tts, chatterbox (clon only), chatterbox_turbo, qwen3_tts/asr, pocket_tts, parakeet_tdt, nemotron_asr
#   task: tts                # default per family (kokoro_tts→tts, chatterbox→clon, chatterbox_turbo→tts, *asr→asr); else role default (t2s→tts, s2t→asr)
#   options: {temperature: 0.8, top_p: 0.8}   # family request options → default_request_options
#   load_options: {language: english}         # load-time options (pocket_tts language)
#   voice: af_heart          # preset name / voice_dir wav / model-native voice id → default_voice_preset
#   voice_ref: voices/jk.wav # path or {type: base64, data} — wins over voice (clone reference)
#   reference_text: transcript                 # only with voice_ref
#   backend: cpu             # per-model backend pin (cuda|vulkan|cpu|metal|hip; wins over CLI/profiles/auto)
# image_min_tokens: 1024     # image input: min image tokens/image (dynamic-res archs, e.g. Qwen-VL; needs mmproj)
# image_max_tokens: 4096     # image input: cap image tokens/image (bounds KV cost; unset = model default, can be huge)
# --- agent metadata (optional; passed through) ---
capabilities: [image, video, tools, reasoning, audio, speech]  # image=image input, video=video input (and output for omni/video-arch), audio=input, speech=output; image role → in:[text,image] out:[image] or out:[video] if video
freethought: 0.7             # 0.0 = refuses; 1.0 = reasons about anything
license: apache-2.0
base_model: gemma-4-31b-it   # the specific original model a finetune derives from — Dirk → qwen3.8-27b; official releases name themselves. Finetunes share most parameters with their base model and mmproj are usually compatible. A slug, not a repo path
family: gemma4               # architectural generation (see Family registry below) — optional, open field, not validated by llama-packer
architecture: gemma-4        # backend architecture class; informs compatibility (e.g. qwen3, qwen3-vl, flux, sdxl, wan, hunyuan-video, h3, mochi, omni)
finetune: instruct
type: instruct               # descriptive label; type: embedding|rerank|image hints role
mtp_accuracy: 0.9            # MTP draft acceptance; feeds throughput estimate
strengths: ["bash tool calling"]
weaknesses: ["slow on 32GB"]
# --- reasoning (chat + reasoning capability only) ---
# reasoning-format: deepseek  # none | deepseek | deepseek-legacy | auto
# reasoning-preserve: true    # keep thinking trace in history
# --- sampling / precision (usually via profiles.yaml, not here) ---
# cache_type: q8_0
# parallel: 1
# batch: 2048                # per-model batch depth (sidecar > profile > fleet > role default)
# ubatch: 512                # micro-batch; stamps the VRAM measurement shape, so changing it re-measures
# default_mode: instruct
# modes: { instruct: {temperature: 0.6, pres_pen: 1.5} }  # layered over the
#   # same-named profile: unspecified keys inherit, so state only the delta
---
```

Sampling parameters (`temperature`, `min_p`, `top_p`, `top_k`, `pres_pen`) and
most precision/serving knobs are **fleet-level** — set them in `profiles.yaml`
defaults/profiles or a directory `models.yaml`, not per-sidecar. The sidecar is
for identity, file resolution, and what the model *is*; the fleet config is for
how it *behaves*.

One merge rule everywhere: at each layer (defaults → profiles → sidecar →
rules → companion block) dicts merge per key, lists union-append, `None`
deletes a key outright. So a `modes:` entry or rule states only its delta —
`{temperature: 0.6}` keeps the profile's other params. To drop inherited list
items use `-item`; to drop a key use `None` (`top_p: None`). `"base * N"` on
a sampling key scales the value from the layer below
(`temperature: "base * 0.8"`).

Sidecars add capabilities, never remove them — nothing strips what a model
is. If a capability needs the companion file, it goes in the `mmproj:` block
(served exactly while the file is served), not in a `-item` removal. Fleet
`defaults:` setting intrinsic keys (`capabilities`, `parameters`,
`quantization`, `architecture`, …) warns: intrinsics belong in sidecars.

Do not invent keys. `template:` is invalid (use fleet-level `chat_template:`).
`engines:` is the compatibility claim (see Engines above); `backend:` is not a
sidecar key. `mmproj:` is a mapping
(see Companions), not a capability: declare
`capabilities: [image]` (or `[image, video]`) inside the block so the purpose
is served exactly where the file is served. `vision` is not a
capability — use `image`/`video`. Unknown keys pass through as `metadata` but
log a warning.

## Family

Optional open field — not validated by llama-packer. Tracks architectural
generation, not brand: third-party builds take their architecture's family
(Ornith 1.5, MiniCPM-V 4.6 → `qwen3.5`). Used for override conditions,
client-side browsing, and compatibility grouping (mmproj sharing, fit-matrix
substitution, per-generation defaults).

Standard names (extend as needed): `gemma3`, `gemma4`, `qwen3` (incl. Qwen3-VL),
`qwen3.5` (Qwen3.5/3.6/3.8 — DeltaNet hybrid attention; the 180B offload
variant gets its own name), `glm4`, `laguna2`, `muse-glimmer`, `lfm2`.

Convention: brand + major version; minor only when it changed the architecture
(`qwen3.5`). Skip rather than guess if the architecture is unknown.

## IDs and uniqueness

* `model_id` (or `id`) is the identifier shown in logs, `llama-swap`
  `/v1/models`, and the model picker. Allowed characters: `[A-Za-z0-9._-]`.
  When omitted it defaults to the file stem.
* It must be **unique** fleet-wide — a stem that collides with an explicit
  `model_id` fails the build. Keep it short: `{FAMILY}{VERSION}-{SIZE}-{UNIQUE}`,
  e.g. `qwen3-30b-nail`, `gemma4-12b`, `ornith-15-9b`, `glm47-flash`.
* **No quantization** in the id (`Q4_K_M`, `Q8_0`, `IQ4_K_XS`, `FP8`, `E4M3`,
  `BF16`, …) — it is already in `quantization:`.
* `name:` is an optional display label (≤30 chars); it never affects the id.
  Prefer a pretty variant of `model_id` (`GLM-4.7 Flash` for `glm47-flash`).
* Keep the whole id inside the picker budget: `model_id` is only the base;
  `.task.flags` and `:mode` append. Keep the base ≤ 24 characters so the whole
  string fits ~32. Task `short:` and `id_tokens` live in `profiles.yaml`; the
  full name goes in `name:`.

## Tasks and directories

`tasks:` claims the work this model is for, from the catalogue declared in
`profiles.yaml tasks:`. The ids are a closed catalog: an id the catalogue does
not declare is warned about and ignored, so a claim only counts when the
operator declared that id. Capability ids are inferred from the directory
(table above); `type:` is descriptive metadata and chooses no role. Chat
endpoint ids are never inferred and must be claimed explicitly.

Choosing them:

- Claim the work you actually route to this model, not everything it could do.
  Each satisfiable claim emits its own entry, so an unused claim is an extra
  serving shape clients can pick and nobody calls.
- Chat-endpoint ids (`chat`, `coding`, `qa`, `aux`, `describe`, …) carry the
  demand: `min_context`, `min_parallel`, `require`/`keep`/`sacrifice`, and an
  optional `parallel_power`. A claim is honoured only when the model meets it
  — `require: [vision]` on `describe` means a text-only model cannot claim it
  — and a model that misses every claim still gets a bare fallback entry.
- Capability ids (`embeddings`, `rerank`, `image`, `s2t`, `t2s`) select the
  endpoint and role. They are sized by the role, so they carry no floors.
- `tasks:` is not `capabilities:`. `capabilities: [image]` says the model
  accepts image input; `tasks: [describe]` says this is the model image
  description is routed to. A vision model nobody asks to caption should not
  claim `describe`.
- Examples: a coding model that also answers chat → `tasks: [coding, chat]`;
  the vision model for captioning → `tasks: [describe]`; an embedder →
  `[embeddings]`, never `[chat]`.
- `usage:` is not a sidecar key. `role:` is valid and overrides the role that
  owns the model's directory.

`image`/`s2t`/`t2s` engines are opt-in via profiles.yaml (a role with the
matching `dir:` + `backends:`). Floors (`min_context`, `min_parallel`,
`require`, `keep`, `sacrifice`) and `parallel_power` are in the
`profiles.yaml` task declaration, not in the sidecar. See the `llama-packer`
project's `SPEC.md` for the full map.

## HuggingFace resolution

For a hub-cached model, set `model:` to the exact snapshot filename (get it
with `ls <snapshot>/`) — or a `Subdir/file` relative path when the file sits
in a snapshot subdirectory — and `hf_repo: org/repo` (or `hf_url:`). No
symlink is needed. If the sidecar can't share the model's stem, `model:` is
how you point at a differently-named file. A bare basename matching files at
several depths warns and fails; disambiguate with the relative path.

## File refs

Every key that names a file (`model:`, `mmproj.file:`, `speculative:`,
`chat_template:`, `loras:` entries) takes a string or a mapping.
`{file: foo.bar}` ≡ bare string `foo.bar`; `{hf_repo: org/repo, file:
foo.bar}` names a hub file and tracks `refs/main` across `hf download`
(no pinned copy); `hf_repo:` falls back to the sidecar's own when omitted.
`hub:org/repo:file` works everywhere too. Optional `pick:` disambiguates:
`newest`/`oldest` pick the snapshot revision, `top` keeps only snapshot-root
files (e.g. a template repo's root file vs its `archive/` copies). Ambiguity
fails loud. Example (directory `models.yaml`):

```yaml
chat_template: {hf_repo: peculiar-ragdoll/Qwen-Sharp-Chat-Templates,
                file: chat_template.jinja, pick: top}
```

## Fleet-level overrides

Per-directory and global overrides — `chat_template`, `chat_template_kwargs`,
`context_length`, and sampling params are in a directory `models.yaml` and
`profiles.yaml`, not in the sidecar. See the project `SPEC.md`.

## Other fields

| Key | Meaning |
|-----|---------|
| `model: <file>` | Model file when stem differs; with `hf_repo:` it names the snapshot file (or a `Subdir/file` relative path) |
| `loras: [...]` | LoRA adapter files (any file-ref form, like `chat_template:`); appended to override rules' lists |
| `vllm_image: <img>` | Per-model vLLM container image override (vLLM backends only) |
| `mmproj: {file: …}` | Companion block: `file:` locates the projector/draft file; other keys form a conditional overlay served only while the file is served (see Companions) |
| `device: N` / `device: cpu` | Pin to GPU N, or run entirely from host RAM (`device: cpu`: charged to the host-RAM pool, refused when the measured quad will not fit — see the host-pool section of the design doc); a GPU `device: N` emits the vendor env pin |
| `concurrency: N` | Per-model concurrency limit |
| `allow_profiles: [...]` | Restrict which sampling profiles apply (list, regex, or false) |
| `reasoning-format` / `reasoning-preserve` | Chat + reasoning only (see above) |
| `cache_type` / `parallel` | KV-cache precision / parallel slots (chat); fixed-overhead roles (image/s2t/t2s) use a fixed budget — `vram_mb` overrides. Declaring `parallel:` opts out of auto-parallel for this model |
| `min_context` | Smallest context (tokens) at which this model still does useful agentic work (multi-step tool loops, not single replies). Rule of thumb: tool callers 131072, others half the max context. Floor of the auto-parallel search; a pinned `context_length` overrides it |
| `vram_mb` | Fixed-overhead backends (s2t/image/t2s): pin total process VRAM (e.g. measured via nvidia-smi); wins over the file-size + buffer estimate |
| `mtp_spec_type` / `mtp_draft_n_max` / `mtp_draft_p_min` | Override MTP spec type / max draft tokens / min draft acceptance probability (defaults `draft-mtp` / 2 / 0.75) |
| `image_min_tokens` / `image_max_tokens` | Image input (mmproj) only, dynamic-resolution archs (Qwen-VL family): floor/cap on image tokens per image, emitted as `--image-min-tokens`/`--image-max-tokens`. Qwen math: 1 token ≈ 28×28 px (2.5-VL) / 32×32 px (3-VL); 1024 tokens ≈ 1 MP — good floor for art/artifact critique. Gemma/SigLIP is fixed ~256 tokens/image: keys are ignored there (warned). The cap also floors the solved context (parallel × max tokens must fit `-c`) |
| `speculative_config: {...}` | vLLM `--speculative-config` JSON verbatim |
| `vllm_quantization` | vLLM `--quantization` *method* (e.g. `modelopt_mixed`) — not the metadata `quantization` field; absent = vLLM auto-detects from the checkpoint |
| `moe_backend` | vLLM `--moe-backend` (e.g. `marlin`) |
| `mamba: {...}` | Hybrid/Mamba recipe (see below) |
| `tool_call_parser` | vLLM `--enable-auto-tool-choice --tool-call-parser <p>` (chat role) |
| `reasoning_parser` | vLLM `--reasoning-parser <p>` (chat role) — distinct from llama.cpp's `reasoning-format` |
| `ignore: true` | Skip this model entirely |
| `derived:` | Auto-written by llama-packer — see the rules below (VRAM constants + `file:` header intrinsics) |

**The `derived:` block (llama-packer's calculation cache):**

1. **It is auto-generated.** llama-packer writes it from its own
   measurements; nothing in it is operator input. Never hand-edit it —
   a wrong value here silently mis-sizes the model everywhere. To
   discard it, delete the block (or run the project's `extras/clear-measured`) and
   let llama-packer re-derive it.
2. **It carries model requirements llama-packer calculated** — the
   affine VRAM constants today (`model_mib`, `kv_per_token_mib`,
   `slot_mib`, `compute_mib`, `source`, `cache_type`, `ts`) plus the
   weight-file intrinsics under `file:`; other discoverable constants
   may join later. Sidecars stay the place for *human* declarations
   only.
3. **The `ts:` stamp** dates the last evaluation; `source:` names the
   measurement tier (`fit-estimate` = calibrated fast path,
   `llama-server` = serve truth, `safetensors-estimate`/`vllm-estimate`
   = analytic).

### vLLM recipe example

Only for models served by the `vllm`/`vllm-docker` backends; every key is
opt-in and emitted verbatim (absent = vLLM's own auto-detection):

```yaml
# vllm_quantization: modelopt_mixed   # --quantization (NVFP4 mixed checkpoints)
# moe_backend: marlin                 # --moe-backend
# tool_call_parser: qwen3_coder       # + --enable-auto-tool-choice
# reasoning_parser: nemotron_v3       # --reasoning-parser
# mamba:                              # hybrid / Mamba models:
#   backend: flashinfer               #   --mamba-backend
#   ssm_cache_dtype: float16          #   --mamba-ssm-cache-dtype
#   stochastic_rounding: true         #   --enable-mamba-cache-stochastic-rounding
#   philox_rounds: 5                  #   --mamba-cache-philox-rounds
#   cache_mode: align                 #   --mamba-cache-mode
```

See the `llama-packer` project's `SPEC.md` for the complete schema.
