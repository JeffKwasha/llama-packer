# Backend: sd-server

Image (and video) generation via stable-diffusion.cpp's `sd-server`.

- **Engine:** stable-diffusion.cpp · **Transports:** host (`sd-server`).
- **Endpoints:** `openai.images.generations`.
- **Formats:** `.gguf`, `.safetensors`, `hf_repo`.
- **Proxied:** yes — `proxy` + `checkEndpoint: "/"`.
- **Binary:** `--sd-server` > `profiles.yaml sd.bin` > `$SD_BIN_DIR` >
  the run directory > `sd-server` on `PATH`.
- **Opt-in:** enable `sd-server` in `backends:`; the default `image` role
  owns `img/` (`image: {dir: img}`), and a role that does not own it leaves
  the tree unserved.

## install: Build / install

llama-packer does not build stable-diffusion.cpp, but `extras/update.py sd`
downloads the official prebuilt server:

```sh
./extras/update.py sd                   # -> ./sd-server
./extras/update.py sd rocm              # native ROCm build (285 MB vs 37 MB)
./extras/update.py sd --sd-version master-968-8cd731e
```

Upstream versions as `master-<build>-<sha>` rather than semver, ships **zip**
archives rather than tarballs, spells the architecture `x86_64`, and publishes no
`checksums.txt` — so the install is unverified and says so. The archive is a
**bundle**: `sd-server` carries `RUNPATH=$ORIGIN` and needs ~35 sibling `.so`
files, which the updater installs alongside it.

Both Linux builds exist for x86_64: `vulkan` (the default here, portable and
small) and `rocm` (larger, but native on AMD).

## shape: Command shape

```
<sd_bin> --listen-port ${PORT} --listen-ip 0.0.0.0 --diffusion-model <ref>
  [--diffusion-fa ...]        # sd.args; per-model cli_args wins per flag
```

## profiles.yaml: profiles.yaml

- `sd: {bin, args}` — `args` are fleet-wide flags (e.g. `--diffusion-fa`).

## VRAM: VRAM

Fixed overhead — weights + a small runtime buffer (`_SD_COMPUTE_MB`) — and
**excluded from the shared chat matrix**: a 40 GB diffusion model must not
collapse the chat budget. The sidecar `vram_mb:` pin overrides the estimate.

## also: See also

- [`SPEC.md` → Image Backend (sd-server)](../../SPEC.md#image-backend-sd-server)
- [docs/plans/comfyui-sd.md](../plans/comfyui-sd.md)
