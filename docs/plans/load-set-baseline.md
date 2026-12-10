# Load-set baseline: per-program VRAM history for the reserve

Status: design only. No code changes. Supersedes nothing; it builds on the
current reserve (`other_use_mib + margin_mib`) without changing it until a
later implementation round.

## problem

The VRAM reserve is based on one momentary measurement. A live check during
this design saw `other_use` at 1353 MiB on an idle desktop and 10034 MiB while
a game was running. A pack started during the game therefore sizes the pool
against a number that will be wrong minutes later, and can fail the matrix
floor or omit models that would fit once the game exits. The operator wants
the opposite: a reserve that reflects an *assumption about what will be
running*, built from many past observations rather than one snapshot. The
operator should be able to say "pack for gaming" and get a config that fits
around a running game while still serving a model.

## prior art

**`extras/gpu_vram_monitor.py`.** Samples the global VRAM counter and, per
GPU fd, the kernel's DRM fdinfo (`drm-resident-vram`, `drm-resident-gtt`,
deduped by `(pid, client)`), with a debugfs fallback and a process-name
fallback. `take_sample()` returns the total, the attributed processes and a
completeness source (`fdinfo`/`debugfs`/`process-names`/`none`). It exists for
live eviction attribution and OOM diagnosis (docs/memory-and-eviction.md
§Live VRAM attribution), not for history: it keeps no averages and forgets
everything when the process exits. fdinfo is also uid-scoped, so processes of
another user are invisible.

**`llama_packer/vram_log.py`.** The closest prior art: a long-horizon CSV
logger sampling every 5 minutes by default, collapsing plateaus with a
run-length `count`, tagging each row with a light tenant fingerprint (counts
of `ps` pattern matches for models/audio/image/immich/browsers), and
`--report` prints the floor, used-memory percentiles and per-tenant medians.
It is coarse: tenants are presence counts, not MiB per program, the
fingerprint is a fixed pattern table rather than a name, and the statistics are
over total used memory. It is the right shape (cheap, append-only,
machine-local) with the wrong granularity.

## design

### Stats store

One machine-local JSON file beside `serve-corrections.json`:
`gpu_state.cache_dir()/vram-load-stats.json` (so `LLAMA_PACKER_CACHE_DIR`
relocates it). Schema:

```json
{
  "samples": 42,
  "programs": {
    "llama-server": {"count": 12, "sum_mib": 181000,
                      "last_mib": 15000, "last_seen_ts": "..."},
    "steam":        {"count": 7, "sum_mib": 2800,
                      "last_mib": 400, "last_seen_ts": "..."},
    "__unattributed__": {"count": 42, "sum_mib": 59000,
                          "last_mib": 1400, "last_seen_ts": "..."}
  }
}
```

Only `count` and `sum_mib` are authoritative; the average is `sum_mib /
count` at read time. `last_mib`/`last_seen_ts` are for operator inspection and
drift diagnosis. Writes merge into the existing file (read, update, atomic
`tmp` + `os.replace`), so concurrent packs do not lose entries beyond the
usual last-writer-wins on one atomic replace.

### Program names

The key is the program **name**, never the path: `Path(exe_or_comm).name`,
lowercased, a trailing `.exe` stripped. `llama-server` installed under
different llama.cpp build directories is one entry, which is the motivating
case. No version or digit stripping in v1: `python3.12` and `python3` stay
separate, because silently merging by a digit suffix is how unrelated programs
become one average. Games under Proton/wine are their own paragraph: the
process table shows several names (`steam`, `wine64-preloader`,
`Game.exe`, `pressure-vessel`), so a load set for a game usually names more
than one program; the per-program rows stay separate rather than guessing
which is the "real" one.

Collision risk is stated, not solved: two different programs sharing a
basename share one entry. The operator can see it in `last_mib` and in the
per-program rows, and delete the file to reset.

### Sampling points

Every pack, at the point where `GpuProfile.from_args` resolves other-use
(today: once at pack entry, before any measurement server starts). The
sampler is the existing fdinfo/debugfs logic, promoted from
`extras/gpu_vram_monitor.py` into `llama_packer` (for example
`llama_packer/gpu_vram.py`) so the extra imports it instead of keeping a
second copy (DRY); an optional monitor feed that writes stats continuously is
out of scope for v1.

For each sample:

1. Read total used VRAM and the attributed per-process rows with their
   completeness source.
2. Normalize names, sum MiB per program.
3. Drop entries whose name is a model-server name (`llama-server`,
   `llama-fit-params`, `llama-swap`): those are the packer's own loaded
   models and are already charged by the model budget.
4. `__unattributed__ = max(0, used_vram - attributed_sum - loaded_model_mib)`,
   where `loaded_model_mib` is the existing sum over llama-swap's
   `meta.llamaswap.packing.vram_mib` rows. This makes the driver, scanout,
   compositor and other tenants one measured remainder instead of three fixed
   buckets, while never double-charging the loaded servers: if fdinfo sees
   them they were already dropped in step 3, if it cannot they are subtracted
   here. A floor of 0 absorbs the case where the two views disagree.

### Load sets

Named groups of program names in `profiles.yaml`:

```yaml
load_sets:
  gaming:
    - steam
    - Game.exe
    - wine64-preloader
  desktop:
    - firefox
    - gnome-shell
```

Matching is **exact normalized name** in v1. Exact matching mirrors the stats
key and is predictable; a substring rule would let `code` match `vscode` and
silently inflate the reserve. Patterns/globs are an open question below.

CLI: `--load-set <name>` on pack. Precedence becomes: explicit
`hardware.baseline` > `--load-set` > measured-now > buckets. A selected set
whose program has never been sampled warns per program and contributes 0.
The alternative (fail the pack) is rejected for v1: a renamed game process
should not block packing, and the warning is visible. A `strict:` option per
set is left open.

With a load set selected:

```
other_use = sum(avg(program) for program in set if program in stats)
            + avg(__unattributed__)
```

If `__unattributed__` has no samples, that slice falls back to the bucket
allowance (driver + compositor + scanout) with a warning rather than 0:
under-reserving the baseline is the unsafe direction, and a mixed
measured-plus-buckets number is honest if the log names the split.
`other_use_source` gains `load-set` for the pool log line.

### Permissions and coverage

fdinfo is uid-scoped. A pack run by the operator sees the operator's session
processes; processes owned by the llama-swap service user are invisible. That
is acceptable because those are exactly the loaded model servers, which the
model budget charges. The stats file records the completeness source of each
sample (the `take_sample()` attribution field) so a reserve built from a
degraded sample is identifiable. On a host where the desktop runs as another
user, its VRAM lands in `__unattributed__` rather than a program row.

### Aging

No aging or reset in v1: `count` and `sum_mib` accumulate forever, and the
operator deletes the file to reset. Known consequences: a game update that
changes a program's footprint moves its average slowly, and an old program
that no longer runs keeps its average. `last_mib`/`last_seen_ts` make both
visible, and a future `--prune` or half-life is an open question.

## alternatives

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| Path keying | Distinguishes two installs of one program | Fails the motivating case: llama-server builds would not accumulate | Rejected by the operator |
| Reuse `vram_log` CSV only | Nothing new to build; already runs for days | Tenant fingerprint is presence counts, not MiB per program; fixed pattern table; medians of total used, no per-program attribution | Rejected as the mechanism; keep as a secondary feed |
| Percentile instead of average | Robust to a spike | Needs a distribution, not count+sum; the operator asked for averages | Rejected for v1 |
| Always-on monitor daemon feeding stats | Samples while the game runs, not only when packing | A daemon to run, own lifecycle, permissions; the pack-time sample already sees the running game | Deferred |
| Sample at pack time only (chosen) | No daemon, reuses the existing sampler, enough samples accumulate over normal packing | A program never present during a pack is never sampled | Choose for v1 |

## implementation

Each unit ends in a check.

1. **Promote the sampler.** Move `sample_gpu_processes_fdinfo`,
   `sample_gpu_processes_with_source`, `take_sample` and the debugfs/fallback
   helpers from `extras/gpu_vram_monitor.py` into `llama_packer/gpu_vram.py`
   with their §ID citations; make the extra import them. Check: extra still
   runs, its tests pass.
2. **Stats IO.** New `llama_packer/load_stats.py`: `normalize_program(name)`,
   `record_sample(used_mib, attributed, loaded_mib)`, `average(program)`,
   `load()`/`save()` with the atomic write, and `__unattributed__`. Check:
   unit tests for merge, floor at 0, corrupt file -> empty with a warning.
3. **Load-set config.** `load_sets` in `PROFILES_KEYS` and `check_profiles`
   (mapping of name to list of non-empty strings), `--load-set` CLI,
   `GpuProfile.from_args` precedence and the `load-set` source label. Check:
   precedence tests for explicit > load-set > measured > buckets, unknown
   program warning, missing unattributed fallback.
4. **Docs.** SPEC reserve source table gains the load-set row and the
   stats-file name; docs/profiles-authoring.md gains `load_sets` and
   `--load-set`; docs/memory-and-eviction.md points at the stats file beside
   the live attribution section. Gates: `pytest`, `extras/check_trace.py`,
   `extras/check_taxonomy_headings.py`, `extras/check_no_comments.py`.

## open questions

- Exact names or patterns in a load set, and if patterns, glob or substring?
- When `__unattributed__` has no samples under a load set: buckets fallback
  (proposed) or warn-and-0?
- Should a never-sampled program in a set warn only, or should a per-set
  `strict: true` fail the pack?
- Should the stats file age (half-life, prune by `last_seen_ts`), and should
  a game update be resettable per program?
- Does a monitor daemon ever feed the same stats file, or does vram_log grow
  per-program columns instead?
- Do load-set packs still file serve corrections? Recommendation: yes, a
  passing probe is still a valid measurement of the model; the probe's own
  reserve uses the same other-use path, so a pack while gaming may simply
  fail to probe. Keep filing, and let the probe's own `apply_corrections=False`
  path stay unchanged.
