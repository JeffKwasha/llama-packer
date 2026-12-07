# Allocation: Allocation

How llama-packer turns pools, roles and sets into entry sizes. Roles are
arbitrary labels; the examples use `A`, `B`, `C` and `foo`, `bar`.

## Pools: Pools

A pool has a physical amount and a reserve:

```
available(pool) = physical(pool) − reserve(pool)
```

- `reserve` is memory not available to allocation: one term per pool, never
  subtracted a second time. On the GPU pool it is total non-model VRAM
  (measured, declared, or the driver/compositor/scanout buckets) plus one
  allocator margin; on a CPU pool it is host pressure, with no margin.
- The operator adds to the measured reserve with `spare`, one value per pool.
  There is no `reserve:` key: replacing the measured floor is unsafe, and
  adding to it is what `spare` already means.
- `reserve_extra` and `pins` are retired and error. Reserving memory for a
  named role or model is future work and must name the device tuple it
  reserves.
- Pools are independent. Settings and CLI arguments name the pool whose
  spare they change (`default` or its device alias `gpu0`, `ram` or
  `system`). `--spare-pool POOL=MiB` sets one pool and is repeatable.
- A serving's cost is a tuple over pools, `cpu` first. The tuple is built
  from the host: `cpu`, then one field per discrete GPU, or one shared field
  for unified memory, plus any fake resource that exists to impose a limit
  (a role pool of 1 is one). A namedtuple is created from those ids, so
  every number has a name. `cpu` is emitted as `ram`; a single GPU as
  `default`. Detecting unified memory is future work; today the pools are
  discrete.
- The allocation controls (`min`, `0`, a weight, `fill`) apply only on the
  model's device pool. On every other pool the role is `min`: it pays its
  static footprint and accepts nothing above it. A GPU model's host floor
  is at least 128 MiB and does not grow with context. The role pool of 1 is
  a capacity check, not memory to share out.
- An entry charges every field its serving touches. A pool absent from an
  entry's capacities is zero to that entry.

## Floor: Floor

A model's floor is the memory it needs at its task's `min_context` and
`min_parallel`, through the measured memory law:

```
floor = weights + companions + compute
        + kv_per_token × min_context × min_parallel
        + slot × min_parallel
```

as a `Memory` tuple. `min_context` is priced at the first emitted context
step (a multiple of 4096) at or above it, because the solve never emits
below a task floor. A model with several tasks has one floor per task.

**A role's floor is the maximum floor of all the models in the role**, per
pool. A role runs one serving at a time, so its budget is the largest serving
it may have to place.

A set's floor is computed by its expression, component-wise:

```
floor(A & B)        = floor(A) + floor(B)
floor(A | B)        = max(floor(A), floor(B))
floor(A & (B | C))  = floor(A) + max(floor(B), floor(C))
floor(+set)         = floor(set)
```

If any component of `floor(set)` exceeds `available`, the set cannot be
placed. The simple rule: **drop the whole set and log an error**. The older
rule drops the role that brings the pool back under `available`; the simple
rule is preferred until the role-drop order is specified.

A role holding models on different pools contributes its floor to each
field, even though only one model runs. That over-reserves. Splitting the
role is the current answer; a placement-aware role floor is future work.
A role with `share: min` or `share: 0` (or a weight below 25) gets only its
floor: it takes no surplus, so the floor is a permanent reservation. When one
model sets a floor above a tenth of the pool, the warning names that model
and its task — move the model to its own role if the reservation is not
intended. A large weight is expected to use the pool and is not warned about.

## members: Set members

A set is an expression of role labels and model ids using `&`, `|`, `()`,
`+set`; `+set` inlines a previously defined set.

- A leaf on its own is a valid set: `A` contains only role `A`, which is how
  a role is confined to running alone.
- A role label expands to its entries. A role with no entries is removed from
  the expression; an all-empty set is dropped with a warning.
- A literal model id resolves to a stem, else to an exact published id. If
  it matches two different entries, error. An id that emitted no entry is an
  error, not a silent prune.
- `+auto:orphans` cannot be priced, so it is an error.
- A set contains at most one serving per role.

## auction: The auction

Every set starts with one budget. Its floors come out first; what remains is
the set's auction pool:

```
auction(set) = available − floor(set)          # one device pool
```

The auction runs once per device pool. A role's share applies to the pool
its model runs on; the other fields are zero for allocation. A GPU model's
host footprint is static and is not grown by the auction.

Each member of a set carries one `share:` claim. The auction resolves all
claims for that set into plain weights, fill flags and accept flags in one
pass, then only the weights take part in the memory arithmetic. Weight space
is one 100-point scale; the point is a unit, not a hard cap:

| `share:` | weight | accept surplus |
|---|---|---|
| `min` | 0 | no |
| `0` | 0 | yes |
| `27` | 27 (raw weight, uncapped) | yes |
| `27%` | 27 (a claim of 27 points) | yes |
| `fill` | what is left of the 100 points, split equally among fills | yes |

- A plain number is a **weight**: it is normalised with every other weight
  in the set, so its absolute size does not matter. Weights may exceed 100.
- `N%` is a **claim** of N points in that same space. Claims are checked
  when the role table is read: if the percentages sum above 100 they cannot
  all be met, and the run warns.
- `fill` is the **residual**: its weight is `max(0, 100 − Σ other weights in
  the set)`, divided equally among fills. It claims last: its offer is that
  share **plus any surplus the other roles leave unclaimed** (rounding, or a
  role that does not accept).

Resolution happens once per set, before any memory math: a `weight` or
`percent` claim contributes its number, `min`/`zero` contribute zero, and a
`fill` gets the unclaimed points. The result is the weight vector the auction
normalises inside its set:

```
weight(fill, set)  = max(0, 100 − Σ other weights in set) / n_fills
request(role, set) = weight(role, set) / Σ weights in set × auction(set)
offer(role, set)   = floor(role) + request(role, set)
```

A lone raw weight of 60 with one fill leaves 40 points for the fill. Raw
weights are never capped: 60 and 90 split a pool 6:9 — but a raw weight above
100 leaves the fill nothing, and even a smaller raw weight makes the fill's
share depend on a number that is only meaningful relative to other raw
weights. A set that mixes `fill` with a raw weight therefore warns. Use
percentages alongside `fill`: `66%` and `fill` give A 660 and B 340 out of
1000.

A role can appear in several sets. **No role accepts more than the minimum
offer from the sets it is in**, per pool:

```
allocation(role) = min over sets containing role of offer(role, set)
```

Each set is priced on its own against the full available pool. A role's
limit is the minimum of its offers across the sets it belongs to. An offer
in one set does not change its offer in another; a set whose offer is higher
than the minimum simply has headroom the role cannot use. Adding a set can
only lower a role. Each set logs its own unallocated headroom.

Accept in ascending floor order, then alphabetically on a tie. Roles accept
first; the models inside a role follow the same order. The order makes the
fixed point deterministic.

Example — set `A & B` with auction 10 GiB, `A` at 60 and `B` at `fill`:

```
A takes 60% × 10 = 6
B takes the remaining 4
```

`A` also appears in another set that offers only 3, so `A`'s limit is 3.
The first set still prices `B` at its own offer; the higher offer for `A`
there is unaffected by the second set.

`min` stays at its floor and never accepts. `0` requests nothing but
accepts memory left after the requesters are placed; when several accepting
roles share one set's leftover, it is split equally among them. `fill` is
not a weight; it takes the remainder.

A role whose memory does not grow with context uses `share: min`. That is a
fixed RAG window, or a whisper or diffusion backend whose cost is file size
plus a fixed buffer. The floor is the whole cost; a share would allocate
memory the serving cannot use.

Each model then solves its context and parallel inside its role's allocation
in its pool. Each set logs its unallocated memory at INFO.

The per-set rule is the recorded design.

## role: One serving per role

A role runs one serving at a time. A request for another model of the role
evicts the current one.

- Every role is a pool in the emitted capacity pools with value 1, and every
  entry charges exactly 1 to its role's pool. A second entry of that role
  cannot be admitted. This is the whole mechanism; there is no per-role
  setting.
- In matrix mode a role label expands to one of its entries, so a set cannot
  hold two servings of one role.

## Routers: Routers

| input | router |
|---|---|
| `matrix.sets:` non-empty | matrix: emit the declared sets |
| `matrix.sets:` absent or empty | capacity |

Capacity prices each role directly against its pool, without generating
sets:

```
budget(role) = floor(role) + share × (available − floor(role))
```

A `fill` role takes the remainder above the floors, split equally among
fills; `min` and `0` stay at the floor. Shares are independent; the role pools and admission decide
co-residency. Generated sets remain future work; a fleet needing cross-role
co-residency uses matrix mode.

Sets never preload. On a request for X, llama-swap picks a set containing X,
evicts what is outside it, and starts only X. Subsets are permitted.

## TTL: TTL

- Top-level `ttl` in `profiles.yaml`, default 3600.
- A role's `ttl` overrides the top-level default.
- A task's or sidecar's `ttl` overrides the role.
- `ttl: 0` disables idle unload. TTL never reserves memory.

The emitted config uses llama-swap's `globalTTL`. A top-level `ttl` is
ignored by llama-swap (probed with a bad type: it passes), so the rename is
on the operator side only until upstream accepts the name.

There is no idle-unload CLI flag.

## models: Unmeasured models

An unmeasured model is charged a minimum estimate — file size plus conservative
KV/slot assumptions — and flagged unestimated. It may OOM. The fix is a real
measurement or operator-supplied `derived:` terms; the packer does not reserve
the whole pool on a guess.

## contract: Task contract

- A task's `min_context` overrides the top-level value. A task that omits
  it falls back to the design-derived cascade: the model's explicit
  `min_context`, a pinned `--max-context`, `tools_min_ctx` for tool callers,
  then half the design context. An explicitly set top-level `min_context`
  overrides the last two.
- `min_context > max_context` is an error: the run stops and no config is
  written.
- Declared tasks on one model that do not share one endpoint are an error.

## model_id: Fallback model_id

Every model gets a bare `<stem>` entry in its role, with no endpoint. It is
priced at the smallest declared task floor the model's design context can
reach, or the minimum useful context when none is reachable. A model_id that
is in no role is an error and emits nothing.

## Gone: Gone

These are not part of allocation:

- The fixed helper pair and any notion of a model that is always loaded. An
  embeddings or rerank model is a role like any other and is kept by `ttl` if
  the operator wants it kept.
- The old per-role count setting. One serving per role is the only mode.
- **`matrix.categories`**, `fixed_categories`, `category_ctx`. Their meaning
  must be recovered and either expressed with roles/sets or dropped; the
  names carry no meaning.
- **`routing:`** as an input key, `matrix.evict_costs`.
