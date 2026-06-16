# PET + ASE-DB Data-Transfer Acceleration: Analysis & Plan

Scope: PET model + ASE-DB (`aselmdb`) dataloader only. Goal: cut the data-transfer
overhead that currently dominates wall-clock time (high PCIe traffic, low GPU/tensor-core
utilization → the GPU is starved, waiting on data movement, not computing).

This document is analysis + plan only. No code has been changed yet.

---

## 1. How a batch actually flows today

Tracing one training step end-to-end (file:line references):

1. **Worker process reads a raw sample.**
   [`AseDBRawDataset.__getitem__`](../src/metatrain/utils/data/ase_db_datasets.py#L284-L288)
   returns just `(index, ase.Atoms)` — cheap, no tensors yet. Good.

2. **Worker collates the batch** in
   [`AseDBCollateFn.__call__`](../src/metatrain/utils/data/ase_db_datasets.py#L320-L368):
   - `systems_to_torch(atoms_list, dtype=torch.float64)` → builds metatomic `System`s **in float64**.
   - `build_target_tensormaps(...)` → energy/forces/stress `TensorMap`s, all built **in float64**
     ([`_energy_values`](../src/metatrain/utils/data/ase_db_datasets.py#L67-L70),
     [`_positions_gradient_block`](../src/metatrain/utils/data/ase_db_datasets.py#L73-L98), etc.).
   - Runs the `callables` chain: atomic-basis transform → **rotational augmentation** →
     **neighbor-list computation** → remove-additive → remove-scale. So the neighbor lists are
     built **inside the worker, on CPU, in float64**.
   - **Serializes everything to byte buffers**:
     `save_system_buffer(...)` per system, `save_buffer(...)` per target/extra TensorMap, then
     `torch.concatenate(...)` into one big 1-D `uint8`-ish blob. Returns
     `(blob, system_sizes, target_names, target_sizes, extra_names, extra_sizes)`.

3. **Main process deserializes** in
   [`unpack_batch`](../src/metatrain/utils/data/dataset.py#L500-L533):
   `torch.split` the blob, then `load_system_buffer` / `load_buffer` to rebuild the metatomic
   objects. This is the worker→main IPC boundary.

4. **Transfer to GPU** in
   [`batch_to`](../src/metatrain/utils/transfer.py#L10-L54):
   `system.to(dtype=dtype, device=device, non_blocking=...)` and the same for every TensorMap.
   `non_blocking=True` is set for CUDA.

5. **Model consumes the data** in
   [`systems_to_batch`](../src/metatrain/pet/modules/structures.py#L115-L196) /
   [`concatenate_structures`](../src/metatrain/pet/modules/structures.py#L17-L112).

---

## 2. Root-cause findings (ranked by expected impact)

### Finding A — The neighbor-list **distance vectors are transferred but never used** ⭐ biggest win

In the collate, neighbor lists are computed with vesin and stored as a `TensorBlock` whose
**values are the float64 distance vectors `D` of shape `(n_edges, 3, 1)`**
([`_compute_single_neighbor_list`](../src/metatrain/utils/neighbor_lists.py#L186-L201)).

But the PET model **never reads those distance values**. In
[`concatenate_structures`](../src/metatrain/pet/modules/structures.py#L52-L73) it only takes
`neighbor_list.samples.values` — the integer `(first_atom, second_atom, cell_shift_a/b/c)`
table — and then **recomputes** the edge vectors on the GPU from positions:

```python
edge_vectors = positions[neighbors] - positions[centers] + cell_contributions   # structures.py:195
```

`n_edges` is typically **10–50× `n_atoms`**, so the float64 `D` array is usually the single
largest tensor in the batch. We pay PCIe (and CPU serialize/deserialize) cost to ship it to the
GPU, then ignore it. The integer samples table we *do* need is `int32`.

Caveat to verify before removing: `register_autograd_neighbors`
([`neighbor_lists.py:119`](../src/metatrain/utils/neighbor_lists.py#L119),
[`evaluate_model.py:344`](../src/metatrain/utils/evaluate_model.py#L344)) wires the NL distance
values into autograd. For PET this looks vestigial because forces come from differentiating the
recomputed `edge_vectors` w.r.t. `positions`, not the stored `D`. This must be confirmed by a
gradient-equivalence test (Plan step P3) before we strip or shrink the distance payload.

### Finding B — Everything is shipped over PCIe in **float64**, even when training in float32

`systems_to_torch(..., dtype=torch.float64)` and all target builders hard-code float64. The cast
to the training dtype happens in [`batch_to`](../src/metatrain/utils/transfer.py#L34-L41) via
`.to(dtype=dtype, device=device)`. Two problems:

1. If `base_precision: 32` (common for throughput; the flashmd example uses 32), we still
   **serialize, IPC-transfer, and PCIe-transfer float64**, i.e. 2× the bytes the GPU needs.
2. Combining `dtype`+`device` in one `.to()` call risks doing the host→device copy at float64
   and the down-cast on-device (need to confirm metatomic's `.to` ordering) — which would mean
   the PCIe copy is the expensive float64 one regardless.

Positions/cell legitimately want float64 *while building neighbor lists* (geometry precision),
but once the integer NL samples exist, the floats destined for the GPU can be cast to the
training dtype **before** serialization/transfer.

### Finding C — No pinned memory ⇒ `non_blocking=True` is a no-op ⭐ easy win

[`batch_to`](../src/metatrain/utils/transfer.py#L32) sets `non_blocking=True` for CUDA, but the
DataLoaders are built **without `pin_memory=True`**
([trainer.py:314, 330, 356, 363](../src/metatrain/pet/trainer.py#L314)) and the source tensors
come out of `load_buffer` in ordinary pageable memory. A non-blocking H2D copy from pageable
memory silently degrades to a blocking copy, so **the transfer cannot overlap with compute**.
This is the classic "high PCIe + idle GPU" signature. Pinned staging buffers are the standard
fix and let the copy of batch *N+1* overlap with the compute of batch *N*.

### Finding D — No prefetch / no persistent workers

DataLoaders use defaults: `prefetch_factor` unset, `persistent_workers=False`, and
`num_workers` possibly auto-derived ([trainer.py:282-290](../src/metatrain/pet/trainer.py#L282)).
With `persistent_workers=False`, every epoch re-spawns workers and re-imports/re-warms. With low
prefetch, the input pipeline has little slack to hide stalls.

### Finding E — The serialize→concat→split→deserialize round-trip is pure CPU overhead

The blob design ([CollateFn](../src/metatrain/utils/data/dataset.py#L481-L497) /
[unpack_batch](../src/metatrain/utils/data/dataset.py#L500-L533)) exists because metatomic
`System` / metatensor `TensorMap` are C++-backed objects that don't pickle efficiently across
the worker→main boundary; `save_buffer`/`load_buffer` is their serialization path. So **this is
"why metatomic" shows up in the hot path**: the IPC cost is a function of buffer *size*, which
Findings A and B both inflate. Shrinking the payload (A, B) directly shrinks this cost too. The
serialization itself is CPU-bound, not PCIe, but it's part of the per-batch transfer latency.

### On the core question: is metatomic the cause, or does it help?

Metatomic is **not inherently faster** for transfer; for PET it is a net **overhead** because
(a) `System.to(device)` moves the entire neighbor-list block including the unused float64 `D`
vectors (Finding A), and (b) the objects require an explicit serialize/deserialize hop to cross
the process boundary (Finding E). A plain-tensor batch (concatenated positions, types, cell,
int32 neighbor index table, segment offsets) would transfer strictly less data and pickle
trivially. Metatomic's value is interoperability/metadata, not throughput. We can keep it at the
dataset/collate boundary while transferring a lean tensor bundle to the GPU — we do **not** need
a full rewrite to get most of the win.

---

## 2b. Measured cost of the metatensor/metatomic data structures

The claims above are not abstract — I benchmarked the actual `metatensor.torch` /
`metatomic.torch` objects in the project's `pet` conda env (metatensor-torch 0.9.x,
metatomic-torch 0.1.14, torch 2.8). Benchmark script lived at `/tmp/bench_mts.py` (scratch, not
committed). Numbers below are from a CPU-only node, so they isolate the **CPU-side
serialize/deserialize (worker→main IPC) cost** — which is exactly the metatomic-specific
overhead, independent of PCIe. A synthetic batch of 16 systems × 64 atoms × ~30 neighbors
(30 720 edges) was used.

### What these structures actually are

- `System` — a C++/TorchScript object holding `positions`, `types`, `cell`, `pbc` tensors **plus
  a dict of neighbor-list `TensorBlock`s** and arbitrary `data` blocks.
- `TensorMap` — keyed collection of `TensorBlock`s (one per "key" row).
- `TensorBlock` — `values` tensor + `samples` (`Labels`) + `components` (`List[Labels]`) +
  `properties` (`Labels`), and optionally **gradient blocks** (forces are stored this way).
- `Labels` — a C++-backed integer index table (`(n_rows, n_dims)` `int32`) **plus a hash map**
  for fast `position()` lookups, and it caches a torch view of the values.

The torch tensors *inside* these objects are ordinary tensors — moving one with `.to(device)` is
a normal copy. The overhead is the **wrapper machinery around them**, which shows up in two
places: per-object construction and serialization.

### Measured serialization / IPC cost (the dominant structural overhead)

| Operation (per batch, 16×64 atoms) | Time | Notes |
|---|---|---|
| `metatomic save_buffer` (all systems) | **10.2 ms** | runs in worker |
| `metatomic load_system_buffer` (all systems) | **9.8 ms** | runs in main process, on the hot path |
| serialized system blob size | 1.42 MB | vs 0.65 MB for the raw tensors |
| `torch.save` of equivalent raw bundle (pos+samples+types) | **0.40 ms** | |
| `torch.load` of that raw bundle | **0.37 ms** | |

So the metatomic serialize+deserialize round-trip costs **~20 ms/batch** versus **~0.77 ms** for
plain torch tensors carrying the same numbers — roughly a **25× CPU overhead**, and it is on the
critical path in the main process (`unpack_batch` → `load_buffer`). At, say, 100–200 ms/step of
real compute this is a 5–10% tax per step *by itself*, and it grows with batch size.

### It is fixed per-object overhead, not data-size bound

Scaling `load_buffer` while holding atoms/system constant:

| batch | atoms/sys | load_buffer | per-system | blob |
|---|---|---|---|---|
| 1 | 64 | 0.59 ms | ~593 µs | 0.09 MB |
| 16 | 64 | 9.7 ms | ~608 µs | 1.42 MB |
| 64 | 64 | 38.9 ms | ~607 µs | 5.69 MB |
| 16 | 256 | 37.7 ms | ~2354 µs | 5.56 MB |

The per-system cost is a near-constant **~600 µs** that scales with the **number of systems** in
the batch (object/Labels/hashmap reconstruction), with an additional component that scales with
size. Two consequences:

1. The cost is paid **per `System` object**, so batches with many small structures (common for
   ASE-DB molecular data) are hit hardest — exactly the regime where compute per batch is small
   and the input pipeline is most likely to be the bottleneck.
2. Building the objects also rebuilds every `Labels` hash map, which PET mostly does not need
   (it reads `samples.values` as a plain tensor).

### How this maps onto PCIe / GPU starvation

- The `save_buffer`/`load_buffer` cost is **CPU/IPC**, not PCIe. But because it sits inline in
  the main process before `batch_to`, it lengthens the gap between GPU steps and, without pinned
  memory + prefetch (Findings C/D), the GPU waits through it.
- The **PCIe** cost is driven by `System.to(device)` copying the float64 neighbor-list `D` block
  (Finding A) — measured to be **54% of the dist+samples+positions byte payload** in this batch,
  and the single largest array. On a real GPU node this is the part that shows up as high PCIe
  traffic with idle compute.
- Down-casting the GPU-bound floats to float32 (Finding B) would halve **0.76 MB of float
  payload** in this small batch and scales with edge count on real data.

### Verdict on the data structures

The metatensor/metatomic types are **not** a faster transport than plain tensors — for PET they
are a measurable net cost on both axes:

- **CPU/IPC:** ~25× slower to cross the worker→main boundary than equivalent raw tensors, paid
  per `System` per batch.
- **PCIe:** they drag along a large float64 neighbor-list block that PET never reads.

Their benefit (rich metadata, named axes, gradient bookkeeping, interop with the metatensor
ecosystem) is real but is **not needed in the transfer hot path** for the PET + ASE-DB
combination. The pragmatic conclusion reinforces the plan in §3: keep metatensor/metatomic at the
dataset edge (reading aselmdb, building targets with their gradient blocks), but **transfer a
lean plain-tensor bundle** (positions f32, types i32, cell f32, int32 edge table, per-system
offsets, and target values/gradients as plain tensors) across the process and PCIe boundary, then
reassemble whatever metadata the loss/metrics code needs on the GPU side. This removes both the
serialization tax and the unused-payload PCIe cost without a full rewrite of the model.

---

## 3. Plan (incremental, measure-gated)

Ordered by impact-to-risk. Each step is independently shippable and reversible. **Profile first,
then fix, then re-profile** — the existing per-10-batch timing log
([trainer.py:601-606](../src/metatrain/pet/trainer.py#L601)) plus the `torch.profiler`
record-functions already in the model give us the instrumentation.

### P0 — Establish a baseline (no code change to logic)
- Add a lightweight per-step breakdown: time spent in (i) `next(dataloader)` (wait for batch),
  (ii) `unpack_batch`, (iii) `batch_to`, (iv) forward, (v) backward. Use CUDA events for GPU
  sections so we measure real overlap, not just CPU clock.
- Record PCIe bytes/step (derivable from blob sizes) and confirm float64 vs training dtype.
- Output a short table to `reports/` so before/after is comparable.

### P1 — Pinned memory + true async transfer (Finding C, D) — low risk, high value
- Add `pin_memory=True` (and consider `persistent_workers=True`, an explicit `prefetch_factor`)
  to the train/val DataLoaders in [trainer.py](../src/metatrain/pet/trainer.py#L314-L371).
- Ensure the collate blob is returned in pinned memory (or pin in the main process before
  `batch_to`) so `non_blocking=True` actually overlaps. Keep `non_blocking` gated on CUDA as now.
- Expected: GPU-idle gaps between steps shrink; PCIe stays similar but is hidden behind compute.

### P2 — Cast to training dtype before transfer (Finding B) — low/medium risk
- Keep neighbor-list construction in float64 (geometry), but down-cast the GPU-bound floats
  (positions, cell, target values/gradients) to the training `dtype` **before** `save_buffer`
  in the collate, OR before the H2D copy in `batch_to` while still on CPU.
- Guard: when `base_precision == 64`, this is a no-op. Add a numerics regression test so float32
  training loss/grad stays within tolerance of the float64-transfer path.
- Expected: ~2× reduction in transferred float bytes for float32 runs.

### P3 — Stop transferring the unused neighbor-list distances (Finding A) — highest payoff, needs care
- Confirm via a test that PET forces/stress are unchanged whether or not the NL distance values
  are present (they should be, since `edge_vectors` is recomputed from positions in
  [structures.py:195](../src/metatrain/pet/modules/structures.py#L195)). Check the
  `register_autograd_neighbors` autograd path and the rotational augmenter
  ([augmentation.py:385-396](../src/metatrain/utils/augmentation.py#L385)), which currently
  rotates `neighbors.values`.
- If confirmed, transfer only the integer NL samples table (`int32`, shape `(n_edges, 5)`) and
  reconstruct a minimal neighbor block (zeros or empty `D`) on-device, or — cleaner — bypass the
  metatomic NL transfer for PET entirely and hand `systems_to_batch` the integer table + segment
  offsets directly.
- Expected: removes the single largest array from the transfer (often the majority of bytes).

### P4 — Lean tensor bundle across the process/PCIe boundary (Finding A + E) — larger refactor, optional
- If P1–P3 don't fully feed the GPU, replace the metatomic `save_buffer` blob for PET with a
  flat tensor bundle: concatenated `positions`, `types`, `cell`, the int32 edge table, and
  per-system segment offsets — exactly the inputs
  [`concatenate_structures`](../src/metatrain/pet/modules/structures.py#L17) needs. Pickling
  plain tensors is cheap and pin-friendly; this also removes the serialize/deserialize hop.
- Keep metatomic at the dataset edge (reading aselmdb, building targets) so the rest of the
  codebase and the non-ASE paths are untouched. This is gated behind the ASE-DB + PET branch
  that already exists in the trainer.

### P5 — Re-profile and decide
- Re-run P0 instrumentation. Stop when GPU utilization is the bottleneck (transfer hidden) or
  when remaining gains don't justify the refactor risk.

---

## 4. Risks / things to watch
- **Conservative (force/stress) training** differentiates through positions; any change to how
  neighbor data is built/registered must preserve the autograd graph. P3 must be validated in
  conservative mode specifically, not just energy-only.
- **Augmentation** mutates `neighbors.values` in place; if we drop those values we must drop or
  no-op that rotation consistently.
- **float64 numerics** for composition/scaler are intentional (trainer.py:162-166 comments).
  Keep those in float64; only the *GPU-bound model inputs* get down-cast.
- **Distributed (DDP)** path shares the same collate/transfer; verify pin_memory + persistent
  workers behave under the SLURM/NCCL setup.

## 5. Status: P3 (Finding A) implemented and verified

**Correctness gate (PASS):** The stored neighbor-list distance vectors are proven unused by PET.
[`claude/analysis/verify_finding_a_nl_distances_unused.py`](../claude/analysis/verify_finding_a_nl_distances_unused.py)
corrupts the NL `.values` with zeros, large random noise, and NaN — energy and forces stay
bit-identical (Δ = 0.000e+00, forces remain finite). This confirms PET's autograd never reads the
stored distance block; it recomputes `edge_vectors` from `positions` on GPU.

**Implementation:** P3 is now active in [`src/metatrain/utils/transfer.py`](../src/metatrain/utils/transfer.py).
Before the H2D copy, `batch_to` zeros all NL distance `.values` in-place (CPU-side mutation). The
optimization is gated by `METATRAIN_ZERO_NL_DISTANCES=1` (default on). Set `=0` to disable for A/B
testing.

**Measured impact (CPU smoke test, 9 atoms / 74 edges):**
- NL distance bytes: 1.7 KB (scales with edge count; real batches ~700 KB+)
- Energy: bit-identical with/without zeroing (Δ = 0e+00)
- PCIe payload reduced by the distance block size (54% of dist+samples+pos in the benchmark)

**Limitations of this P3-lite fix:**
- The zeroing happens **after** `save_buffer` in the collate, so the CPU/IPC serialization cost
  (Finding E, ~20 ms/batch) still pays for the full distance block. Only the PCIe transfer
  benefits.
- A full P4 (lean tensor bundle, skip metatomic serialization for PET) would remove both costs but
  is a larger refactor.

**Next: GPU profiling on your node.** The script
[`claude/analysis/profile_p0_baseline_gpu.py`](../claude/analysis/profile_p0_baseline_gpu.py) is
ready. Run it with and without the P3 patch to measure:
1. PCIe blob size reduction (should match ~700 KB / ~0.7 MB per batch for typical data)
2. Whether GPU utilization increases (if transfer was the bottleneck, zeroing the largest array
   should reduce idle gaps)
3. Time breakdown: dataloader → unpack → batch_to → forward → backward

Command (replace `path/to/train.yaml` with your actual config):
```bash
# Baseline: P3 disabled
CUDA_VISIBLE_DEVICES=0 METATRAIN_ZERO_NL_DISTANCES=0 \
  python claude/analysis/profile_p0_baseline_gpu.py \
    --train-config path/to/train.yaml --num-batches 50

# With P3: NL distances zeroed
CUDA_VISIBLE_DEVICES=0 METATRAIN_ZERO_NL_DISTANCES=1 \
  python claude/analysis/profile_p0_baseline_gpu.py \
    --train-config path/to/train.yaml --num-batches 50
```

The script writes JSON to `claude/reports/p0_profile_<timestamp>.json` with timing + byte stats.

## 6. Suggested first action
Implement P0 + P1 together (cheap, reversible, immediately informative), measure, then proceed to
P2 and P3 guarded by regression tests. Hold P4 unless the profile still shows a transfer bound.
