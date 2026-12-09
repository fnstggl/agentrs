# CAM-baseline performance (WS-PERF, recovery round R1)

Branch `c6/cam-3` (from `origin/c6/integ-d692` 4ae05cd9c). Lane 32-35/88-91 (4 physical cores with their hyperthread
siblings), `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`, the system tcmalloc preloaded (CAM_ADAPTER 9.1), torch
2.14.1+cpu, 8 intra-op threads unless stated. **Every number here is a development measurement** on a shared machine
(other lanes of the same socket were busy; run-to-run noise is about ±5 %, which is why the A/B comparisons run in
one process, alternating). Governing text: RECOVERY_DIRECTIVE.md section 5.

## 0. Summary

* **Where the time goes.** In the real harness on Family A (64 actors) about 74 % of wall time is CAM's own PPO
  update, 17 % acting, 3 % the simulator, 2 % checkpoints, under 1 % framework conversions. Within an update, 76 % is
  the perception transformer (2 layers, d = 192, 114 tokens per observation) run forward and backward over 1,024
  observations per minibatch, four minibatches per update; 20 % is the 32-step recurrent replay loop over 32-row
  minibatches; the rest is Adam, clipping and GAE. The dense matrix products run at about 400 GFLOP/s, near the four
  cores' peak; the overhead around them (copies, zero-fills, gradient accumulation of the hash tables) was the target.
* **Exact speedups, implemented: `CamAdapter(..., impl="fast")`, now the default.** Bit-identical to the reference
  implementation (`impl="reference"`, the integrated c6/cam-2 code path, kept): the same actions, update
  statistics, parameters, Adam state, counters and checkpoint bytes, shown by tests and by Family A runs (section 4).
  Gains: the update 1.14-1.15x faster, end to end 1.13x (137 -> 155 active transitions/s, steady state, 64 actors;
  1.11x at 128 actors), peak RSS -0.25 GB; 1.25x on the update without tcmalloc.
* **What exactness allows, and what it does not.** The result of a run depends bit for bit on torch's intra-op
  thread count (8 vs 4 threads differ) but not on which or how many CPUs the threads run on. Kernels, shapes,
  layouts and every reduction order are therefore fixed; only the plumbing around them could be removed. No
  tolerance-level change was found whose gain would justify a separate variant (section 3.4), so **no
  `CAM-baseline-fast` variant was created**.
* **Scaling and sizing** (section 6). Throughput follows physical cores, not hyperthreads; about 3.1 ms per transition
  does not scale (39 % of the time at 4 cores), so returns diminish: 44 /s on 1 core, 78 on 2, 124 on 4, 141-144 on
  4 + HT (8 logical CPUs, measured); about 190 /s on 14 logical CPUs (estimated). For many seeds, four single-core
  runs per 8-CPU lane give 1.27x the transitions of one 8-thread run (measured). With the thread count held at 8 the
  numerics are those of every 8-thread run, wherever the threads run.
* **Observation outside this workstream's scope** (section 8): once agents die, the adapter's per-actor chunks
  straddle updates, and sl's replay `mismatch` (4e-8 in CAM_ADAPTER) then measures policy staleness (0.07-0.13), not
  numerical replay error.

## 1. Method

* `bench/cam_perf.py`: CAM-baseline trained by `benchmarks.runner.ObjectRunner` (the Phase 2 object path: run record,
  log-spaced checkpoints) on Family A A-mixed train worlds (`gen.disc.build_pool("A-mixed", 64, "train")`,
  development seeds, never sealed), VecEnv jax backend, signal mode "intake", horizon 256, 32 worlds x 2 agents = 64
  actors. Wall-clock timers wrap every component; fixed-seed hashes (every step's actions, parameters after every
  update, every harness checkpoint, the final checkpoint) are recorded so two implementations can be compared bit for
  bit (`bench/cam_perf_compare.py`).
* `bench/cam_perf_update.py`: one `update()` from a fixed snapshot (64 actors, 2,048 transitions, 4 gradient steps;
  the snapshot is a learner checkpoint taken just before its second update), implementations alternating in one
  process; torch profiler tables.
* `bench/cam_perf_ab.py`: lockstep A/B in one process: one learner and one VecEnv per implementation, stepping in
  turn (order alternating), actions and parameters checked for identity at every step and update.
* Results: `/workspace/crucible6-runs/perf/bench/*.json` (JSON per run, with the exact command line options and
  environment), summaries in `bench/results/cam_perf_20261208_*.json`.

## 2. Profile of the reference implementation

### 2.1 Harness, end to end (ObjectRunner, 201 steps, 12,528 active transitions, 5 updates, 85.9 s)

| component | s | share | note |
|---|---:|---:|---|
| `update()` (CAM's PPO + world-model loss) | 63.8 | 74 % | 12.8 s per update of 2,048 transitions; the first is a FLOP-calibration update (exact counting, +20-30 %) |
| `act()` | 14.2 | 17 % | 70 ms per step = 1.1 ms per decision; codec features 0.5 s of it |
| `VecEnv.step` (simulator) | 2.6 | 3 % | about 3 ms per step after JAX compilation |
| checkpoints (`save_checkpoint`, 4 harness + 1) | 1.7 | 2 % | 0.34 s per 102-335 MB checkpoint; log-spaced, so negligible at 1e6 |
| `observe()` | 1.2 | 1.4 % | consequence half, per-actor records |
| harness bookkeeping, run record, provenance | 2.2 | 2.6 % | |
| `layout.split`, episode / trial resets | 0.06 | < 0.1 % | |

### 2.2 One update (fixed snapshot, median 11.7 s)

| part | s | |
|---|---:|---|
| replay forward: perception of 1,024 observations x 4 minibatches | 2.5-2.8 | set transformer, 114 tokens (1 family, 1 empty token slot, 11 numbers, 1 empty entity slot, 100 image cells) |
| replay forward: goal encoding (1,024 empty goals per minibatch) | 0.12 | |
| replay forward: `collate` of the stored features | 0.04 | numpy -> torch |
| replay forward: 32-step recurrent loop (GRU belief, memory attention, skills, pointer policy, value, world model, memory write) | 0.8-0.95 | 32-row minibatches: about 100 small ops per step |
| backward: recurrent loop | 1.4 | of which 0.5 s dense gradients of the 65,536 x 128 action-label table |
| backward: perception | 5.9 | |
| GAE, Adam (25.5 M parameters, 4 steps), gradient clipping, statistics | 0.4 | Adam 0.28 s, clipping 0.06 s |

Operator level (torch profiler, steady update, self CPU 11.2 s): matrix products (`mm`, `addmm`, `bmm`) 4.9 s (44 %),
CPU flash attention forward + backward 1.4 s (12 %), memory traffic (`copy_`, `add_`, `fill_`, `add`) 2.7 s (25 %),
layer norm / GELU / ReLU 0.6 s (5 %), bias-gradient sums 0.3 s, Adam 0.3 s, the rest about 1 s (small ops of the loop,
autograd bookkeeping). The memory traffic came from three places:

1. **torch's multi-head-attention plumbing** in training mode: the packed q / k / v projection is split by a
   contiguous [3, L, B, E] copy and three selects; the backward zero-fills a [3, L, B, E] tensor for each select
   (3 x 270 MB per layer and minibatch), adds them, and copies through reshapes ([114, 4096, 48], [114, 1024, 3, 192]);
   about 1.3 s per update;
2. **the two hash tables** (`perc.emb` 65,536 x 192, `act_emb` 65,536 x 128): every use returns a dense, zero-filled
   gradient (8 uses of the 50 MB table and 32 uses of the 34 MB table per minibatch) and autograd adds them one by one;
   about 0.6 s per update;
3. **layout changes** between the encoder's (batch, token) rows and the attention's (token, batch) rows, residual
   adds and their gradient accumulations: inherent to the kernels' layouts (section 3.4).

### 2.3 Acting (64 actors, about 70 ms per step)

The encoder runs torch's inference fast path (`_transformer_encoder_layer_fwd`): matrix products about 39 %, its
masked softmax 19 % (7 ms per call for 64 x 4 x 114 x 114 scores), copies 13 % (mostly two full clones of every actor's
state per decision: 12.7 MB each), the rest small ops and Python.

### 2.4 The directive's list (section 5)

| cost | where | share of wall (64 actors) |
|---|---|---:|
| observation encoding (codec, featurize, collate) | `ObsCodec.features`, sl `collate` | < 1 % |
| neural inference (acting) | `act()` | 17 % |
| attention | flash attention in the update (12 % of it); masked softmax at act time | about 12 % |
| recurrent state updates, world-model prediction | the replay loop (forward + backward) | about 14 % |
| optimiser / PPO update | `update()` total; Adam + clipping alone 3 % of it | 74 % |
| Python dispatch | mostly the replay loop's small ops; adapter and harness Python 2-3 % | in the above |
| simulator interaction | `VecEnv.step` | 3 % |
| framework conversions (jax -> numpy -> torch) | `layout.split`, codec, collate | < 1 % |
| checkpointing | 0.34 s per checkpoint | 2 % here, < 0.1 % at 1e6 |
| telemetry | FLOP counting on calibration updates (1 in 16), run record | about 1.5 % |

## 3. Optimisations

### 3.1 Exact: hash-table gradients without dense per-use temporaries (`learners/cam/fastpath.py` `ExactEmbedding`)

Each use computes its per-row sums with the same kernel torch uses (`aten.embedding_dense_backward`, on the compacted
rows, so the order of additions within a row is the same and starts from +0) and adds them into one accumulator in
the order in which autograd would have added the dense gradients (the custom backward runs exactly where torch's
`EmbeddingBackward` would). Rows that a use does not touch get +0.0 in torch's sum, which is the identity for every
value that can occur there (a sum that starts from +0 is never -0.0). The accumulator becomes `weight.grad` at the
end of the backward pass (autograd engine callback), as `AccumulateGrad` would set it; an existing gradient is added
in place, as `AccumulateGrad` does. Saves about 0.5 s per update.

### 3.2 Exact: attention in-projection split (`fastpath.py` `ExactMHA`, `_SplitPacked`)

One autograd Function produces torch's q / k / v values and its backward writes each incoming gradient straight
into the packed [L, B, 3E] gradient that torch's reshape would have produced. For the pooling attention's
batched-matmul path it makes the same contiguous copy, selects and view / transpose chains as torch (same strides). For
the self-attention's scaled-dot-product path it returns strided [B, H, L, hd] views of the projection itself and skips
torch's contiguous [3, L, B, E] copy: the CPU flash-attention kernel's outputs and input gradients are bit-identical
for both stride patterns (tested at the unit level and on the full configuration). torch's backward sums three
zero-filled select gradients, which maps -0.0 to +0.0 and changes nothing else; the fast backward adds 0.0 once to
reproduce that (masked keys do produce -0.0 gradients; tested). Masks, projections, scaled-dot-product attention, the
pooling attention's baddbmm / softmax / bmm path and the output projection are torch's own calls, line for line
(`_mha_exact` mirrors torch 2.14.1's `multi_head_attention_forward` for CAM's two call patterns). Saves about
0.9 s per update.

Both are installed by `fastpath.install(model)`, which swaps the Python class of the already-built module instances
(`perc.emb`, `act_emb`, the two encoder layers' `self_attn`, `perc.pool`) for subclasses that override `forward`
only: same Parameter objects, same state_dict keys, same parameter order for Adam. Without grad or in eval mode
(acting, bootstrap values, `predict_action_effect`) the subclasses call torch's original forward. `install` refuses a
torch build other than 2.14.1+cpu (`VERIFIED_TORCH`) unless forced, because the equivalence is a property of
torch's formulas and kernels.

### 3.3 Exact: act-time state sharing (`cam_adapter.py`, `impl == "fast"`)

* `_decide` kept two full clones of every actor's state per decision (`raw` for rolling back inactive actors, `pre`
  for chunk starts), 25 MB per step at 64 actors. No tensor of an actor state is ever written in place
  (`apply_resets` / `reset_rows` / `clear` replace dictionary entries with new tensors, `step_belief` returns a new
  dictionary, `write_memory` writes into its own clones), so references carry the same values.
* The inactive-slot rollback cloned the whole state again; it now restores the rows in place in `write_memory`'s
  fresh outputs (a tensor sharing storage with the saved state would be copied first).

### 3.4 Tried, rejected or not pursued

| idea | outcome |
|---|---|
| fewer threads (4 on 4 physical cores) | not bit-identical to 8 threads (the update's parameters differ); 7-14 % slower on this lane. Threads are part of a run's numerical identity, like the seed |
| 8 threads on 4 logical CPUs | bit-identical to 8 threads on 8 CPUs, but 2.2x slower (oversubscription): never set `threads` above the CPUs a run gets |
| the same for the pooling attention (batched matmul) | its k / v cannot be views of the projection (bmm needs a single batch stride); 75 ms per update; kept |
| parallel masked softmax at act time | a Python re-implementation of torch's encoder fast path (`_transformer_encoder_layer_fwd`) was bit-identical, also with the masked softmax computed in batch chunks on a thread pool; but torch's masked softmax already uses all threads, so the chunks gained nothing; dropped |
| skip the unused last slot-GRU step, cache per-step label ids, re-implement sl's replay loop | well under 1 % each; the loop's ops must stay identical for exact gradients, so the saving is interpreter overhead only |
| fused Adam (`fused=True`) | Adam is 2.5 % of an update; the fused kernel's rounding is not guaranteed equal, and it changes the optimiser's saved parameter groups; not done |
| torch.compile, bf16 | not bit-identical; this CPU (Xeon Gold 6330) has no bf16 or AMX units; not done |
| sparse embedding gradients | not bit-identical (cam-2); superseded by 3.1, which keeps the dense result exactly |
| layouts of the remaining copies (encoder rows (B, L) vs attention rows (L, B)) | inherent: the weight-gradient products sum over rows, so their row order fixes the reduction order |

**No tolerance-level variant.** The remaining cost is genuine arithmetic of CAM's architecture: about 1.17 GFLOP per
learned transition (two epochs of exact recurrent replay through the transformer). Tolerance-level options on this
CPU (compiler fusion, a different attention kernel, fused Adam) would recover perhaps 10-20 % at the price of a
separately registered variant and its behavioural-equivalence study; the lead can request one. Changing the thread
count is a configuration choice, not a variant: it changes bits but not the algorithm.

## 4. Equivalence evidence (reference vs fast)

* **Tests** `tests/test_cam_perf.py` (16, CPU):
  * end to end through the object-path step with updates every step: CAM-baseline, CAM-no-world-model,
    CAM-no-episodic-memory, CAM-no-skills, CAM-no-adaptation (small configuration, every other step one actor marked
    inactive so the rollback runs): identical actions at every step, identical update metrics (sl's replay mismatch,
    KL, losses), parameters after every update, a checkpoint after every step, counters and final checkpoint bytes;
  * slot grammars (v2 sequential, v4 sequential with symbols): the action-label table is used several times per step;
  * exact FLOP-counting mode: identical counts; checkpoints load across implementations and save identically;
  * the full CAM-baseline configuration (25.5 M parameters) on two Family A worlds through one complete update;
  * units against torch: `ExactEmbedding` (repeated rows, padding rows, rows shared between uses, a use that never
    reaches the loss, two backward passes into an existing gradient) and `ExactMHA` (both patterns, key padding,
    eval and no-grad paths), the -0.0 behaviour of the split backward for both paths, and the stride invariance of
    CPU flash attention that the SDPA path relies on, bit for bit (`view(torch.int32)`);
  * `install` keeps parameters, order and state_dict keys; refuses an unverified torch.
  * With `impl="fast"` the default, the 28 tests of `tests/test_cam_adapter.py` and `tests/test_cam_adapter_vendor.py`
    (exact replay mismatch, checkpoint round trips, frozen evaluation, trial resets, FLOP modes, end to end through
    ObjectRunner + FrozenEvaluator) run on the fast path and pass.
* **Fixed snapshot, full configuration, Family A** (`bench/cam_perf_update.py`,
  `bench/results/cam_perf_20261208_update_ab*.json`): with the first and with the final fast path, 5 + 5 alternating
  updates each, and 3 + 3 under glibc malloc: all 26 checkpoints sha256 `4b3d93cdcb18ede7...`, parameters
  `ea86b3f66dc8ef76...`, replay mismatch 3.96e-8 in every run.
* **Harness runs** (`bench/cam_perf.py`, ObjectRunner, separate processes, 201 steps, 12,528 transitions, 5 updates):
  identical action hashes at all 201 steps, parameters after all 5 updates, all 4 harness checkpoints and the final
  checkpoint (`ac983c3b...`), counters.
* **Lockstep runs** (`bench/cam_perf_ab.py`): 64 actors, 300 steps, 18,577 transitions, 8 updates, twice (first and
  final fast path): identical at every step and update, final checkpoint `6ecfbcb9...` for all four learners;
  128 actors, 200 steps, 24,981 transitions, 5 updates: identical.
* **Reproducibility across processes**: every scaling run with the same seed and thread count ended with the same
  checkpoint sha256, on any CPU set (section 6).

## 5. Throughput before and after (64 actors, 8 threads, lane 32-35/88-91)

| measurement | reference | fast | ratio |
|---|---:|---:|---:|
| one update from the fixed snapshot (2,048 transitions, 4 gradient steps), median of 5 alternating, final fast path | 13.17 s | 11.56 s | 1.14x |
| the same with the first fast path (before the SDPA-view change), another hour | 11.70 s | 10.45 s | 1.12x |
| CPU seconds of one update (first fast path) | 93 | 83 | |
| lockstep harness run, steady state (updates 2-8, 15,770 transitions), final fast path | 137.0 /s | 154.7 /s | 1.13x |
| same run, whole (18,577 transitions incl. the calibration update) | 134.7 /s | 152.3 /s | 1.13x |
| same run: seconds per update / acting seconds | 13.25 / 23.3 | 11.52 / 22.0 | 1.15x / 1.06x |
| separate-process ObjectRunner runs (12,528 transitions, run record and checkpoints; first fast path) | 145.8 /s | 150.1 /s | 1.03x, within run-to-run noise |
| CPU seconds per 1,000 transitions (same runs) | 51.6 | 50.2 | |
| peak RSS (same runs) | 4.48 GB | 4.23 GB | |

Absolute rates moved by up to 7 % between hours (the socket is shared); only the in-process ratios are comparable.
History on the same kind of lane: c6/cam-1 58 /s -> c6/cam-2 112-121 /s (tcmalloc, calibrated FLOP accounting,
CAM_ADAPTER 9.1; default v1 world) -> c6/cam-3 `impl="fast"` 150-155 /s (Family A, which uses the same v1
observation and action layout).

**128 actors** (64 worlds; one update per about 4,100 transitions, 8 gradient steps; lockstep run, 200 steps,
24,981 transitions, 5 updates, `bench/results/cam_perf_20261208_lockstep_ab_128a_s0.json`): bit-identical at every
step and update; steady 141.3 -> 157.4 /s (1.11x), whole run incl. the calibration update 128.4 -> 154.7 /s (1.20x);
28.5 -> 25.4 s per update. Throughput per transition is nearly independent of the actor count (64 or 128), because
the update's cost per learned transition is fixed by the algorithm.

**Allocator.** Without tcmalloc (glibc malloc) one update from the snapshot takes 21.7 s (reference) and 17.4 s (fast,
1.25x), with the same checkpoint sha256 as under tcmalloc: the allocator changes speed, never bits. Keep tcmalloc.

## 6. Scaling with CPUs

Family A, 64 actors, `impl="fast"`, tcmalloc, `bench/cam_perf.py` (8,448 transitions: one FLOP-calibration update and
three steady updates; "steady" = from the end of the first update to the end of the last). Lane 32-35/88-91: logical
CPU N and N+56 are hyperthreads (HT) of one physical core. Same-thread-count runs end with the same checkpoint sha256
whatever the CPUs (last column), so placement never changes CAM's numerics; the thread count does.

| CPUs (logical) | physical cores | torch threads | steady transitions/s | s per update | ms per act step | final checkpoint |
|---|---:|---:|---:|---:|---:|---|
| 32 | 1 | 1 | 44.0 | 38.6 | 226 | c688b335 |
| 32, 88 | 1 + HT | 2 | 46.9 | 36.2 | 211 | 48a85b32 |
| 32, 33 | 2 | 2 | 77.9 | 21.4 | 131 | 48a85b32 |
| 32, 33, 88, 89 | 2 + HT | 4 | 76.9 | 21.9 | 130 | 3a4ac47f |
| 32-35 | 4 | 4 | 124.4 | 12.9 | 83 | 3a4ac47f |
| 32-35, 88-91 | 4 + HT | 4 (unpinned) | 100.7 | 16.0 | 108 | 3a4ac47f |
| 32-35, 88-91 | 4 + HT | 8 | 141.3 | 11.3 | 76 | 9369d64b |
| 32-35 | 4 | 8 (oversubscribed) | 64.0 | 26.2 | 168 | 9369d64b |

Repeats with the same seed (same final checkpoints, so the runs are reproducible): 4 + HT / 8 threads 144.3 /s, 4 cores
/ 4 threads 121.9 /s, 2 + HT / 4 threads 77.6 /s (within 2-3 % of the first runs). OpenMP thread binding
(`OMP_PROC_BIND=close OMP_PLACES=threads`, 8 threads on 8 CPUs) gave 142.1 /s, no gain, same bits.

**Several runs per lane** (`bench/results/cam_perf_20261208_scaling.json`, "packing"; runs started together, each
with its own seed; the per-run rates match the same configuration run alone within 3 %):

| layout on 32-35 / 88-91 | per run | aggregate | vs one 8-thread run |
|---|---:|---:|---:|
| 1 run, 4 cores + HT, threads 8 | 141-144 /s | 141-144 /s | 1.00x |
| 2 runs, 2 cores each, threads 2 | 77.4, 78.3 /s | 155.7 /s | 1.09x |
| 2 runs, 2 cores + HT each, threads 4 | 77.4, 76.9 /s | 154.3 /s | 1.08x |
| 4 runs, 1 core + HT each, threads 2 | 45.3-45.9 /s | 182.1 /s | 1.27x |

Peak RSS is 4.1-4.4 GB per run, so four runs need about 17 GB.

* **Physical cores, not hyperthreads.** Doubling physical cores at a fixed thread count roughly doubles throughput
  (2 -> 4 cores: x1.6-1.8); a hyperthread sibling adds 0-14 %. More threads than CPUs halves throughput; fewer threads
  than CPUs on HT pairs lets the OS stack two threads on one core (-19 % vs pinned to separate cores).
* **Amdahl fit** (threads = physical cores P, no HT; 1 / throughput = s + p / P, fitted on P = 1, 2, 4 within 0.5 %):
  s = 3.10 ms and p = 19.6 core-ms per active transition. The part that does not scale is 39 % of the time at 4 cores,
  56 % at 8 and 69 % at 14: per update 4.2 s (the 32-step replay loop's small ops, memory-bound copies / adds, Adam),
  per act step 36 ms (encoder fast path parts that do not scale, small ops, Python).
* **4 vs 8 vs 14 logical CPUs** (one run, 64 actors):

  | lane | estimate | how |
  |---|---:|---|
  | 4 logical = 2 cores + HT, threads 4 | 77 /s | measured |
  | 8 logical = 4 cores + HT, threads 8 | 141-155 /s | measured (this table; lockstep run of section 5) |
  | 14 logical = 7 cores + HT, threads 14 | about 190 /s | fit: 170 /s at 7 cores x HT factor 1.14 |
  | 14 logical on 14 distinct cores (siblings used by others, like WS-EXP's 40-47 + 106-111), threads 14 | about 220 /s | fit, assuming the siblings' load does not slow the cores |
  | threads 8 on 8 distinct cores (numerics identical to every 8-thread run) | about 180 /s | fit |

  The 14-CPU rows are extrapolations; they could not be measured inside this lane.
* **Sizing.** Throughput per core falls with cores per run (44 /s on 1 core, 39 /s per core on 2, 31 on 4, an estimated
  22 on 8 and 16 on 14), so for many seeds the efficient use of a lane is several concurrent runs with few cores each
  (four single-core runs give 1.27x the transitions of one four-core run, table above), and one run on many cores
  only when wall time per seed matters. Example at the 8-thread rate of about
  150 /s: 1e6 transitions in about 1.9 h, 3e6 in 5.6 h, 1e7 in 18.5 h per seed. Peak RSS is 4.1-4.3 GB per run.

## 7. Using it

* `impl="fast"` is the default of `CamAdapter`; `CamAdapter(variant, impl="reference")` runs the c6/cam-2 code path
  (audits, equivalence tests). `impl` is a constructor argument, not configuration: checkpoints are interchangeable
  between implementations and byte-identical, so runs can switch at any checkpoint.
  `describe_architecture()["implementation"]` records it in the run record.
* Keep `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4` (CAM_ADAPTER 9.1). Set `threads` to the
  logical CPUs a run gets, never more (oversubscription halves throughput), and record it: it is part of a run's
  numerical identity, like the seed. On hyperthread pairs, prefer threads = logical CPUs (unpinned threads = physical
  cores lets the OS stack two threads on one core).
* Reproduce: `bench/cam_perf_update.py snapshot` then `time --impl reference,fast`; `bench/cam_perf_ab.py`;
  `bench/cam_perf.py` + `bench/cam_perf_compare.py` (commands in each file's docstring).

## 8. Open issues; verified versus assumed

**Open issues**

1. **Chunk staleness (adapter design, not changed here; for the lead / WS-CAM).** The adapter collects per-actor
   32-step chunks and updates when as many complete chunks exist as actors (CAM_ADAPTER 3.5). Once agents die, actors
   fall out of phase and open chunks carry across updates. Measured on Family A (64 actors, seed 0,
   `bench/results/cam_perf_20261208_chunk_staleness.json`): updates 1-4 have no stale chunk and sl's replay
   `mismatch` is 3.8e-8 to 5.5e-8; from update 5 on, 54-63 of 64 chunks began before the previous update (up to two
   updates back) and `mismatch` is 0.07-0.13. PPO's ratio still uses each step's behaviour log-probability, so the
   update remains a valid (partly off-policy) PPO update, but (a) `mismatch` stops being a test of exact replay after
   the first deaths, (b) KL early stopping (target 0.05) sees the staleness, and (c) this differs from sl's lock-step
   segments. Identical in both implementations.
   **Resolved on c6/cam-4 (WS-CAM, defect C6-CAM-1):** that behaviour is now adapter 5.0, selectable only to
   reproduce the Phase 2 pilot. The default adapter 6.0 collects epoch-aligned segments, and sl's replay is exact at
   every update (CAM_ADAPTER.md 3.5).
   * The measurements in this document ran 5.0's collection. On these runs it is identical to 6.0 up to the first
     death.
   * fast == reference holds under 6.0 as well (tests/test_cam_perf.py now runs 6.0;
     tests/test_cam_adapter_chunks.py adds forced deaths).
2. Two tests of `tests/test_discovery_disc.py` (`test_capability_predictor_reports_unavailable`,
   `test_object_path_runs_frozen_and_counts_no_learning`) fail on the base commit 4ae05cd9c itself (a test double
   lacks `set_evaluation_mode`); the newer feat passes them. Not related to CAM.
3. The remaining time is CAM's own arithmetic plus non-scaling small operations. Further exact gains would need
   changes to torch's kernels; larger ones need a registered variant (section 3.4) or many concurrent runs.

**Verified** (on this machine): bit-identity of `impl="fast"` in the tests and runs of section 4; the profiles and
throughputs of sections 2, 5 and 6 as development measurements with the stated noise; that the thread count changes
the bits and the CPU placement and the allocator do not; that concurrent runs on one lane keep their isolated rates.

**Assumed**: that the equivalence holds for configurations not exercised (v3 parallel symbols with the full
configuration, CAM-trial-objective, harness-driven multi-episode trials, other torch builds, which `install` refuses),
because the replaced code paths are the same as in the tested ones; that the 14-CPU figures of section 6 follow the
measured per-core scaling (they could not be measured inside this lane); that other lanes' load did not bias the
in-process ratios (both implementations ran interleaved).
