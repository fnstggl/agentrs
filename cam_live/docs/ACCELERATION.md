# ACCEL — learning acceleration of CAM Live's continual neural learning (workstream C, 2026-12-01/02)

Branch `feat/cam-accel` (worktree `/workspace/agentrs-wt-accel`). Code: `src/cam_live/credit/learner.py` (switches
below, phase timing in every slow step's journal line), `src/cam_live/credit/providers.py` (`_ReturnCache.pass_memo`,
COCOA's `sensitivity_key`), `src/cam_live/nn/backbone.py` (`deferred_embedding_grad`, `embedding_vjp`, `cache_state` /
`restore_cache_state`, cache dedup), `src/cam_live/config.py` (operational backbone options); tools
`scripts/accel_profile.py` (full-size slow steps offline on a copy of a live run's learner state),
`scripts/accel_preamble.py` (the learn call's phases before its first update), `scripts/accel_parity.py`,
`scripts/accel_rejections.py`, `scripts/accel_summary.py`; tests `tests/credit/test_accel.py` (9 parity tests).
Nothing here changes the live deployment: every switch is off by default. Raw results: `docs/evidence/ACCEL/`
(`results_main.jsonl` and `results_run2.jsonl`: one line per slow step and variant; `parity_*.json`; `preamble.json`;
run logs; `rejections_live_runs.json`). The checkpoint copies and per-provider gradient dumps they came from were
deleted afterwards (disk space; ~13 GB).

**Summary.** (1) The learn calls of ~20 min in live run 8 were not slow updates but the eligibility refresh, which
decoded the whole closed lifetime once per record and estimator: an exact memo takes that phase from 1304-3007 s to
18 s (section 4). (2) Slow adapter steps (6-8 min offline) are dominated by held-out validation (~80 %: re-embedding
every validation text after the adapter change, at ~1.2 k tokens/s); exact restructurings remove the wasted work
around it (1.22x on the step under equal load, plus ~3 min of re-embedding avoided after every rejected step).
(3) Slow steps are rejected because the adapter update has been pure sign descent since run 8's first rollback emptied
the adapters' AdamW state: every one of 21.17 M coordinates moves by lr whatever its gradient, and the guard's
world-model verdict is decided by the sign of noise coordinates; the same step along the gradient direction lowered
the main adapter objective's held-out loss by ~0.037 nats/word (reproduced) where the sign step did nothing.
(4) Scaling with the lifetime (section 8, branch `feat/cam-accel-scaling`): every record write scanned the whole
eligibility table (O(store) per write, O(lifetime x store) per pass); with an index and five other exact switches (all
off) a learn call at 10 k records is ~2x cheaper and closure 4-6x; COCOA's credit over a matured lifetime stays
quadratic in time and memory (not exactly fixable: an operator decision).

## 1. What the live learner spends its time on (live runs 8 and 9, read-only)

* **Slow adapter steps** (run 8, 06:33-16:35 UTC; run 9, 23:31): 4-11 min of the learn call each (run 8: the gap from
  a slow row to the next learner row 517-657 s; run 9's first: learn call 199.6 s = collect 96.4 s + readers 4.8 s +
  ~95 s of held-out validation before/after, probe and hashes).
* **The "~20-minute slow updates" from 19:36 in run 8 were not slow updates.** No slow step ran after 16:35. From
  19:16 every learn call spent 1029-1287 s *before its first frequent update* (between the LCL per-decision steps and
  the frequent update's record; no event in between), at the moment a verified objective outcome (19:14:20) made the
  `evaluator` provider eligible and `cocoa` / `rudder` left the frequent losses. That phase is credit assignment /
  eligibility (`ContinualLearner.learn` before `_frequent_update`): measured, it is `refresh_eligibility` (section 4).
  Over the last 3.5 h of run 8, 13 learn calls spent ~4.1 h in it.
* Frequent updates and LCL's per-decision steps: 2-6 s each.

## 2. Why slow steps are rejected (all live runs, `scripts/accel_rejections.py`)

18 judged slow steps, 5 accepted, 13 rejected. Vetoes by class (a step can have several):

| class | vetoes | providers |
|---|---|---|
| significant and material (d > 2 SE and > 1e-3 of the loss) | 13 | world_model 7, world_model_adapters 3, lcl 3 (loss ~1e-6: relative size uninformative) |
| immaterial (< 1e-3 of the loss, above the tolerance) | 10 | fast_prior 5, cocoa 4, rudder 1 |
| degenerate noise estimate (paired SE exactly 0 over 2 chunks) | 3 | cocoa 3 |
| within noise but above the legacy absolute cap 0.01 | 2 | bridge_grounding 2 |

Sole blocker of a step: world_model 2, cocoa 2, fast_prior 1. Run 9's first step (23:31): cocoa alone, +2.6e-4
(2.8e-4 relative) against a tolerance of 9.3e-5, with **no protection computed for cocoa** (its sensitivity found no
matured unit among the batch's records).

Mechanisms found:

1. **COCOA's held-out evidence is one measurement counted as several.** Its loss on a sub-batch depends only on the
   credit units of the sub-batch's records (it encodes their trajectories itself). With 2 held-out records from one
   held-out segment, the guard's two chunks are the same number: paired SE = 0, tolerance at the 1e-4 floor.
2. **The adapter update is sign descent.** At `ckpt_00000288` the adapters' AdamW holds **no state** (0 of 20.6 M
   parameters; every earlier live run's final checkpoint had 169 MB of adapter moments). Promoted checkpoints keep no
   optimizer state, and run 8's two rollbacks to them (12:15, 17:24) restarted every AdamW; a rejected step restores
   the empty state, so it stays empty (the reset is deliberate - `credit.checkpoint.promote_learner`: "the moments of
   the refused trajectory do not belong to the restored weights" - its side effect on a group stepped this rarely is
   not). AdamW's first step from empty state is exactly `lr * sign(g)` (+ decoupled weight decay) on every coordinate:
   with N = 21,170,304 adapter parameters (LoRA 13,893,632, bridge 7,276,672) and lr = 5e-5 * 1/16, lr * sqrt(N) =
   0.01438; every slow step after run 8's first rollback applied an update of norm 0.01413-0.01421 (run 9's: 0.01421),
   while run 8's 06:33 step, taken before the rollback with moments present, applied 0.00696. Every coordinate of a
   4-record gradient moves by the same amount, noise coordinates included (section 3, pending: what that costs
   held-out).
3. **Not the truncated adapter graphs.** Training gradients and COCOA's protection pass through the newest 8 context
   items (`grad_last`) while the guard measures the update through all ~256 items of each held-out context. Measured
   (section 3): the held-out gradients with the graph through the newest 8 items and through every item agree to
   0.1-1 % in norm and first-order prediction for world_model, world_model_adapters, fast_prior and content. The older
   items carry almost none of the adapter gradient; widening `grad_last` would not change what the guard sees.

## 3. Rejection experiments on full-size slow steps

Setup: `scripts/accel_profile.py` on a copy of run 8's final state (`ckpt_00000288`: m1601.10, step_scale 1/16, the
empty adapter optimizer), Ornith-1.5-9B over GPUs 2 and 3 (the live two-device pipeline), embedding cache warmed with
every stored decision as in the live process; the slow step draws the same 4 records in every process (the store's
draw counter is checkpointed). Held-out "before" cells are bitwise identical across processes (only bridge_grounding
differs, by 1.8e-7), so the guard's measurement is deterministic; the *update* is not (bf16 backward kernels: the
same step's per-provider gradients differ by ~1 % between two processes).

**Diagnosis of the applied update** (first-order prediction <grad of the held-out loss, delta> for the guard's mean
over chunks; diagnostic only):

| provider | grad_last 8: first order, norm | every item: first order, norm |
|---|---|---|
| world_model | -1.700e-5, 0.08604 | -1.713e-5, 0.08604 |
| world_model_adapters | -1.284e-5, 0.07839 | -1.288e-5, 0.07845 |
| fast_prior | -1.204e-6, 0.003499 | -1.218e-6, 0.003504 |
| content | -3.406e-6, 0.01473 | -3.427e-6, 0.01473 |

(COCOA had no held-out records in this state, so this step was judged without it.)

**The update is sign descent, and that is what the guard measures.** 96.6 % of the 21.17 M adapter coordinates moved
by >= 0.9 lr; the median |delta| / lr is 0.998 (update norm 0.01416 vs lr sqrt(N) = 0.01438). The same step taken in
two processes - identical state and batch, gradients differing by ~1 % (cosine >= 0.9993) - flipped the sign of the
near-zero coordinates (applied updates 7.8 % apart, cosine 0.997) and moved world_model's held-out change from
-0.0002 to +0.0019 (1.85 SE): under sign descent, the world model's verdict is decided by coordinates whose gradient
sign is noise. This is the mechanism behind the 7 world_model vetoes (all after run 8's first rollback but one).

**Other updates from the same state, judged by the same guard against the same "before" cells** (alternatives of the
harness; the delta of the step scaled, or the step's own balanced, projected gradient direction at the step's norm):

| update (norm) | bridge_grounding d (SE) run 1 | run 2 | verdict run 1 / run 2 |
|---|---|---|---|
| applied AdamW step = lr sign(g) (0.0142) | +0.0046 (0.0105) | +0.0049 (0.0144) | accept / accept |
| half of it | (run 1 contaminated, see below) | +0.0029 (0.0048) | - / accept |
| quarter of it | +0.0110 (0.0155) | - | reject (abs cap 0.01) / - |
| balanced gradient direction, same norm | **-0.0361 (0.0140)** | **-0.0387 (0.0170)** | accept / accept |

bridge_grounding carries ~90 % of the step (its gradient norm 7.6 against <= 0.24 for every other provider; the
max_share cap). Along its gradient direction, a step of the size the trust region allows lowers its held-out loss by
~0.037 nats per word (2.3-2.6 SE, reproduced); the sign step of the same norm does not move it beyond noise at any
scale. Backtracking along the applied direction (half, quarter) only shrinks a step that gains nothing.
Contamination note: in run 1 the diagnosis above computed losses with gradients, which moves the world model's
running normaliser, and the alternatives that followed were measured in shifted units (world_model's "half" veto);
the harness now snapshots and restores the running statistics (`_running_state`), and run 2 repeated them cleanly.

Run 2's second step (from the state after step 0) shows the same once AdamW has one step of moments (37 % of the
coordinates at lr, median |delta| / lr 0.81): the applied step lowered bridge_grounding by 0.038 (SE 0.034), the
gradient direction at the same norm by 0.056 (SE 0.045) and world_model by 0.0024 (3.2 SE) against the step's 0.0016.
Over the three comparisons (two states), the gradient-direction step of equal norm was never worse on any judged
provider and was clearly better while AdamW was pure sign descent. This is an optimizer change (section 7: not
integrated; the experiment that would establish it is specified there).

## 4. The learn preamble in the evaluator regime

`scripts/accel_preamble.py` on a second copy of ckpt_00000288 (Ornith on one GPU; the newest 4 records as the plan):

| phase | first call | second call (after a frequent update) |
|---|---|---|
| credit.record_experiments | 0.0 s | 0.0 s |
| credit.assign (RUDDER + COCOA over the closed lifetime) | 43.3 s | 15.1 s |
| **refresh_eligibility** | **3007.4 s** | **1304.1 s** |
| poll | 0.0 s | 0.0 s |

No backbone work at all (0 texts embedded). cProfile: 2880 of 3007 s in `iter_records` <- `store.trajectory` <-
`_ReturnCache.get` <- `HindsightProvider.eligible` / `ReturnDecompositionProvider.eligible`: 574 trajectory loads,
165,025 record decodes (zlib + JSON + `record_from_dict`), for 287 records. Mechanism: once the lifetime is closed
(`objective_outcome` recorded, 19:14:20) its return is computed instead of being reported "still open", but while a
goal-relevant query is outstanding it is not matured, and `_ReturnCache` caches matured returns only - so every
eligibility check of every record of the lifetime, for each of the two estimators, decoded the whole lifetime again
(quadratic in the lifetime's length; live outcomes mature after 6-24 h, so the regime lasts). Fix
(`eligibility_return_memo`, exact): within one eligibility pass each unit's return is computed once
(`_ReturnCache.pass_memo`; the pass writes only eligibility flags, which `trajectory_return` does not read). Measured
on the same store (CPU): a full refresh of all 339 records takes **18.2 s** with 7 return computations per estimator
(332 memo hits each); the written flags are identical (`test_eligibility_refresh_with_the_return_memo_writes_the_same_flags`;
on the real store: section 6). Every learn call runs this pass (`learn` -> `refresh_eligibility(plan.exp_ids)`).

## 5. Exact accelerations (parity verified)

| switch | what it does | parity (debug backbone, float32) |
|---|---|---|
| `slow_deferred_vjp` | gradients w.r.t. canonical embedding leaves through the experiential network per loss and micro-batch; one backbone VJP per loss over the deduplicated texts of the whole step | adapter update after a full slow step: 3e-10 relative; same verdicts, readers and losses (bitwise) |
| `slow_reader_dedup` | readers' sensitivity on records-only chunks (the old code re-encoded every chunk with an adapter graph that COCOA never read), identical chunks (same credit units) once with summed weight | 1e-5 relative |
| `slow_cache_restore` | a reverted step reinstates the embedding cache of the bitwise-restored adapters (content-checked) | cached entries bitwise equal to recomputed ones |

| `slow_validation_reuse` | one held-out validation pass encodes a record set once whichever providers sampled it | every (provider, chunk) cell bitwise equal |
| `backbone.embed_cache_dedup` (operational) | an embedding call stacks each distinct text once on the host and expands on the device (a validation pass looked up 245,618 rows of ~2 k texts) | bitwise |
| `backbone.embed_grad_only_in_grad_mode` (operational) | `embed(with_grad=True)` under `no_grad` returns the value without the with-gradient 9B forward nobody can use (held-out validation re-encoded world_model_adapters' records that way: 512 texts per slow step) | bitwise values |
| `backbone.vjp_batch_tokens` (operational) | tokens per VJP forward (bounds `slow_deferred_vjp`'s memory; 4096 measured) | 1e-5 |
| `eligibility_return_memo` | section 4 | flags identical |

### Full size (Ornith-1.5-9B, GPUs 2+3, copy of ckpt_00000288; one slow step = 4 records, micro-batches of 1)

Profile of the live implementation (`ref`, run 1, light machine load; seconds):

| phase | s | |
|---|---|---|
| held-out validation before | 91.8 | encoder over ~10 providers x 32 records with a warm cache: CPU-bound stacking of cached rows |
| collect (4 micro-batches, 6 losses) | 62.5 | 412 texts / 69.8 k tokens through a with-gradient forward |
| readers | 0.0 | no judged reader in this state |
| held-out validation after | 213.3 | re-embedding 1397 texts / 222 k tokens with the new adapters (174 s at ~1.3 k tokens/s) |
| sampling, hashes, probes, step, projection | 5.3 | |
| total | 372.9 | peak 11.8 / 11.2 GiB |

Matched under the same (heavy, ~120 load average from a concurrent CPU pilot) conditions in run 2, same state and
batch (`ref` repeated after `all3`):

| | ref | all3 = every exact switch + vjp (4096 tokens) | ratio |
|---|---|---|---|
| collect | 72.9 s | 35.4 s (core 15.2 + VJP 20.2) | 2.06x |
| validation before | 145.0 s | 116.8 s | 1.24x |
| validation after | 282.6 s | 255.3 s | 1.11x |
| total | 506.5 s | 414.2 s | 1.22x |
| with-gradient forward | 412 texts / 69.8 k tokens | 0 (52 distinct texts in 12 VJP forwards) | |
| unusable gradient forwards in validation | (included above) | 512 texts skipped | |
| peak GPU memory | 11.8 / 11.2 GiB | 11.7 / 10.7 GiB | |

The re-embedding of the validation texts after the adapter change (~222 k tokens, inherent to judging new adapters)
remains the dominant cost: the canonical embedding forward has a fixed shape per length bucket (1024 tokens, i.e. 2
rows of a 384-token text) so that an embedding never depends on its batch; that keeps the 9B at ~1.2-1.3 k tokens/s.
Raising it changes bf16 rounding of every cached embedding (~1 % relative) and is not an exact change; overlapping the
two pipeline stages across consecutive fixed-shape forwards would be exact (bitwise the same forwards) and is the next
candidate (up to ~1.5x on this phase, the second GPU holds 21 of 32 layers).

`slow_cache_restore` does not show in a step's own time: without it a reverted step leaves the embedding cache empty
and the next decisions re-embed their working set (1397-1493 texts here, ~150-190 s at the measured throughput); with
it the revert took 0.02 s and the following probe was warm (1.6 s). 13 of the 18 judged live slow steps were reverted.

### bf16 parity at full size (per-provider adapter gradients, same state and batch)

| | ref vs ref (two processes) | ref vs all3 |
|---|---|---|
| bridge_grounding (direct path, untouched by the switches) | 1.1 % (cos 0.99994) | 1.3 % (cos 0.99991) |
| world_model / world_model_adapters / content / fast_prior | 0.07-0.2 % | 3.5-4.3 % (cos 0.9991-0.9994) |
| applied update (sign descent) | 6.6 % (cos 0.9978) | 8.0 % (cos 0.9968) |
| step 1 (after one step): bridge_grounding gradient | 60 % (cos 0.80) | 23 % (cos 0.973) |
| step 1: applied update | 40 % (cos 0.921) | 21 % (cos 0.979) |

The bitwise switches change no value. `slow_deferred_vjp` is exact in exact arithmetic (float32 debug backbone: 3e-10
after a whole step) but regroups and re-pads the deduplicated texts, which changes bf16 rounding of the embedding-path
gradients by ~4 % - above the reference's own run-to-run noise on those paths (0.1 %), below its trajectory-level
nondeterminism after one sign-descent step (two reference runs' updates 0.92 cosine apart).

## 6. Matched comparisons

* **Equal update budget, same state and batch** (section 5): verdicts ref / ref / all3: step 0 accept / accept /
  accept; step 1 accept / accept / **reject** (world_model +0.00235 vs tolerance 0.00128, fast_prior +0.00022). The
  two reference runs moved world_model by -0.0016 / -0.0032 at step 1; all3 by +0.0024. Inconclusive for
  `slow_deferred_vjp` (one flip in two steps, within the reference's own trajectory variability but not shown to be
  equivalent).
* **Eligibility memo**: matched on the same machine (CPU), two identical copies of the real store, the same full
  refresh of all 339 records: **1227.7 s without the memo (339 return computations per estimator) vs 18.2 s with it
  (7 per estimator), 67x**; the flags written to the two stores are identical for all 339 records (and 1304-3007 s on
  the GPU copy, section 4). At run 8's rate (13 such learn calls in 3.5 h), ~4 h of learner
  time per 3.5 h of operation become ~4 min: the learner can make ~10x more decisions per hour in that regime
  (decision cycle ~1.5 min + learn ~20 min -> ~1.5 min + 20 s).
* **Slow-step exact set** (cache restore, validation reuse, cache dedup, no-grad skip, reader dedup): no value changes,
  so the learning is the reference's; validation phases 1.11-1.24x faster under equal load, ~3 min of re-embedding
  saved per rejected step, ~4.8 s of wasted reader encoding (run 9) removed.
* Not measured (and not claimed): downstream competence (ServiceLab weights-only evaluation) - it is required only for
  changes that alter learning; none of the integration candidates below does.

## 7. Integration decision

**Status (2026-12-02):** integrated at the run-10 transition (merge 78853ebf9, live 2-GPU config) and made CAM Live's
permanent default (`feat/cam-accel-default` -> `feat/cam-live`): the four learner switches and the two backbone options
default to on in the code (`LearnerSettings`, `BackboneConfig`) and are written out in the canonical
`configs/cam_live.yaml`, which `cam_live_lcl.yaml` and `cam_live_lcl_2gpu.yaml` extend (the 2-GPU file now carries
only its pipeline split). Every configuration, checkpoint restoration (learner settings are not restored from a
checkpoint; the operational backbone options are outside the architecture signature), GPU migration (the one-GPU
configuration extends the same file) and branch built on `feat/cam-live` - the multiscale track included, which
changes none of these files - inherits them; `tests/credit/test_accel.py::test_the_exact_accelerations_are_the_default_and_the_experimental_ones_are_off`
fails if one of them is dropped or an experimental switch is turned on. Run 10 (started 20:51 UTC with the 2-GPU
override, the same values) needs no restart. Verified in the running process: its newest checkpoint's learner
settings have the four switches on and slow_deferred_vjp / slow_reader_fallback off; its slow steps' journal lines
show the backbone options at work (`grad_skipped_texts` 120 and 216) and both reverted steps restoring the cache
(`cache_restores` 1).

**Live measurements, run 10 (first 1.7 h, 25 decisions; measured, not extrapolated):** learn calls median 8.7 s,
maximum 225 s, none above 300 s (run 8 after 19:16: 1029-1287 s each); slow steps 210.9 s and 111.9 s (validation
before 20.0 / 18.3 s, after 40.7 / 44.6 s, collect 107.9 / 39.2 s, readers 40.8 / 8.3 s), both reverted by the guard
(bridge_grounding +0.030 over the 0.01 absolute cap; cocoa +1.3e-4, fast_prior and lcl). Too short to compare
decisions per hour or retained competence with earlier runs; the passive journal now carries what that comparison
needs (every slow line: total_s, timing, backbone_work, consecutive_reverts).

**Integration-ready (exact; recommended):** `eligibility_return_memo` (the largest effect: the ~20-min learn calls),
`slow_cache_restore`, `slow_validation_reuse`, `backbone.embed_cache_dedup`, `backbone.embed_grad_only_in_grad_mode`,
`slow_reader_dedup`, and the journal fix (each slow step's line now carries `total_s`, `consecutive_reverts`, phase
`timing` and `backbone_work`; before, `total_s` / `consecutive_reverts` were added after the line was written). They
change no stored state format (two operational backbone options, excluded from the architecture signature; learner
settings are read from the config) and need no restart as a new agent: a config change at a run transition.

```yaml
backbone:
  embed_cache_dedup: true
  embed_grad_only_in_grad_mode: true
credit:
  learner:
    eligibility_return_memo: true
    slow_cache_restore: true
    slow_validation_reuse: true
    slow_reader_dedup: true
```

**Not integrated (research, section 8):** `slow_guard_unit_chunks`, `slow_guard_paired_draws`, `slow_guard_evidence`
(record only), `slow_reader_fallback`.

**Not integrated:** `slow_deferred_vjp` (2x faster gradient collection, peak memory below the reference with
`vjp_batch_tokens: 4096`, exact in exact arithmetic, but bf16 gradients ~4 % apart and one verdict flip in two matched
steps: inconclusive, so not evidence of preservation); `slow_reader_fallback` (algorithmic, untested at full size: no
judged COCOA in this state).

**Rejection cause and the recommended next experiment (not integrated, an optimizer change):** the slow step's
AdamW runs from empty state (rollbacks reset it, reverts keep it empty), so every update is lr * sign(g). Candidates:
(a) keep the adapter group's moments through a rollback when the adapters themselves were not changed since the
promoted checkpoint (all slow steps reverted: the moments still belong to the restored weights); (b) take the slow
step along the balanced, projected gradient with the trust region's norm (lr * sqrt(N) * step_scale), which the
same guard accepted in 3 of 3 comparisons with a held-out gain of the main adapter objective of ~0.037 nats/word where
the sign step gained nothing. Establishing (b) needs a matched multi-step run (>= 20 slow steps from the same
checkpoint, sign vs gradient direction, identical batches; acceptance rate, held-out losses at the end, retention
metrics) and the ServiceLab weights-only evaluation of `scripts/sl_accept.sh` on both end states.
Guard findings for the operator (not changed): COCOA's paired SE is 0 whenever its held-out records share one credit
unit (its chunk losses are copies of one number), which puts its tolerance at the 1e-4 floor; bridge_grounding was
vetoed twice within noise by the legacy absolute cap (0.01 nats, paired SE 0.02-0.06).
## 8. COCOA / RUDDER held-out evidence (workstream item 3; branch `feat/cam-accel-cocoa`, CPU only)

Switches (`LearnerSettings`, all **off**; `tests/credit/test_accel_cocoa.py` checks the defaults and every canonical
config): `slow_guard_unit_chunks` (from `feat/cam-accel`: chunks hold whole credit units, at most one chunk per unit),
**`slow_guard_paired_draws`** (new: each held-out cell's random draws - COCOA's subsample of `max_pairs` = 512 pairs -
come from a seed of the cell's own, identical before and after the step; the global RNG is left untouched) and
**`slow_guard_evidence`** (new, record only: no tolerance, no verdict changes). With `slow_guard_evidence` every
provider's verdict carries `evidence` = {`noise_estimate`: "independent" | "correlated" (chunks of a unit-level provider
share credit units: copies or overlapping functions of the same units) | "none" (one chunk / one unit); `units`,
`chunks_share_units`, `distinct_chunk_unit_sets`, `units_trained_on` (held-out units the provider itself trained on);
`t`, `t_critical` (one-sided Student t at the guard's own level Phi(z), n - 1 dof: 13.97 for 2 chunks, 4.53 for 3,
2.43 for 8), `significant`; `veto_basis`: **"demonstrated_degradation"** (independent and significant) /
"rise_not_significant" (independent, above a cap, the floor or z SE but not significant) /
**"insufficient_independent_evidence"** (correlated or no noise estimate)} and the guard record `veto_basis`
{provider: basis} and `degradation_demonstrated`. Tools: `scripts/accel_cocoa_guard.py` (controlled cases),
`scripts/accel_cocoa_live.py` (CPU reconstruction of the live guard samples), `scripts/accel_profile.py --guard-alt`
(GPU replay, 8.6). Evidence: `docs/evidence/ACCEL/cocoa_*.json`.

### 8.1 What COCOA's held-out evidence was in the live runs (CPU reconstruction, read-only copies of the stores)

`accel_cocoa_live.py` rebuilds the guard's sample of every historical COCOA / RUDDER verdict (held-out records whose
credit unit was matured at the step's time, drawn with the store's own `sample`); 41 of 42 entries reproduce the
logged chunk count and SE-0 pattern (the exception: RUDDER 12-02 19:14).

* Runs 5-10, every n = 2 verdict: **one unit**, `discord-100-live#seg00000` (the first segment keeps the record
  split): 2 held-out records of a segment that COCOA and RUDDER **train on** (it is in their `trained_objectives` at
  every run start checked: runs 7, 8, 9, 10). Their "held-out" loss there was an in-sample loss of a training unit.
* Run 8, 12:19-16:35: 3 units, 34 records (seg00000: 2, seg00002: 16, seg00009: 14); runs 9-10 at n = 8: 2 units
  (seg00000: 2, seg00002: 16). seg00002 / seg00009 are genuinely held out.
* COCOA's loss per segment covers 117-124 pairs (deterministic). Once an objective closes its lifetime becomes one
  unit: run 9's after 12-02 20:32 had **2014 pairs**, so its held-out loss is a random 512-pair subsample drawn from
  the global generator at every evaluation - "paired" before / after cells would be different subsets. No slow step
  was judged in that state (both closures came after the run's last slow step), but the next closure produces it.

### 8.2 Controlled cases: known unit effects (debug lab, 400 replications per row)

A judged unit-level loss whose chunk loss is the mean over the chunk's units of base_u + s_u x(theta) (COCOA's loss is
a function of its chunk's units); held-out sample with the unit / record structure of each row; s_u ~ N(mu, 1) redrawn
per replication (mu = 0: the population of units is not degraded, any "significant rise" is a false statement about
new units); adapters moved by a fixed step; legacy rule, z = 2, 8 chunks. **SE cal.** = reported RMS SE / actual
spread of d over replications (1 = calibrated). `cocoa_guard_stats.json`.

| held-out sample | record chunks (live): SE cal. / veto rate mu=0 / mu=+1 / mu=+3 | unit chunks: n / SE cal. / veto mu=0 / +1 / +3 / t-significant mu=0 / mu=+3 |
|---|---|---|
| 1 unit x 2 records (live n = 2) | SE 0 always / 0.41 / 0.78 / 1.00 | 1 / - / 0.41 / 0.78 / 1.00 / 0 / 0 (all vetoes "insufficient") |
| 2 units: 2 + 16 records (runs 9-10) | 0.13 / 0.40 / 0.84 / 1.00 | 2 / 0.95 / 0.15 / 0.50 / 0.94 / 0.025 / 0.27 |
| 3 units x 6 | 0.35 / 0.28 / 0.87 / 1.00 | 3 / 1.01 / 0.08 / 0.51 / 1.00 / 0.022 / 0.74 |
| 8 units x 4 | 0.45 / 0.19 / 0.99 / 1.00 | 8 / 1.04 / 0.05 / 0.81 / 1.00 / 0.030 / 1.00 |
| 16 units x 2 | 0.68 / 0.12 / 0.99 / 1.00 | 8 / 1.01 / 0.05 / 0.97 / 1.00 / 0.033 / 1.00 |
| 16 units x 1 (independent records) | 1.04 / 0.04 / 0.98 / 1.00 | 8 / 1.04 / 0.04 / 0.98 / 1.00 / 0.022 / 1.00 |

* Duplicated units make the record-chunk SE 32-100 % too small, and the guard vetoed 12-41 % of steps that degrade
  nothing (vs 4 % with independent records). Unit chunks are calibrated (0.95-1.04) and cut those false vetoes to
  5-15 % (one unit stays at 41 %: fail-closed at the floor); the t-based label stays at its nominal 2.3 % (2.2-3.3 %).
* Real degradation is still caught: at mu = +3 sd unit chunks veto 94 % (2 units) and 100 % (>= 3 units); at +1 sd,
  50 / 51 / 81 / 97 % for 2 / 3 / 8 / 16 units (record chunks 84-99 %, bought with the false vetoes above).
* Nothing is relaxed: with one unit both chunkings give the same d and the same floor tolerance (1e-4 of the loss),
  vetoes stay vetoes, labelled "insufficient_independent_evidence"; with 2-3 units the legacy z = 2 rule is still
  anti-conservative (1 or 2 dof), which the label shows ("demonstrated" 27 % / 74 % at +3 sd) and the verdict does not
  change. Record chunks that share units are never labelled "demonstrated".

### 8.3 The real COCOA (debug lab; `cocoa_guard_draws_harm.json`)

* **Draws** (24 lifetimes, objective split, max_pairs lowered to 16 so the subsample is active): two validation passes
  of *unchanged* weights gave d = +1.2e-4 (SE 3.2e-4, record chunks) / -1.4e-4 (unit chunks) - pure draw noise - and
  consumed the global RNG; with `slow_guard_paired_draws` d = 0 exactly, the RNG untouched. Below the pair count
  (max_pairs 512 in the lab) the switch changes no cell (bitwise).
* **Harmful adapter changes** (30 lifetimes, 11 held-out units, none trained on): along COCOA's own sensitivity gradient
  on its training units, along the gradient of its held-out loss (an oracle), per-unit-normalised oracle, random,
  helpful; norms 0.03-30. COCOA's held-out loss saturates at ~+1.6e-4 relative (the debug backbone's adapters bound
  their effect on its inputs); per unit the oracle change raised 8-9 of 11 units and lowered 2-3 (by up to 2.4e-3), t
  over units 0.6-1.8: not a consistent degradation. Record chunks reported an SE 1.6-2.5x smaller than unit chunks on
  every row and vetoed both oracle steps at norm 0.3 (d 2.8-3.0e-4 > tol 2.2-2.4e-4; labelled
  "insufficient_independent_evidence"); unit chunks accepted them (SE 2.2-2.4e-4, tol 4.4-4.9e-4). The cosine between COCOA's
  training-unit and held-out gradients was 0.28. A large consistent degradation of the real COCOA could not be produced
  in the debug lab; detection is shown on the known-effect losses (8.2).

### 8.4 `slow_reader_fallback` (`cocoa_reader_fallback.json`)

Twin labs (24 lifetimes, adapter lr 1e-2), 3 slow steps per variant from bitwise the same state; each batch = 4
records of 6 unmatured open lifetimes (COCOA's sensitivity on them is None, as in live run 9 at 23:31); matured
training units exist; tolerances disabled (every step kept, measurement only); held-out changes measured with unit
chunks + paired draws; 6 seeds. Fallback on: COCOA protected on its 2 newest matured training units in every step.

| COCOA held-out units | COCOA held-out change (rel.), off -> on | bridge_grounding 1st-order gain lost | held-out rel. change off -> on: bridge / world / rudder |
|---|---|---|---|
| inside units COCOA trains on (record split = live seg00000) | **+1.07e-4 -> +4.4e-5** (-59 %; lower in 6/6 seeds; diff -6.3e-5, sd 1.5e-5) | 0.9-2.3 % | bridge -18.9 -> -18.9 %; world -2.0 -> -1.7 % (sign varies by seed); rudder +2.3 -> +2.0 % |
| disjoint from training (objective split) | -1.4e-5 -> -2.9e-5 (no rise to prevent) | 1.4-4.7 % | bridge -18.6 -> -18.8 %; **world -2.35 -> -0.20 %** (worse in 6/6 seeds); rudder +2.9 -> +2.3 % |

It reduces COCOA's rise where the guard's COCOA unit is also a training unit - where protection and measurement
concern the same unit - at ~2 % of the main adapter objective's first-order gain; with genuinely held-out units there
was nothing to protect and the extra projection removed ~90 % of the world model's held-out gain. Not established.

### 8.5 Every historical COCOA / RUDDER veto under unit chunks (`cocoa_live_vetoes.json`)

From the logged d, SE, n and the reconstructed sample: one unit - unit chunks give one chunk, the same d, the same
floor tolerance (decided); 2-3 units - the per-unit changes consistent with the logged d and SE (2 points / an ellipse;
chunk loss = pair-weighted mean of its units', COCOA) are each judged as unit chunks would (decided when they agree).

| run, time (UTC) | provider | logged n, d, SE, tol (t = d/SE) | sample | other vetoes of the step | unit chunks |
|---|---|---|---|---|---|
| 7, 12-01 06:00 | cocoa | 2, 5.21e-4, 0, 7.8e-5 | 1 unit (seg00000, trained) | world_model, wm_adapters | veto stands (decided) |
| 8, 06:33 | cocoa | 2, 6.05e-4, 0, 7.8e-5 | 1 unit (seg00000) | bridge (abs cap), lcl | veto stands (decided) |
| 8, 12:19 | cocoa | 8, 1.15e-3, 2.2e-4, 4.4e-4 (5.2) | 3 units | rudder, fast_prior, world_model, wm_adapters | **accepted** for every consistent split (unit SE 6.8e-4-1.35e-3, 3-6x the logged; t <= 1.9); step still rejected |
| 8, 12:19 | rudder | 8, 4.7e-7, 7.2e-9, 1.05e-7 | 3 units | as above | not identified (equal unit weights): GPU |
| 8, 13:07 | cocoa (**sole blocker**) | 8, 9.2e-4, 8.9e-5, 2.0e-4 (10.3) | 3 units | none | **undecided**: 33 % of the consistent splits accept (unit t 0.95-3.5 < t_crit 4.53): GPU |
| 8, 14:25 | cocoa | 8, 5.36e-4, 2.8e-5, 1.9e-4 (18.9) | 3 units | bridge (abs cap), world_model | veto stands for every split (decided; t 2.4-6.3) |
| 8, 15:13 | cocoa | 8, 9.13e-4, 5.5e-5, 2.0e-4 (16.6) | 3 units | fast_prior | undecided (5 % of splits accept): GPU; step rejected anyway |
| 9, 23:31 | cocoa (**sole blocker**) | 2, 2.62e-4, 0, 9.3e-5 | 1 unit (seg00000) | none | veto stands (decided) |
| 9, 12-02 19:14 | cocoa | 8, 0.0118, 0.0204, 0.01 (abs cap) | 2 units | fast_prior, wm_adapters | undecided: d -0.084 (accept) or +0.107 (veto) with unit SE 0.127 (6.2x the logged): GPU; step rejected anyway |
| 10, 22:20 | cocoa | 2, 1.33e-4, 0, 8.3e-5 | 1 unit (seg00000) | fast_prior, lcl | veto stands (decided) |

Accepted entries: all 27 decided ones stay accepted (12 COCOA, run 8's 16:35 included; 15 RUDDER); 5 RUDDER entries
are undecided (run 8: equal unit weights leave the split unidentified; 19:14 does not reproduce). **Under record chunks every one of these vetoes rests on chunks that share credit
units ("insufficient_independent_evidence"); none was a demonstrated degradation.** Step outcomes: unit chunks change
none that can be decided; the only step whose outcome could change is run 8's 13:07 (COCOA sole blocker). Paired draws
change no historical verdict (no unit above 512 pairs was ever judged). For comparison only (a threshold policy, not
studied here): the EU calibrated rule accepts all five one-unit vetoes (1.6e-4 - 7.8e-4 relative < 1e-3).

### 8.6 GPU replay procedure (decides what the logs cannot)

No stored state precedes a historical veto exactly (runs keep their newest two checkpoints; reverted updates are not
saved; run 8's final store is past the closure, where COCOA has no held-out unit), so the replay decides the guard's
behaviour on the same evidence structure, judging each step's *own* applied update both ways in one process
(`--guard-alt`: held-out cells at the pre-step and post-step adapters under each alternative; RNG, settings, adapters
and embedding cache restored afterwards, so the step itself is the reference's). On two free GPUs, `nice -n 19`:

```bash
cd /workspace/agentrs-wt-cocoa
export HF_HUB_OFFLINE=1 HF_HOME=/workspace/agentrs-cache/hf_home PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
       PYTHONPATH=$PWD/cam_live/src CUDA_VISIBLE_DEVICES=<two free GPUs>
L=/workspace/agentrs/runs/cam_live/live
# (a) two units, seg00000 + seg00002: the structure of run 9's 19:14 veto and run 10's steps
nice -n 19 /workspace/agentrs/.venv_ornith/bin/python cam_live/scripts/accel_profile.py \
  --src $L/discord-100-live-20261202T204943Z --ckpt $(cat $L/discord-100-live-20261202T204943Z/checkpoints/LATEST) \
  --work /workspace/agentrs-accel/cocoa_r10 --variants ref --steps 20 --guard-alt evidence,unit,unit_paired \
  --out cocoa_r10.jsonl
# (b) one closed lifetime of 2014 pairs (the random-subsample case): run 9's end state
nice -n 19 /workspace/agentrs/.venv_ornith/bin/python cam_live/scripts/accel_profile.py \
  --src $L/discord-100-live-20261201T231705Z --ckpt ckpt_00000114 --work /workspace/agentrs-accel/cocoa_r9end \
  --variants ref --steps 10 --guard-alt evidence,paired,unit_paired --out cocoa_r9end.jsonl
```

(Check `LATEST` names a complete checkpoint of the running run 10; `prepare` copies its store with the SQLite backup
API and never writes the source.) Each line's `guard_alt.<alt>.by_provider.{cocoa,rudder}` holds d, SE, n, tolerance,
verdict and evidence for the same update. Decide: (a) over the 20 steps, how often COCOA's verdict differs between
`evidence` (record chunks) and `unit` / `unit_paired`, and how many vetoes rest on a demonstrated degradation; (b)
whether record-chunk d / SE are draw noise (`paired` d of an unchanged-structure step vs `evidence` d). Cost: ~6-8 min
per step plus two cached validation passes per alternative; (a) ~3 h, (b) ~1.5 h. Run 8's three-unit pool (the 13:07
and 15:13 questions) needs one more tool that does not exist: a copy of run 8's store truncated to the step's time
(records up to the store head at T, outcome observations up to T); with it, the promoted `ckpt_000001_1703132b`
(12:12 UTC, m1433.10, 7 versions before 12:19, adapter AdamW empty as in all promoted checkpoints) is the closest state
and command (a) applies unchanged.

### 8.7 Recommendation

1. `slow_guard_evidence` changes nothing that is decided and makes every veto say what it rests on; it is the cheap
   first step (a candidate for the live config, record only).
2. `slow_guard_unit_chunks` + `slow_guard_paired_draws` make the unit-level providers' noise estimate valid (8.2: SE
   calibrated, false vetoes 12-40 % -> 5-15 %, real degradations still vetoed) without touching a threshold; on the
   live history they flip no decidable step outcome. Enable them together after replay (a) on the full model; paired
   draws must be on before a closed lifetime (> 512 pairs) enters COCOA's guard sample, which the next closure does.
3. The larger problem is not the chunking: in runs 5-10 COCOA's only held-out unit at n = 2 was seg00000, a unit it
   trains on (record split of the first segment). Four of the 9 COCOA vetoes (06:00, 06:33, 23:31, 22:20; 23:31 a
   step's sole veto) judged its in-sample loss on that single unit, and seg00000 is in every larger sample too.
   Options (not implemented, operator decision): exclude from a unit-level provider's guard sample the units it trains
   on (`units_trained_on` already counts them; COCOA would then be unjudged until a genuinely held-out segment
   matures), or hold out the first segment as a block as well.
4. `slow_reader_fallback`: not established (8.4) - it mostly protects the guard's own training unit and cost the world
   model ~90 % of its held-out gain where COCOA's units were genuinely held out. Keep off.
## 9. Scaling with the lifetime (items 9-10: incremental lifetime processing, replay / store efficiency)

Branch `feat/cam-accel-scaling` (worktree `/workspace/agentrs-wt-scaling`, from `feat/cam-accel`). Tool
`scripts/accel_scaling.py` (`build`, `measure`, `payload`, `report`); tests `tests/credit/test_accel_scaling.py`.
CPU only, debug model (`CamLiveConfig.debug()`), `nice -n 19`, 4 torch threads; times are CPU seconds of the process
(`time.process_time`), one run per cell (the machine was shared: repeated reference runs differed by up to ~40 %).
Nothing here changes the live deployment: every new switch is off by default and none is in any configuration.

**Synthetic stores, real schema** (`accel_scaling.py build`): records written through `SqliteExperienceStore.append`
and outcomes through `OutcomeLinker.reconcile` (links, de-duplication, re-training queue with 64 predecessors), in time
order: a quarter closed objectives of 100 records whose outcomes all matured, a quarter one long **closed but
unmatured** lifetime (three goal-relevant measurements outstanding: run 8's regime), half the **open current lifetime**
(credit units = segments of 16 top-level decisions). Decisions 60 s apart, ~10 % sub-decisions, every top-level
decision a goal-relevant query with horizon 5 min / 1 h / 6 h / 24 h (outcomes mature out of order, hours later;
the last day's stay pending), 5 candidates with a registered prediction, 8 context items. Then primed to steady
state (every flag and every estimator's credit written). Records ~7.3 kB of JSON (21 kB on disk with links, flags,
queries); 1 k = 21 MB, 10 k = 240 MB, 30 k = 735 MB. The learner is wired as `CamLiveAgent` wires it: RUDDER and COCOA
with their own trajectory encoders, segment units, the segment split, experiments not held out, 12 providers (world
model + nine record-local stand-ins with the live providers' eligibility rules + RUDDER + COCOA). Measured scenario:
full refresh; two decision cycles (4 new decisions of the open lifetime, 30 min of delayed outcomes, `poll`,
`credit.assign(plan)`, incremental refresh, one frequent update); an outcome of the closed lifetime; its maturation
(credit over the whole lifetime, a learn call whose plan touches it); closure of the open lifetime (the agent queues
every record); then single store operations. 30 k was stopped after its first steps (disk floor, parent request) and
its reference is extrapolated.

**Result.** (1) The worst scaling fault is in the store, not the learner: every record write
(`update` / `set_credits` / `append` / `add_outcome`) scans the whole eligibility table, so each pass that writes L
records costs O(L x store) - at 10 k records 22-24 ms per write, a closure 81-125 s of `assign` and 72-92 s of
refresh; an index makes a write constant again (`lookup_indexes`: writes 10x, closure 4-6x, the matured lifetime's
refresh 10x). (2) Per learn call, the open lifetime is decoded several times over (the credit units' index is rebuilt
from the whole lifetime after any write; `refresh_eligibility` re-reads every record of the touched objectives by
design); `incremental_units` + `decode_cache_mb` + `fast_update` halve a whole learn call at 10 k (14.3 -> 7.7 s) and
make `assign` independent of the lifetime (3.6-6.6 -> 1.7-2.0 s at 10 k and 30 k). (3) A decode is ~0.25 ms for these
records but ~2.6-5 ms at live size (blob read + zlib + sha256 and json dominate); a cached hit is 0.14-0.40 ms, an update
2-4x cheaper. (4) Not fixable exactly: COCOA's credit over a matured lifetime is quadratic in time and memory (3.27 M
pairs, 485 s, 16.6 GB for a 2.5 k-record lifetime on the debug model) and is recomputed whenever a learn call touches
the lifetime - the next scaling decision (8.5). All six switches are exact (bitwise parity: 8.4) and off.

### 9.1 What one record costs (`accel_scaling.py payload`, 150 records, CPU ms per record)

| record JSON (static part) | decode, reference: what dominates | decode, cached hit | `update` ref / switched | `set_credits` ref / switched |
|---|---|---|---|---|
| 7.3 kB (5.5 kB inline) | 0.25: `record_from_dict` 0.14, json 0.10, SQL 0.03 | 0.14 | 2.33 / 1.21 | 2.73 / 1.42 |
| 127 kB (125 kB blob) | 0.79: blob read + zlib + sha256 0.32, json 0.32, `record_from_dict` 0.16 | 0.18 | 5.11 / 1.52 | 5.93 / 1.77 |
| 607 kB (605 kB blob) | 2.64: blob read + zlib + sha256 1.26, json 1.16, `record_from_dict` 0.20 | 0.40 | 15.7 / 4.05 | 18.6 / 4.53 |

The live records are of the last kind: the memo-less refresh of section 6 (678 trajectory computations of 339 records
in 1227 s) is ~5 ms per decode, and run 8's cProfile split it the same way (zlib + json ~half, `record_from_dict` ~a
third). A write costs 6-7 decodes' worth: `update` decodes the stored record twice and runs `dataclasses.asdict` three
times (asdict was the largest single cost of `update` in cProfile). "Switched" = `decode_cache_mb` + `fast_update`.
Python's cyclic GC adds to a decode when many records are alive at once (a refresh holds the whole lifetime): a cached
hit cost 0.12 ms with GC off and 0.34 ms with it on at 10 k; pausing GC during store reads saved 10-20 % of a full
refresh (not implemented, see 8.5).

### 9.2 Operations x store size (CPU s; "dec" = records decoded; bold = speed-up >= 1.5x with all six switches)

| operation | 1k reference | 1k switched | 10k reference | 10k switched |
|---|---|---|---|---|
| learner construction (segment split: every stored objective read) | 2.4 s | 2.44 s | 10.3 s | 11.7 s |
| refresh_eligibility.full(memo=True) | 1.19 s (2000 dec) | 0.963 s (2488 dec) | 13.3 s (20000 dec) | 11.8 s (24999 dec) |
| store.append(new decision) | 0.005 s | 0.00189 s **2.7x** | 0.0201 s | 0.00199 s **10.1x** |
| poll | 0.011 s (22 dec) | 0.00662 s (19 dec) **1.7x** | 0.0114 s (23 dec) | 0.00863 s (23 dec) |
| credit.assign(open: plan) | 0.24 s (428 dec) | 0.17 s (714 dec) | 3.62 s (464 dec) | 1.74 s (899 dec) **2.1x** |
| refresh_eligibility.incremental(open plan, memo=True) | 0.4 s (1020 dec) | 0.24 s (996 dec) **1.7x** | 7.49 s (10012 dec) | 3.49 s (6420 dec) **2.1x** |
| learn.frequent_update(1 step) | 3.13 s (2189 dec) | 2.05 s (1951 dec) **1.5x** | 14.3 s (20591 dec) | 7.66 s (7271 dec) **1.9x** |
| credit.assign(closed lifetime) | 0.491 s (1565 dec) | 0.512 s (1565 dec) | 7.44 s (15065 dec) | 7.63 s (15065 dec) |
| refresh_eligibility.incremental(closed lifetime, memo=True) | 0.251 s (750 dec) | 0.143 s (750 dec) **1.8x** | 3.37 s (7500 dec) | 4.02 s (7500 dec) |
| credit.assign(matured closed lifetime) | 10.9 s (1498 dec) | 7.95 s (1498 dec) | 485 s (15000 dec) | 435 s (15000 dec) |
| refresh_eligibility.incremental(matured closed lifetime) | 1.12 s (250 dec) | 0.402 s (250 dec) **2.8x** | 41.5 s (2500 dec) | 4.14 s (2500 dec) **10.0x** |
| learn.frequent_update(matured lifetime in replay) | 7.86 s (1789 dec) | 6.97 s (1667 dec) | 449 s (22547 dec) | 411 s (15203 dec) |
| poll(after closure: whole lifetime queued) | 0.172 s (567 dec) | 0.111 s (567 dec) **1.6x** | 3.07 s (5495 dec) | 2.85 s (5495 dec) |
| credit.assign(closure: open lifetime) | 1.49 s (3556 dec) | 1.07 s (3556 dec) | 80.7 s (35056 dec) | 20.4 s (35056 dec) **4.0x** |
| refresh_eligibility.incremental(closure) | 0.683 s (1524 dec) | 0.514 s (1524 dec) | 72 s (15024 dec) | 11.5 s (15024 dec) **6.3x** |
| store.trajectory(life-open) | 0.136 s (508 dec) | 0.083 s (508 dec) **1.6x** | 2.48 s (5008 dec) | 0.888 s (5008 dec) **2.8x** |
| store.trajectory(life-closed) | 0.082 s (250 dec) | 0.0424 s (250 dec) **1.9x** | 0.732 s (2500 dec) | 0.46 s (2500 dec) **1.6x** |
| store.trajectory(past-0000, 100 records) | 0.0317 s (100 dec) | 0.0155 s (100 dec) **2.0x** | 0.0286 s (100 dec) | 0.0168 s (100 dec) **1.7x** |
| store.iter_records(all) | 0.326 s (1008 dec) | 0.164 s (1008 dec) **2.0x** | 5.21 s (10008 dec) | 3.58 s (10008 dec) |
| store.get_many(100) | 0.0319 s (100 dec) | 0.0165 s (100 dec) **1.9x** | 0.029 s (100 dec) | 0.0189 s (100 dec) **1.5x** |
| store.get_many(1000) | 0.331 s (1000 dec) | 0.174 s (1000 dec) **1.9x** | 0.295 s (1000 dec) | 0.2 s (1000 dec) |
| store.get(1) | 0.000358 s (1 dec) | 0.000181 s (1 dec) **2.0x** | 0.000322 s (1 dec) | 0.000206 s (1 dec) **1.6x** |
| store.sample_ids(16, world) after a write | 0.00684 s | 0.00681 s | 0.0485 s | 0.0935 s |
| store.sample_ids(16, world) cached index | 0.000315 s | 0.000247 s | 0.00115 s | 0.000714 s **1.6x** |
| store.sample_ids(16, rudder) after a write | 0.00574 s | 0.00728 s | 0.0505 s | 0.084 s |
| store.sample_ids(16, rudder) cached index | 0.000269 s | 0.00023 s | 0.000662 s | 0.000457 s |
| learner._sample(12 providers, 16) after a write | 0.0837 s (23 dec) | 0.0267 s (23 dec) **3.1x** | 0.709 s (23 dec) | 0.514 s (23 dec) |
| store.count(loss=world) | 0.000517 s | 0.000459 s | 0.00629 s | 0.00505 s |
| store.mark_for_retraining(100) | 0.000556 s | 0.000555 s | 0.000602 s | 0.000571 s |
| store.retrain_queue() (100 queued) | 0.000205 s | 0.000178 s | 0.000198 s | 0.000183 s |
| store.pop_retrain(100) | 0.000483 s | 0.000484 s | 0.000512 s | 0.000474 s |
| store.mark_for_retraining(all) | 0.00295 s | 0.00834 s | 0.0296 s | 0.0257 s |
| store.retrain_queue() (all queued) | 0.00222 s | 0.00187 s | 0.0325 s | 0.028 s |
| store.pop_retrain(all) | 0.00233 s | 0.00245 s | 0.022 s | 0.0184 s |
| store.set_credits x20 | 0.108 s (20 dec) | 0.0381 s (20 dec) **2.8x** | 0.488 s (20 dec) | 0.0499 s (20 dec) **9.8x** |
| store.update(eligibility flag) x20 | 0.104 s | 0.0381 s **2.7x** | 0.447 s | 0.0452 s **9.9x** |
| store.position_in_objective x100 | 0.036 s (100 dec) | 0.0212 s (100 dec) **1.7x** | 0.0412 s (100 dec) | 0.0297 s (100 dec) |
| store.objective_ids() | 0.000112 s | 9.9e-05 s | 0.0008 s | 0.000806 s |
| store.pending(now) | 0.000234 s | 0.000377 s | 0.000289 s | 0.000277 s |
| linker.reconcile(1 outcome: add_outcome + link + queue 64 predecessors) | 0.00674 s (2 dec) | 0.0029 s (2 dec) **2.3x** | 0.029 s (2 dec) | 0.00324 s (2 dec) **8.9x** |

Rows with a single repetition carry the machine's noise (two reference runs at 10 k: `assign(open plan)` 3.6 / 6.6 s,
closure `assign` 80.7 / 125 s, closure refresh 72 / 92 s). The 10 k switched sampling rows were measured with the first
version of `shared_sample_index` (flags through the join); the committed version reads them by primary key: 12 losses
after a write 0.50 -> 0.16 s at 10 k (3.1x, identical samples), `learner._sample` 0.084 -> 0.027 s at 1 k.

**30 k** (15 k-record open lifetime, 7.5 k-record closed lifetime), measured with the switches before the run was
stopped: full refresh 52 s, `assign(open plan)` 1.9-2.0 s, incremental refresh of the open plan 8.8-9.2 s, one learn
call (assign + refresh + frequent update) 13.5 s, `assign` of the unmatured closed lifetime 26 s and its refresh 15 s.
The reference was not run (disk); extrapolated from the classes below: every record write ~3x its 10 k cost (the flag
table has 720 k rows), so closure ~700 s `assign` + ~600 s refresh (switched, linear: ~60 s + ~35 s), the open plan's
`assign` 10-20 s and refresh ~25-30 s per learn call. The maturation of the 7.5 k-record lifetime (~29 M COCOA pairs)
was not run in either configuration (8.5).

### 9.3 Classes (reference)

| operation | class | evidence |
|---|---|---|
| decode of one record | constant in the store, linear in the record's size | 8.1 (0.25 / 0.79 / 2.64 ms) |
| `store.update`, `set_credits`, `append` | **linear in the store** (every write runs `DELETE FROM eligibility WHERE exp_id=?`, which scans the whole flag table: its key is (loss, exp_id); 24 rows per record) | 5 -> 22-24 ms per write from 1 k to 10 k (240 k flag rows); ~60 ms projected at 30 k (720 k rows) |
| `add_outcome` (in `reconcile`) | linear in the number of outcomes (look-up and delete by query id scan `outcomes`) | 3.7 ms per look-up at 13 k outcomes |
| any pass that writes L records (`assign`, `refresh`, closure) | **O(L x store)** (quadratic over a run) | closure at 10 k: `assign` 81-125 s, refresh 72-92 s for 5 k records (1 k: 1.5 s, 0.7 s) |
| `poll` | linear in the queue (changed records), constant in the lifetime | 9-14 ms; 2.9-3.7 s when closure queues 5 k records |
| `refresh_eligibility` incremental | **linear in the touched lifetimes** (every record of every objective in the plan, by design) plus its writes | open plan: 0.4 s (1 k, 500-record lifetime), 7.5-9.5 s (10 k, 5 k) |
| `refresh_eligibility` full | linear in the store (3 decodes per record) | 1.0-1.2 s, 13-18 s (30 k switched: 52 s) |
| `refresh_eligibility` without the return memo | **quadratic in a closed unmatured lifetime** | 1 k: full 52 s vs 0.95 s; closure 194 s vs 0.7 s |
| `credit.assign(plan)` on the open lifetime | **linear in the lifetime** (the units' index is rebuilt by decoding the whole lifetime after any store write) + linear in the plan's units | 0.21-0.24 s (1 k), 3.6-6.6 s (10 k) |
| `credit.assign` of an unmatured closed lifetime | linear in the lifetime (6 decodes per record) | 0.44-0.49 s, 7.4-9.5 s |
| `credit.assign` of a **matured** lifetime | **quadratic in the lifetime, time and memory**: COCOA evaluates every (decision, later outcome) pair at once | 250 records: 40 k pairs, 10.9 s; 2.5 k records: 3.27 M pairs, 485 s, peak RSS 16.6 GB (switched 435 s) |
| the same lifetime in a learn call's plan | the whole matured lifetime is credited again in every learn call that touches one of its records | 2.5 k: 449 s (switched 411 s) |
| `store.trajectory(o)` / `iter_records` / `get_many(k)` / `get` | linear in the lifetime / store / k; constant | 2.6 s per 5 k-record lifetime (10 k) |
| sampling index after any write | linear in the store per loss; 12 losses per learn call | 12 losses 0.50-0.71 s (10 k), 0.08 s (1 k) |
| `retrain_queue` / `mark` / `pop` | linear in the queue / ids | <= 30 ms with 10 k queued |
| learner construction (segment split) | linear in the store (decodes every objective once) | 2.4 s (1 k), 10.3 s (10 k) |

### 9.4 Exact fixes (switches, all off by default)

| switch | what it does | parity evidence |
|---|---|---|
| store `lookup_indexes` | `CREATE INDEX eligibility_exp ON eligibility(exp_id)`, `outcomes_query ON outcomes(query_id)`: the per-record delete of the flags and the per-outcome look-ups use an index instead of scanning the table (query plans of every other statement on these tables unchanged, checked with `EXPLAIN QUERY PLAN`; indexes never change a result) | identical rows (tests below) |
| store `fast_update` | `update` decodes the stored record once (it decoded it twice), serialises the new record once (twice), and when the static part is unchanged builds both sides of the history check without the static fields (the check drops them anyway) from the same values | identical stored bytes and hashes; identical `ImmutableHistoryError` / `OutcomeTimingError` messages for 14 kinds of refused rewrite |
| store `decode_cache_mb` | decoded record parts cached under the stored part itself (inline JSON text or `blob:<sha256>`): a rewritten part is a new key, nothing can be served stale; values pickled, every read unpickles independent objects (callers mutate what they read); LRU by bytes; `decode_cache_stats()` | identical records (types and float bits), mutation of returned records does not leak; a deliberately shared cache fails the test |
| store `shared_sample_index` | after a write, one read of the stratum's records per store generation plus each loss's flags by primary key, instead of the seven columns again per loss; only outside a transaction and on a writer (else the reference path) | identical samples (seeded and counter stream, inside and outside transactions) |
| credit `incremental_units` (`CreditAssigner` / `CreditUnits`) | the top-level index of a lifetime is kept from record identities: a read of (exp_id, static sha) in lifetime order says which records are new or changed and only those are decoded (it decoded the whole lifetime after any store write); segment members are indexed once per sync and a segment's records read by id; the encoder's newest-window of a lifetime is read by id | identical units, returns, credit, flags; a deliberately shifted index fails the test |
| credit `share_encoder` (`CreditAssigner`) | RUDDER and COCOA use one `TrajectoryEncoder` (only when both would chunk and window identically): `assign` encodes each credited unit once per model version (the agent built two encoders, so every unit was encoded twice) | identical credit and parameters |

Agent configuration (not set anywhere): `credit.store: {lookup_indexes, fast_update, decode_cache_mb,
shared_sample_index}`, `credit.incremental_units`, `credit.share_trajectory_encoder`.

Parity (`tests/credit/test_accel_scaling.py`, 5 tests): (1) store: reference vs switched store on identical content,
reads (twice), mutation of returned records, 12 updates, a static change (annotation, inline and blob), delayed and
misdated outcomes, history violations, odd floats (nan, -0.0, 1e-300), `set_credits`, `add_outcome` (late, duplicate,
verified upgrade), `set_eligible`, `refresh_eligibility`, sampling, closure, reopen (an empty cache) and more
writes: every return value / error and every row of every table identical; (2) every refused rewrite raises the same
error; (3) the learning path: a primed 200-record store of the benchmark's structure, the whole scenario (new
decisions, delayed outcomes, `poll`, `assign`, incremental and full refresh, frequent updates, maturation, closure),
then a checkpoint restoration (model, learner, assigner and sampler state into a new lab on the reopened store) and
three more cycles: every step's result, every stored row, every record and every parameter identical with all six
switches on; (4) defaults off; (5) the agent applies the configuration. The whole `tests/credit` suite also passes
with all six switches forced on in every store and assigner it builds (193 passed; the one failure is (3)'s own
assertion that its reference has them off; `test_retention.py::test_anchor_penalty_...` fails with and without the
switches, at the base commit too), and `test_accel.py`, `test_replay.py`, `test_providers.py`, `test_cr.py`,
`test_learner.py` pass with the defaults.

### 9.5 Not done, and why

* **RUDDER / COCOA are not made incremental.** Both are functions of the whole unit under the current weights: every
  frequent update changes every decision latent (b_t, e_a, z) and the heads, RUDDER's redistribution of each step
  depends on the whole sequence (its prefix predictions and the conservation residual), and COCOA's weight of a pair
  depends on the current hindsight model. Nothing computed under an older model version is reused (the encoder's
  cache is keyed by the parameters' versions and stays so). What is quadratic is COCOA's credit over a **matured**
  lifetime: all (decision, later outcome) pairs are materialised at once (2.5 k records: 3.27 M pairs, 435-485 s,
  16.9 GB peak RSS on the debug model; the 30 k store's 7.5 k-record lifetime would be ~29 M pairs, ~1 h and on the
  order of 150 GB, so it was not run), and every learn call whose plan touches one record of that lifetime credits the
  whole lifetime again (411 s at 2.5 k records). Chunking the pairs would bound the memory with the same arithmetic per
  pair, but a GEMM's rounding may depend on the batch shape, so it is not exact by construction and needs the evidence
  standard of `slow_deferred_vjp`; bounding the work (pairs within a horizon, crediting only units whose return
  changed, or segment-wise credit after closure) changes the estimator. Recommended next decision for the operator,
  before live lifetimes reach thousands of decisions.
* **`refresh_eligibility` still re-checks every record of every objective in the plan** (linear in the lifetime per
  learn call, ~3.5 s for 5 k records with the switches). Narrowing it to changed records is not exact without a
  declared dependency of each provider's `eligible`: the evaluator's eligibility changes for every record when the
  objective closes, RUDDER's / COCOA's when a unit matures, without any of those records changing.
* **No shared record objects, no caches keyed by exp_id or store generation**: callers mutate what they read
  (`refresh_eligibility`, `set_credits`, `add_outcome`), the dynamic part changes with every credit / flag write, and
  the generation with every write; the cache is keyed by stored content and copies on read.
* **No dataclass equality in place of the history check's JSON comparison** (1 vs 1.0, -0.0, nan would change what
  is refused).
* **GC**: pausing the cyclic collector during store reads gained 10-20 % of a full refresh at 10 k; `gc.freeze()`
  after the agent has loaded is an operational option to try, not a code change made here.
* **Agent-level whole-lifetime reads per decision** (outside credit/learner, not changed): LCL `_current_steps`,
  `_trajectories`, `after_learn` and the planner decode the whole lifetime to keep its newest records;
  `_information_value` decodes it once per pending record per learn call. `decode_cache_mb` makes them cheaper; an
  exact tail read (`iter_records(objective_id=..., since_seq=...)`) would make them independent of the lifetime.
* **Learner construction** decodes every stored objective once (segment-split bookkeeping): 11.7 s at 10 k records, per
  process start.
* **`decode_cache_mb` budget**: LRU; a scan larger than the budget evicts before reuse and then every read is a miss,
  which costs ~1.2-1.7x an uncached decode (pickling). Budget >= the parts of the lifetimes read per learn call (the
  10 k scenario used 177 MB for 41 k parts; live-size records need ~0.6 MB each).

### 9.6 Recommendation

Integration-ready (exact; a configuration change at a run transition, nothing restored from a checkpoint depends on
them): `credit.store.lookup_indexes` first (the only fix of an O(store)-per-write cost; creating the two indexes on
the live store is one statement each, they then stay in the file and any code version uses them), then
`credit.store.fast_update`, `credit.incremental_units`, `credit.share_trajectory_encoder` (at full size every
`assign` encodes each credited unit twice today), `credit.store.shared_sample_index`, and
`credit.store.decode_cache_mb` with a budget covering the lifetimes a learn call reads (live records ~0.6 MB of parts
each, so ~0.6 GB per 1 k records read per learn call; watch `decode_cache_stats()` for evictions). Raw results:
`docs/evidence/ACCEL_SCALING/` (`m{1k,10k}_{base,all}.json`, `m1k_memooff.json`, `payload.json`, the stopped 30 k run's
log).

## 10. The rate of useful intelligence acquisition (directive 2026-12-02, Stage A first)

### 10.1 Where elapsed time goes (live run 10, 20:56-00:20 UTC, ~50 decisions; measured)

A decision cycle takes ~230 s (15.4 decisions per hour at 20:56-22:45). Per decision: Ornith's reasoning decode
**168 s (73 %)** (4 branched rows decoded together, ~2,200 steps, half of the rows reaching the 2,048-token budget;
prefill of the ~25.5 k-token prompt only 7.6 s), learning 23 s mean / 8.7 s median (10 %), prior + evaluator +
predictor ~19 s (8 %), the action ~2 s; no sleeps, no GPU-lock waits. Consequences: experiences per hour are bound
by decision inference; asynchronous actor-learner execution (item 6) can add at most ~10-15 % (learning's share),
so it is designed but not built; prefix KV caching (item 11) can save at most the prefill's ~3-4 %.

### 10.2 The reasoning decode is CPU-launch-bound (item 11)

`scripts/accel_decode_profile.py` (Ornith on one GPU, 12 k-token prompt, 4 rows, torch.profiler): 58.7-61.0 ms per
decode step of which ~34-38 ms are CUDA kernels (GEMMs near the weights' bandwidth floor, 3.7 ms of KV-cache
concatenation, small elementwise kernels); the rest is the device waiting for the host to launch ~2,000 kernels per
step (Python modelling code and Triton launches of the DeltaNet layers). Live (two GPUs, 25.5 k prompt): 63-112 ms
per step, rising from ~71 ms (21:00-21:30) to ~80-88 ms while CPU-heavy research jobs shared the machine (112 ms at
23:19) - consistent with launch-bound decoding (correlation, not a controlled measurement).
* `decode_sync_free` (exact; research switch, off): the loop's per-token host reads removed (control state on the
  device, completion read every 16 steps, the generator's state restored after the last real step). Outputs
  bitwise identical on Ornith (same seed: identical reasoning, answers, flags, 450 steps), CPU parity tests
  (`tests/nn/test_accel_decode.py`). Gain 2 % (61.0 -> 59.8 ms/step): not meaningful, kept off.
* Next exact candidate (not built): CUDA-graph capture of the fixed-shape parts of a decode step - the 24 Gated
  DeltaNet layers (constant-size recurrent state) and every MLP - replayed with the same kernels, the 8 attention
  layers with growing KV caches eager. Ceiling ~35-40 ms per step, i.e. up to ~1.5-2x decode and ~1.4-1.6x
  decisions per hour. Operational, measured-only suggestion: keep CPU-heavy research jobs off the live machine's
  cores (or give the live process priority), since its decode rate depends on host launch throughput.

### 10.3 Learned intrinsic reward and meta-gradients (item 8; branch feat/cam-accel-meta, merged into feat/cam-accel)

**0 of 756 live meta-updates were ever applied** (all runs; verified from `meta_updates.jsonl`): 414 refused for
zero advantage - every query utility exactly 0, meta-gradient norm exactly 0.0 - the rest for fewer than 8
independent outcomes. CAM's learned reward has never changed in live operation, while meta_learn takes ~9-10 % of
active time in the steady state. Six exact switches (`InnerConfig.returns_memo`, `value_baseline_reuse`;
`MetaConfig.replay_memo`, `theta_memo`, `zero_advantage_first`, `lazy_query_encode`; all off) make a steady-state
call ~2.8x faster on the debug model (bitwise records and psi; the returns memo's meta-gradient within rounding),
a refused call 1.13 -> 0.02 s; GPU parity on a run-10 copy: section 10.5. The larger finding is algorithmic: until
query utilities have contrast the meta-learner cannot learn; that is a learning-mechanism question, not a speed one.

### 10.4 Held-out evidence of COCOA / RUDDER (item 3, section 8) and lifetime scaling (items 9-10, section 9)

* The guard's COCOA veto evidence was largely in-sample: every single-unit COCOA entry (runs 5-10) used
  `discord-100-live#seg00000`, which COCOA and RUDDER train on (their `trained_objectives` in run 10's checkpoint).
  Unit-level chunks + paired draws (switches) give a calibrated noise estimate; how to keep a unit-level provider's
  guard sample out of sample is a design decision for the operator (exclude trained units, or hold out segment 0).
* Every store write runs `DELETE FROM eligibility WHERE exp_id=?` against a table keyed (loss, exp_id): a full
  scan (`EXPLAIN QUERY PLAN`: SCAN eligibility; 2,568 rows live today), so each write is O(store) and passes writing
  many records are O(lifetime x store). `lookup_indexes` and five more exact store / credit switches (section 9.4)
  measured 2-10x on the affected operations at 10 k records. The scaling hazard that needs a decision: COCOA's credit
  over a matured lifetime is O(pairs) in time and memory (5 k-record lifetime: 485 s, 16.6 GB RSS).

### 10.5 GPU parity of the meta switches (run-10 copy, Ornith on one GPU; `scripts/accel_meta_gpu_parity.py`)

Reference vs all six meta switches, separate processes from the same `ckpt_00000035` copy, three consecutive
`meta_update` calls at one clock time (the live steady state re-evaluates the same evidence each cycle): records,
R_psi and policy-head hashes bitwise identical after every call; 23.3 / 2.8 / 2.8 s (reference; the first call cold)
vs 1.9 / 1.9 / 1.3 s per call. This state is in the "fewer than 8 independent outcomes" regime; the zero-advantage
regime (the subagent's larger measured gain) cannot be reproduced from this checkpoint. Integrated as defaults
(section 7 status; branch feat/cam-accel-default2).

### 10.6 Frequent experiential and LCL learning (item 7; `scripts/accel_frequent_profile.py`, run-10 copy, one GPU)

A matured-outcome frequent update: 6.3-10.5 s (group hashes 0.48 s, probe 0.4 s); LCL's three per-decision steps:
5.5-5.9 s, of which `group_hashes` 1.4 s (~25 %: every update hashes every trainable group on the host, the
untouched adapters' 21 M parameters included) and the probe 1.2-1.6 s (~25 %). Learning is ~10 % of a decision
cycle, so item 7's exact ceiling is a few % of elapsed time; per-group hash caching (identical hashes) would save
~0.5 % of the cycle. Not built yet.

### 10.7 Negative results (kept off; recorded so they are not retried blindly)

* `embed_pipeline_overlap` (two GPUs, run-10 copy, ref / overlap / ref / overlap, one slow step each): validation
  after the step 60.3 / 60.5 / 60.2 / 60.3 s - no gain. Embedding-based held-out cells bitwise identical to the
  reference; bridge_grounding's (direct LM path) differed by 2.4e-7 on 12.97, the size of its known run-to-run
  nondeterminism (section 3: 1.8e-7 between processes). The canonical embedding loop is launch-bound like the
  decoder, so removing its per-batch host syncs changes nothing measurable.
* `decode_kv_growable` (one GPU, 4 rows, 384 reasoning tokens): 12 k-token prompt 60.22 -> 60.07 ms/step (no gain;
  the KV copies run while the device waits for launches anyway); at 20 k tokens the extra buffer did not fit beside
  the model on one GPU (reference 74.24 ms/step: the context-dependent part of a step is ~1.75 ms per 1 k tokens).
* Both confirm 10.2: at this batch size the decision path and the embedding loop are bound by kernel launches,
  so the exact lever that remains is fewer launches (CUDA graphs over fixed-shape layers), not less device work.

### 10.8 The matched optimizer experiment (run-10 copy, two GPUs; `evidence/ACCEL/optimizer_experiment_r10.jsonl`)

`accel_profile.py --variants adamw,gradtrust --steps 20 --final-eval` from `ckpt_00000035` (adapters' AdamW with one
step of moments, step_scale 1/16): 20 AdamW steps, then the gradient-direction rule (`slow_update_rule:
gradient_trust`); the container went down at 02:34 UTC after 15 of its 20 steps. **Every step of both arms was
rejected by the guard** (AdamW 0/20, gradient direction 0/15), so every step k of both arms started from the same
weights, moments and trust scale on the same batch: 15 exactly paired comparisons of the two update rules.

| provider | mean held-out change, AdamW | gradient direction | paired t | gradient better |
|---|---|---|---|---|
| bridge_grounding (~90 % of the step) | +0.0023 | **-0.0178** | **-5.45** | 13 / 15 |
| world_model | +0.0041 | +0.0038 | -0.33 | 9 / 15 |
| world_model_adapters | +0.0043 | +0.0042 | -0.06 | 9 / 15 |
| fast_prior | +1.2e-4 | +8.1e-5 | -1.54 | 12 / 15 |
| cocoa | +1.6e-4 | +2.6e-4 | +0.71 | 7 / 15 |

(Vetoes: AdamW world_model 11, world_model_adapters 11, fast_prior 9, cocoa 8; gradient world_model_adapters 11,
fast_prior 10, cocoa 9, world_model 9. The gradient rule stepped at the full trust radius lr*sqrt(n) = 0.0144,
AdamW at t = 2 applied 0.0106; section 3's equal-norm comparison gave the same direction effect.)

Conclusions:
1. The gradient direction optimizes the adapters' own (dominant) objective far better than AdamW's near-sign step -
   reproduced over 15 independent batches. Improved optimization of one loss, not yet of continual intelligence.
2. It does not make slow steps acceptable in this state: under both rules the update raises the world model's
   held-out loss by ~0.004 per step (1-3 SE), and the guard vetoes. The binding constraint is held-out
   interference between the dominant bridge objective and the world model (and fast_prior / cocoa), which the
   training-batch protections (PCGrad, the update projection on 4 records) do not capture. Section 2's
   attribution of the world-model vetoes to sign noise was incomplete: noise decides individual verdicts, the
   interference is systematic.
3. The independent held-out evaluation was empty: run 10's held-out pools are smaller than the guard's sample, so no
   disjoint records exist; with zero accepted steps there was no learning difference to evaluate either.
   Not integrated (an optimizer change without evidence of better retained learning).
4. Next experiment (Stage B, cheap): protect the readers of the representation with gradients from a larger
   *training* sample (e.g. 16-32 records for world_model / fast_prior / cocoa instead of the step's 4), and test
   whether the update projection then keeps their held-out losses flat at the same trust radius; only if steps
   become acceptable does a multi-step run with ServiceLab weights-only evaluation make sense. The 02:34 outage
   killed run 10; run 11 started with these defaults.
