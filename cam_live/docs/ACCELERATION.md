# ACCEL — learning acceleration of CAM Live's continual neural learning (workstream C, 2026-12-01/02)

Branch `feat/cam-accel` (worktree `/workspace/agentrs-wt-accel`). Code: `src/cam_live/credit/learner.py`
(`slow_deferred_vjp`, `slow_reader_dedup`, `slow_cache_restore`, phase timing), `src/cam_live/nn/backbone.py`
(`deferred_embedding_grad`, `embedding_vjp`, `cache_state` / `restore_cache_state`), `src/cam_live/credit/providers.py`
(COCOA's `sensitivity_key`); tools `scripts/accel_profile.py` (offline full-size slow steps on a copy of a live run),
`scripts/accel_parity.py`, `scripts/accel_rejections.py`, `scripts/accel_preamble.py`; tests `tests/credit/test_accel.py`.
Nothing here changes the live deployment: every switch is off by default.

DRAFT — sections marked (pending) are filled in from the GPU measurements.

## 1. What the live learner spends its time on (live runs 8 and 9, read-only)

* **Slow adapter steps** (run 8, 06:33-16:35 UTC; run 9, 23:31): 4-11 min of the learn call each (run 8: the gap from
  a slow row to the next learner row 517-657 s; run 9's first: learn call 199.6 s = collect 96.4 s + readers 4.8 s +
  ~95 s of held-out validation before/after, probe and hashes).
* **The "~20-minute slow updates" from 19:36 in run 8 were not slow updates.** No slow step ran after 16:35. From
  19:16 every learn call spent 1029-1287 s *before its first frequent update* (between the LCL per-decision steps and
  the frequent update's record; no event in between), at the moment a verified objective outcome (19:14:20) made the
  `evaluator` provider eligible and `cocoa` / `rudder` left the frequent losses. That phase is credit assignment /
  eligibility (`ContinualLearner.learn` before `_frequent_update`); see section 4 (pending).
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
   the empty state, so it stays empty. AdamW's first step from empty state is exactly `lr * sign(g)` on every
   coordinate: the applied update norm 0.0142 = lr (3.125e-6) * sqrt(20.6 M). Every coordinate of a 4-record gradient
   moves by the same amount, noise coordinates included (section 3, pending: what that costs held-out).
3. **Truncated adapter graphs.** Training gradients and COCOA's protection pass through the newest 8 context items
   (`grad_last`); the guard measures the update's effect through all ~256 items of each held-out context (pending:
   how much of the held-out change the truncated gradient predicts).

## 3. Rejection experiments on full-size slow steps (pending)

## 4. The learn preamble in the evaluator regime (pending)

## 5. Exact accelerations (parity verified)

| switch | what it does | parity (debug backbone, float32) |
|---|---|---|
| `slow_deferred_vjp` | gradients w.r.t. canonical embedding leaves through the experiential network per loss and micro-batch; one backbone VJP per loss over the deduplicated texts of the whole step | adapter update after a full slow step: 3e-10 relative; same verdicts, readers and losses (bitwise) |
| `slow_reader_dedup` | readers' sensitivity on records-only chunks (the old code re-encoded every chunk with an adapter graph that COCOA never read), identical chunks (same credit units) once with summed weight | 1e-5 relative |
| `slow_cache_restore` | a reverted step reinstates the embedding cache of the bitwise-restored adapters (content-checked) | cached entries bitwise equal to recomputed ones |

Full-size timings and bf16 parity on Ornith-1.5-9B: (pending)

## 6. Matched comparisons (pending)

## 7. Integration decision (pending)
