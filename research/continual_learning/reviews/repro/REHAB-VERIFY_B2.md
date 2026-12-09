# REHAB-VERIFY B2: evidence-aware (information-gated) updates, sparse regime

Claims checked (cam_rehab/B/RESULTS.md):
- RESULTS.md:40-41 "gate_info: skips 73% of updates, final KL unchanged (paired +0.0006 [-0.0024, 0.0036]), less
  stable-rank decline (+2.29 [1.17, 3.40])".
- RESULTS.md:42 "gate_gradnorm (same skip budget) is worse than gate_info: +0.0028 [0.0006, 0.0049]."
(Metric: held-out verified-outcome KL of the world head on an evaluator panel at the end of a 4-family lineage; lower is
better. Positive differences = worse than the reference.)

## 1. Builder-code rerun, fresh seeds 5, 6, 7 [EMP-ours, builder code]

Command (CPU 96, 1 thread; output root redirected by `run_b.py`, builder files unmodified):
`python reviews/repro/code/REHAB-VERIFY/run_b.py out/B cam_rehab/B/scripts/exp_b2_evidence.py --regime sparse --strategies cam gate_info gate_gradnorm --seeds 5 6 7`
(the builder used seeds 0-4; 46-85 s per cell).

| seed | init KL | cam final | gate_info final (skip) | gate_gradnorm final (skip) | gate_info - cam | gradnorm - gate_info | learning gain of cam |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.3108 | 0.2637 | 0.2640 (0.848) | 0.2645 (0.869) | +0.0003 | +0.0005 | 0.047 |
| 6 | 0.3085 | 0.2556 | 0.2600 (0.620) | 0.2606 (0.457) | +0.0044 | +0.0006 | 0.053 |
| 7 | 0.3094 | 0.2522 | 0.2598 (0.835) | 0.2654 (0.863) | +0.0075 | +0.0056 | 0.057 |

Every update skipped by gate_info on the fresh seeds is of class "bootstrapped" (698 / 510 / 687 skipped; 0 verified
skipped). Stable rank of the core at the end: cam 12.7 / 10.3 / 13.0, gate_info 14.9 / 12.1 / 14.4 (from 15.3-15.5).

## 2. Independent re-analysis [EMP-ours, own code `code/REHAB-VERIFY/indep_b2.py`]

Skip fractions recomputed from the raw `updates.jsonl` (learning pathways per_decision + frequent, `applied` false)
equal the builder's `skip_fraction` on all 24 cells. Paired by seed; mean [95 % t-interval], exact sign-flip p:

| quantity | builder seeds 0-4 (n = 5) | fresh seeds 5-7 (n = 3) | pooled (n = 8) |
|---|---|---|---|
| gate_info skip fraction | 0.734 [0.558, 0.911] (0.50-0.84) | 0.768 [0.449, 1.086] (0.62-0.85) | **0.747 [0.639, 0.854]** |
| gate_info - cam final KL | +0.0006 [-0.0024, 0.0036], p 0.63 | +0.0041 [-0.0049, +0.0131], p 0.25 | **+0.0019 [-0.0008, +0.0046], p 0.14** |
| same, as a fraction of cam's learning gain (init - final KL) | [-4.3 %, +6.4 %] | [-9.4 %, +25.0 %] | **[-1.4 %, +8.4 %]** |
| seeds where gate_info is worse than cam | 3 / 5 | 3 / 3 | 6 / 8 |
| gate_gradnorm - gate_info final KL | +0.0028 [0.0006, 0.0049], p 0.06 | +0.0022 [-0.0051, 0.0095], p 0.25 | **+0.0026 [0.0008, 0.0043], p 0.008 (8/8 worse)** |
| gate_gradnorm skip fraction | 0.718 (0.41-0.87) | 0.729 (0.46-0.87) | 0.723 |
| stable rank at end, gate_info - cam | +2.29 [1.17, 3.40] | +1.77 [0.80, 2.74] | +2.09 [1.46, 2.73] |

(With n = 3 or 5 the exact sign-flip test cannot go below p = 0.25 / 0.0625; only the pooled n = 8 can.)

## 3. Verdict

**Reproduced with a narrower scope for "no measurable loss".**
- Skip fraction ~75 % (pooled 0.75 [0.64, 0.85]; per seed 0.50-0.85), all skipped updates bootstrapped: reproduced.
- Small-gradient gating is worse than information gating: reproduced and strengthened (pooled 8/8 seeds, p = 0.008),
  although "same skip budget" is approximate (gradnorm skipped 0.41-0.87 vs 0.50-0.85; on seeds 4 and 6 it skipped
  FEWER updates and was still worse).
- Less stable-rank decline under gating: reproduced (+1.8 [0.8, 2.7] on fresh seeds).
- "Final KL unchanged": no loss is detected (pooled CI includes 0), but the fresh seeds are worse in 3/3 (+0.0003,
  +0.0044, +0.0075 nats; seed 7 = 13 % of its learning gain) and the pooled interval allows a cost of up to 8 % of the
  learning gain. The defensible statement is "skips ~75 % of updates at a cost, if any, below ~8 % of the held-out
  improvement (n = 8)", not "with no loss". [EMP-ours]
- Pre-registered refutation criteria (skip outside [0.6, 0.85]; fresh mean gate_info - cam > +0.005; gradnorm not
  worse): none met on the fresh-seed means (0.77; +0.0041; +0.0022), though one fresh seed exceeds +0.005.

Scope: CPU-sized research copy (REHAB-B camsim, d_model 64), synthetic controlled world, live-like sparse regime,
tau = 1e-3 nats fixed (no tau sensitivity), 4 families x 64 decisions. Leakage audit: the gate uses only learner-side
quantities (REHAB-VERIFY_AUDIT.md §3).

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-B | builder statement: "gate_info: skips 73% of updates, final KL unchanged (paired +0.0006 [-0.0024, 0.0036])" (cam_rehab/B/RESULTS.md:40), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | reproduced (skip ~75 %, gradnorm worse 8/8, rank decline reduced); "no loss" narrowed to "no detected loss, cost < ~8 % of the learning gain not excluded; fresh seeds 3/3 slightly worse" |
