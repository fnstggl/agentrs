# PREREG — SWM3 diagnostic D1 (transfer vs budget regime and store composition)

Registered 2026-12-12 ~00:30 UTC, before any paid call of run id `p3x_diag_d1_20261212`. Code: branch `swm3/diag`
(baseline tag `swm3-baseline-20261212` + `experiments/swm3/diag.py` only). Development data only: sales dev probes
S[52:87] (35 tasks), the set used by every earlier A run. Executor ds-flash, thinking off. All arms frozen
(L1/L2/L3 off, learn=False), each probe from a pristine copy. 2 repetitions. Cap $3.50 (estimate $2.9).

Background ($0 forensic analysis of existing artifacts): the earlier pre-registered ablation found learned − fresh
= +0.175 under a hidden 20-turn/40-action cap with the round-1 store (R1: 17 worked examples, 20 rules, mostly
task-strategy and business-policy knowledge). A-R5 (50 turns, visible budget, new store AR5: 71 API-behaviour
facts, 33 mechanisms, 0 examples, 2 rules) shows learned − fresh = −0.010 [−0.11, +0.08], learned − plain +0.016.
In both, the learned arm makes ~4–6 fewer api_search calls per task.

Arms: plain20, fresh20, r5_20 (AR5 store), r1_20 (R1 store) at 20 turns / 40 actions with the current visible
budget line; fresh50, r1_50 at the AB protocol (50 turns).

Hypotheses and readings (score difference, cluster bootstrap over tasks, CI95):
- H1 (budget relief): r5_20 − fresh20 > 0 with CI lower bound > 0. If the CI includes 0 and the point estimate is
  < +0.05, budget relief does not explain the earlier effect for the AR5 store.
- H2 (store composition): r1_50 − fresh50 > 0 with CI lower bound > 0 means the round-1 style of knowledge transfers
  even with budget slack and the later learner-prompt changes cost real transfer. CI including 0 with point
  estimate < +0.05: composition is not the limiting factor at 50 turns.
- H3 (harness): fresh20 − plain20. CI upper bound < 0 means the empty SWM harness itself harms under a tight cap.
- H4 (replication): r1_20 − fresh20; the earlier +0.175 should replicate (expect CI lower bound > 0).
Secondary (descriptive): api_search, errors, actions, capped share, prompt tokens and cost per arm.
No arm, task or repetition is dropped; units incomplete in any arm are excluded from all paired comparisons and
counted. Stopping: cap reached, or all units done. No rerun of this design after seeing results.

## Amendment 1 (2026-12-12 01:06 UTC, after seeing D1 results) — implementation error in arm r1_50
The round-1 system's stored config carries max_turns=20 / max_actions=40, and the runner only overrode the cap when
an arm named one, so `r1_50` actually ran at 20/40 (23.5% capped, 27.0 actions, 255k prompt tokens — the same regime
as r1_20). It is therefore a second sample of r1_20, not a test of H2; H2 is UNTESTED by D1. `r1_50` is kept in the
data under its name and reported as "R1 store at 20/40, replicate".
Correction: runner fixed to always set the cap explicitly; one new arm `r1_p50` (R1 store, AB protocol 50 turns) is
run on the same units (same seed, tasks and repetitions) under run id `p3x_diag_d1b_20261212`, cap $0.90, output
`results/swm3/diag1b/`. H2 is read from r1_p50 − fresh50 paired by (rep, task) with the thresholds stated above.
Caveat recorded in advance: r1_p50 is not interleaved in time with fresh50.
