# REHAB-VERIFY A2: decision usefulness of the CAM research copy at matched budgets

Claims checked (cam_rehab/A/RESULTS.md):
- RESULTS.md:116, 128-130 "parametric - frozen **+0.94 [0.57, 1.31]**" normalised return ("decision-useful when it is
  allowed to act").
- RESULTS.md:120, 131-133 "parametric - retrieval **-0.06 [-0.45, 0.33]** ... It is not better than a non-parametric
  episodic retrieval baseline ... and combining the two adds nothing measurable (+0.13 [-0.26, 0.53])".
- RESULTS.md:124, 135-137 "existing CAM: learned (full-authority) policy - its ordinary policy **+0.55 [0.29, 0.81]**
  ... Existing CAM's authority mechanism withholds most of the learned improvement".
(Brief: "parametric beats frozen (+0.94) but equals kNN retrieval; combined adds nothing; the betting gate withholds +0.55".)

## 1. Builder-code rerun, fresh seeds 5-9 [EMP-ours, builder code]

Command (CPU 53, learner child pinned to 53, outputs via the builders' `CAMREHAB_RESULTS` switch, no file edited):
```
CAMREHAB_CPU=53 CAMREHAB_RESULTS=reviews/repro/code/REHAB-VERIFY/out/A taskset -c 53 python cam_rehab/A/scripts/a2_usefulness.py --seeds 5,6,7,8,9
CAMREHAB_RESULTS=... python cam_rehab/A/scripts/analyze_a2.py
```
Seed k = family k of the same world (`family_offset = seed`), evaluator streams 8_000_000 + k: seeds 5-9 are five
families the builders never ran (their seeds 0-4 are registered as development seeds, `"sealed": 0`). All 35 cells
completed (7 conditions x 5 seeds); training decisions per condition 562-615 (matched budget as in the builder run).
Fresh families are easier for the planner: reference success random 0.35 / planner 0.72 (builder families 0.33 / 0.48),
so the planner-random return gap is 0.10-0.51 (builder 0.03-0.29).

Normalised return at 120 episodes, per seed (fresh 5 / 6 / 7 / 8 / 9):

| contrast | fresh per seed | fresh mean [95 % CI] | builder seeds 0-4 | pooled n = 10 [95 % CI], exact sign-flip p |
|---|---|---|---|---|
| parametric - frozen | 0.15 / 0.64 / 0.30 / 0.21 / 0.37 | **+0.34 [0.10, 0.57]** | +0.94 [0.57, 1.31] | +0.64 [0.36, 0.92], p 0.002 |
| parametric - retrieval | -0.08 / -0.06 / -0.48 / -0.37 / -0.50 | **-0.30 [-0.56, -0.03]** | -0.06 [-0.45, 0.33] | -0.18 [-0.38, +0.02], p 0.07 |
| combined - parametric | 0.13 / 0.05 / 0.28 / 0.24 / 0.25 | **+0.19 [0.07, 0.31]** | +0.13 [-0.26, 0.53] | +0.16 [0.00, 0.32], p 0.04 |
| combined - retrieval | | -0.11 [-0.26, 0.05] | +0.07 [-0.17, 0.32] | -0.02 [-0.15, 0.11] |
| retrieval - frozen | | +0.63 [0.33, 0.94] | +1.00 [0.28, 1.72] | +0.82 [0.49, 1.15], p 0.002 |
| cam_live: learned (full authority) - ordinary | 0.27 / 0.00 / 0.10 / -0.01 / 0.02 | **+0.08 [-0.06, 0.22]** | +0.55 [0.29, 0.81] | +0.31 [0.10, 0.52], p 0.008 |
| cam_live - context | | +0.16 [-0.13, 0.45] | +0.42 [0.03, 0.81] | +0.29 [0.08, 0.50] |

## 2. Independent re-analysis [EMP-ours, own code `code/REHAB-VERIFY/indep_stats_a.py`]

Own statistics from raw `result.json` (t-intervals, exact sign-flip permutation p over 2^n assignments, raw return and
raw success alongside the normalised return, and a ratio-of-means normalisation = mean return difference / mean
planner-random gap, which avoids dividing single seeds by small gaps). The builder's table is reproduced exactly on
seeds 0-4 (e.g. +0.941 [0.574, 1.307], -0.061 [-0.451, 0.329]); the builder's own analysis script gives the fresh
numbers above identically.

| contrast | raw return: builder | raw return: fresh | raw return: pooled (p) | ratio-of-means normalised: builder / fresh / pooled |
|---|---|---|---|---|
| parametric - frozen | +0.131 [-0.017, 0.278] | +0.122 [-0.035, 0.279] | **+0.126 [0.044, 0.209] (0.002)** | 0.95 / 0.39 / 0.56 |
| parametric - retrieval | +0.001 [-0.018, 0.020] | -0.080 [-0.181, 0.020] | -0.040 [-0.090, 0.010] (0.045) | 0.01 / -0.26 / -0.18 |
| combined - parametric | -0.003 [-0.051, 0.044] | +0.051 [0.008, 0.094] | +0.024 [-0.008, 0.056] (0.13) | -0.02 / 0.16 / 0.11 |
| cam_live learned - ordinary | +0.066 [0.011, 0.122] | +0.019 [-0.021, 0.058] | +0.043 [0.011, 0.074] (0.008) | 0.48 / 0.06 / 0.19 |

Why the withheld amount shrinks on fresh families (own parse of `cam_live/seed*/logs/decisions.jsonl`): the betting
test granted authority much more often there. Fraction of learning decisions with alpha = 0 and final alpha:
builder 0.97 / 0.70 / 0.36 / 0.47 / 0.25 (final 0.00-1.20); fresh 0.82 / 0.15 / 0.54 / 0.04 / 0.18 (final 0.00, 4.00,
0.56, 3.67, 2.05). On the three fresh families where alpha reached 2-4 the ordinary policy already acts on the learned
values and nothing is withheld (learned - ordinary 0.00, -0.01, +0.02); on the two where alpha stayed ~0 it is +0.27
and +0.10. The amount withheld is a property of how often the betting test fires on a family, not a constant.

## 3. Verdict

**Partially reproduced; two of four headline statements do not hold on fresh seeds.** Pre-registered criteria
(MANIFEST.md): (1) parametric - frozen mean < 0.4 -> met (0.34): magnitude refuted, direction reproduced; (2)
parametric - retrieval CI excludes 0 -> met (retrieval better); (3) combined - parametric CI excludes 0 positive -> met;
(4) cam_live learned - ordinary CI includes 0 -> met.
- Reproduced: the parametric copy improves verified decisions over frozen when allowed to act (fresh +0.34 [0.10,
  0.57] normalised; pooled raw return +0.126 [0.044, 0.209], p = 0.002, 10/10 seeds positive). The builder's +0.94 is
  inflated by per-seed normalisation on development families with small planner-random gaps; in raw return the two
  seed sets agree (+0.13 vs +0.12).
- Reproduced and strengthened: the parametric learner is **not better than kNN retrieval** over its own experience.
  On fresh families it is **worse** (5/5 seeds; -0.30 [-0.56, -0.03] normalised; raw return -0.08 [-0.18, 0.02]).
  "Equals retrieval" should read "no better than, possibly worse than, retrieval".
- Not reproduced: "combining adds nothing". On fresh families combined beats parametric (+0.19 [0.07, 0.31], 5/5) —
  because combined carries retrieval's estimate: combined - retrieval is -0.11 [-0.26, 0.05] (pooled -0.02). The
  defensible statement is "combined = retrieval; the parametric component adds nothing over retrieval".
- Not reproduced as a constant: "the betting gate withholds +0.55". Fresh +0.08 [-0.06, 0.22]; pooled +0.31 [0.10,
  0.52]. Withholding happens on families where the betting test keeps alpha ~0 and vanishes where it grants authority.
All [EMP-ours]; scope: 316 k-parameter research copy, controlled nearly-Markov tasks, frozen-backbone proxy, kernel
"context" proxy (no LLM), 5 + 5 families; families differ between seed sets, so builder-vs-fresh differences mix
seed and family effects.

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-A | builder statement: "decision-useful when allowed to act (+0.94 [0.57, 1.31] normalised return over frozen) but no better than kNN episodic retrieval (-0.06 [-0.45, 0.33]), and CAM's betting gate withholds +0.55 [0.29, 0.81] of it" (cam_rehab/A/RESULTS.md:10-12), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | partially reproduced: usefulness over frozen yes (magnitude ~1/3 on fresh families); not better than retrieval yes (worse on fresh families); "combined adds nothing" and "+0.55 withheld" not reproduced on fresh seeds 5-9 |
