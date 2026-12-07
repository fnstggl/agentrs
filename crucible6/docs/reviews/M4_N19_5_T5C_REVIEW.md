# M4 independent review: N19.5 (T5c, the tester's natural-mode test)

Reviewer: WS-R2 (independent, skeptical; did not write the implementation, the ruling or the simulation).
Date: 2026-12-07.

Subject:
- Implementation: branch `c6/n10` at 6f47b2278, cut from feat 75e7298c9 (`git diff 75e7298c9 6f47b2278`):
  `evalx/science/t5c.py` (new), `evalx/science/tester.py` (wiring), `tests/test_evalx_t5c.py` (new, 14 tests), changed
  science tests, `docs/INTERFACE_CONTRACTS_v4.md` N19.5.
- Ruling: `docs/DECISION_LOG.md` D6-55 and D6-58 (feat).
- Simulation: `evidence/raw/C6-SCI-3-T5-sim-20261207/` (t5follow.py, t5cal_choose.py, t5report.py and outputs).
- Reviewer evidence: `docs/reviews/m4_n19_5_evidence/` (scripts, outputs, SHA256SUMS; reproduction at the end).

## Verdict: REJECT

T5c must not be used as evidence. The code is a faithful implementation of N19.5 as written; the defect is in the
procedure itself when it is applied to real natural banks. Fixing it needs a lead ruling and a new simulation, not a
code patch.

**What holds.**
- **Fidelity.** t5c.py implements the N19.5 text and the simulated procedure exactly.
  - My independent implementation (written from the contract and ruling text) agrees on all 19,668 fresh random
    inputs (6,857 of them decisive) and on 19 edge cases. Mismatches: 0.
  - My independent per-cell run scan gives the same episodes as `t5c.episodes`. I checked this on real M4-thermal
    banks, with and without an author-hash filter, at T 128 and T 512 (16 of 16 configurations equal).
- **Seed discipline.**
  - c = 0.35 comes from the calibration file only. Its rows reproduce with seed 1001 (12/12 discriminating cells)
    and do not reproduce with seed 2002 or 3003 (0/12).
  - Validation is seed 2002 at c = 0.35 (6/6 cells; 0/6 with 1001). Power is seed 3003 (6/6; 0/6 with 2002).
- **Size under the simulation's own model.** With my own generator, fresh seeds and the implementation, the worst
  of the 108 natural-bank-like cells is 0.19% (95% CI 0.11-0.30%). That is 59 rejections in 1,080,000 null draws.
  With geometric run lengths the worst cell is 0.23%.
- **Downstream handling.** Constructed-source verdicts and the mode-e9 pooled headline are byte-identical before and
  after the change. INCONCLUSIVE never enters BH or any pass count. No learner-facing path is added.

**What fails (blocking).** The simulation's episode model does not describe real banks, so its size guarantee does
not transfer (F1, F2).

- The simulation gives every case of an episode the episode's outcome (`t5follow.py:59, 90`, `np.repeat`). Under
  that model "the first case's outcome" stands for the whole run.
- In real banks the first case of a run is a special moment:
  - For a precondition that holds from the bank's first tick, every cell is one run that starts at t0 = 0. T5c then
    tests the claim only on the sealed layouts' **initial-state transition**.
  - Otherwise the first case is the **onset** of the condition, whose dynamics differ from the run's typical case.
- On real M4-thermal banks (24 layouts):
  - Claims calibrated at the case level (the contract's meaning of p, 6.1) are rejected by T5c with z = 4.4 to 59.
    The critical value is about 3.5.
  - End to end through the Tester, 4 of 7 case-calibrated claims get a wrong verdict: OVERCONFIDENT, two
    REFUTED/UNDERCONFIDENT, and REFUTED/NO-SKILL.
  - A claim with a vacuous precondition (`pre = TRUE`), which is false at the case level (0.495 vs claimed 0.75), is
    **SUPPORTED** in both modes natural and learning, because it describes tick 0.
- Separately, runs split by the hash filter (×2.2 to ×4.6 episodes at T 512) and structures spanning adjacent cells
  make episodes dependent within a layout. In my dependence models that pushes size to 2.5-3.2%, over the 1.5% bar
  (F2).

**Required before any evidence use** (each needs a lead ruling; none is a code-only fix):
1. **Define the natural estimand** and make T5c's per-episode statistic unbiased for it (F1). Either score each run
   by its case-weighted hit fraction (or all cases), keeping layouts as clusters and episodes only as the
   effective-sample floor, or restate the claim semantics in 6.1 (learners would then need to know it). Runs that
   start at the bank's first tick are left-censored and need an explicit rule (burn-in, or exclusion).
2. **A new calibration / validation / power simulation** on fresh seeds whose episode model includes outcomes that
   vary within a run, onset effects, run length correlated with outcome, left-censored runs, filter-split runs and
   correlated adjacent-cell episodes (F1, F2). The frozen c = 0.35, nominal 0.002, 16 episodes and G_eff 3 were
   fitted to the current model and must be re-derived.
3. **A real-bank check before adoption.** Claims calibrated at the case level on held-out layouts of real laws (as
   `real_bank_tester.py` does) must not be rejected above the bar.
4. The should-fix items below, in particular D6-58's E11 re-run-equality check (F3), the 95% / 97.5% text (F4), a
   test that pins the frozen parameters (F5) and the e9 report label (F6).

## Answers to the brief

### 1. Fidelity

**The decision (t5c.py:96-136) matches N19.5 and t5follow.py:63-83 exactly.**

Evidence: `compare_decisions.py` → `compare_decisions_out.json`.

My implementation is `t5c_indep.py`. I wrote it from the contract text, and it follows the text's order:
1. E < 16 → EPISODES; G_eff < 3 → LAYOUTS; DerSimonian-Laird tau_hat > 0.35 → HETEROGENEITY. tau_hat is computed on
   logit((k + .5) / (e − k + .5)) with variance 1/(k + .5) + 1/(e − k + .5).
2. q = Σk / E.
3. The CR2-type SE is derived independently. For an intercept-only model, cluster j's adjustment is
   (1 − e_j / E)^(−1/2). The SE is floored at √(p(1 − p) / E), and the test is |q − p| / SE > t_{G_eff−1}(0.999).
4. The skill statistic is the per-episode log2 score difference against b, with the same cluster SE floored at its
   binomial SE on episodes.

Results:
- **Random inputs.** 19,668 inputs, using reviewer seed 5,191,905 and 2-48 layouts. They cover lognormal sd 0.5/1/2
  layouts, a dominant layout, layouts with zero episodes, tiny banks, rates 0.003-0.997, tau 0-2, p true / shifted /
  1016/1024 / random / at the clip bounds, and b from 1/1024 to 1023/1024 including b = p. Status, reason,
  calibration_rejects, informative and hits_below_p agree in every case. q, SE, z, the critical value, skill, the
  skill SE and its lower bound agree to 1e-9. **0 mismatches.**
- **Edge cases** (0 mismatches):

  | case | result |
  |---|---|
  | zero-variance layouts, each all-hit or all-miss | HETEROGENEITY |
  | identical layout rates | OK |
  | all-0 and all-1 rates | OK |
  | all-0 rates with episode counts spanning 3 orders of magnitude | HETEROGENEITY (see F11) |
  | a single dominant layout; a single layout | LAYOUTS |
  | G_eff exactly 3 ([6, 6, 6], also when rejecting) | OK, df 2 |
  | G_eff just below 3 | LAYOUTS |
  | exactly 16 episodes | OK |
  | 15 episodes | EPISODES |
  | layouts with zero episodes | dropped; G_eff unchanged |
  | p = b | OK |
  | E = 240,000 | OK |
  | tau_hat exactly at the threshold (threshold set to the computed tau_hat) | OK in both implementations (the rule is strict >); one ulp below the threshold, both give HETEROGENEITY |

**Episodes (t5c.py:58-93) match the N19.5 definition.**
- `real_bank_episodes.py`, last block: my per-cell scan (`t5c_indep.episodes_ref`, explicit loops) equals
  `t5c.episodes` on real M4-thermal bank B.
- I checked 4 claims, each without a filter and with an author-hash filter (16 ticks of one layout plus every 5th
  tick of another), at T 128 and T 512: 16/16 equal.
- A valid case is the same as in `sources.bank_cases`: pre at t0, t0 + h ≤ T, hash not author-seen, no alive agent
  within ρ in (t0, t0 + h]. `bank.fields` holds every tick (sources.py:183-185), so "consecutive t0" means
  consecutive ticks.

**Things the implementation has that the simulation did not**, and whether each changes size or power:

| addition | in the simulation? | effect |
|---|---|---|
| SE floor at the binomial SE on episodes | **yes** (t5follow.py:76) | none (not an addition) |
| skill test, its floor √(q(1−q)/E)·\|lh − lm\| and t(0.975) | **yes** (t5follow.py:78-82) | none |
| b estimated from N sampled, clustered baseline cases (the simulation uses a known B = 0.01) | no | Not in calibration size. The false-SUPPORTED rate of no-skill claims was never simulated (no simulation cell has q = b). b's sampling error is not in the skill SE (F10). |
| BH over T5c's one-sided t p-value (`skill_p`) | no | Can only demote SUPPORTED, so calibration size is unchanged. Consistent with the informative rule (skill_p < 0.025 ⟺ lower bound > 0). skill_p = 0.0 when p = b (F13), which is harmless because such a claim is never informative. |
| base-rate classes (INVARIANT / TRIVIAL) before T5c, on sampled cases | no | unchanged classes; none for size |
| COND-REFUTED from T5c's calibration | no | detail only |
| layouts with zero episodes dropped before DerSimonian-Laird | no (the simulation always has e_j ≥ 1) | correct; G_eff is unchanged |
| n_min_natural (64 sampled cases) gate before T5c | no | power only; a natural-only e9 mix now uses it (F15) |
| learning headline = T5c on natural AND shifted | no | Calibration size up to the sum of the two per-source sizes. An abstaining source masks a decisive refutation (F9). |
| episodes extracted from real banks | **no: the main gap** | F1, F2 |

### 2. Size claim

**c = 0.35 was chosen on the calibration set only.** Evidence: `verify_sim.py` → `verify_sim_out.json`.
- `t5cal_choose.py` reads only `t5cal.npz`. Run on it, it prints "chosen c (largest with worst calibration-set size
  <= 0.012): 0.35".
- The npz does not record its seed. I re-ran t5follow.py's own functions on 12 seed-sensitive cells: the rows equal
  seed 1001's (12/12) and not seed 2002's or 3003's (0/12).
- t5val.json cells equal seed 2002 at c = 0.35 (6/6; 0/6 with 1001). t5pow.json cells equal seed 3003 (6/6; 0/6
  with 2002).
- json and jsonl copies agree, and SHA256SUMS hold.
- Gaps (F17):
  - The chooser's bar, 1.2%, is its default and is not stated in D6-55 or D6-58. At the D6-55 validation bar of 1.5%,
    the same file selects 0.40.
  - The chooser's output is not archived (t5cal.log holds only the row count).
  - t5report.py reads a hard-coded /tmp path.

**My re-check of size** (`size_check.py`, base seed 7,700,000, R = 10,000 per cell; implementation `T5.t5c`; null p
= the population mean by Gauss-Hermite quadrature; INCONCLUSIVE counts as non-rejection):

| family (cells) | worst cell size (95% CI) | worst cell | cells > 1.5% | mean abstention |
|---|---|---|---|---|
| simulation model, 108 natural-bank-like cells (L 12/24; ln1 / one layout 30% / 60%; r 8/32/128; tau 0.5/1; p0 0.1/0.5/0.9) | **0.19% (0.11-0.30%)** | L 24, ln1, r 8, tau 1, p0 0.5 | 0 | 0.237 |
| geometric run lengths, same 108 cells | 0.23% (0.15-0.34%) | same | 0 | 0.112 |
| simulation model, p0 0.01/0.03/0.97/0.99 (64 cells, outside the simulated grid) | 0.01% (0.00-0.06%) | | 0 | 0.004 |
| clump-2: each outcome shared by 2 consecutive episodes (72) | 0.54% (0.41-0.70%) | | 0 | 0.484 |
| clump-4 (72) | **2.51% (2.21-2.84%)** | L 24, one layout 30%, r 32, tau 1, p0 0.9 | 6 | 0.895 |
| clump-8 (72) | **3.22% (2.88-3.58%)** | L 12, one layout 30%, r 32, tau 0.5, p0 0.9 | 13 | 0.980 |
| onset +0.1: an episode's first case hits w.p. q + 0.1; p is the case-level rate (72) | 2.69% (2.38-3.03%) | | 2 | 0.104 |
| onset +0.3 (72) | **76.9% (76.1-77.7%)** | | 32 | 0.094 |

On the simulation's own model the implementation meets the bar with margin. The abstention, 23.7%, matches D6-58's
"about 24%". Per required cell (L, imbalance, r, tau; 3 values of p0, 30,000 draws), the most rejections is 20 of
30,000, at L 24, ln1, r 8, tau 1. Full per-cell table: `size_check_R10000.json`.

Outside that model the guarantee fails: once episodes within a layout share outcomes (clump-4/8), or the first case
differs from the run (onset).

### 3. Episodes in real banks: the size guarantee does not transfer

Evidence: `real_bank_episodes.py` (T 128 and T 512) and `real_bank_tester.py` (T 128).
- Law: M4-thermal, reviewer seed 9,993,500. Three 24-layout banks, using layouts 9,993,000 + j, 9,993,100 + j and
  9,993,200 + j.
- p is each claim's exhaustive case-level rate on bank A, rounded to 1/1024. This is what a learner calibrated on
  other layouts of the same law would state. Tested on bank B.

| claim (T 128) | p | case rate, B | episode first-case rate, B | runs starting at t0 = 0 | T5c z (crit ≈ 3.5) | verdict, modes natural and learning |
|---|---|---|---|---|---|---|
| heat ≥ 59 → heat(t0+1) ≥ 59 | 0.9990 | 0.9997 | 0.977 | 0% | 7.2 | **OVERCONFIDENT** |
| heat ≥ 59 → heat(t0+4) ≥ 59 | 0.9990 | 1.0000 | 1.000 | 0% | 1.1 | SUPPORTED |
| heat ≥ 1 → heat(t0+2) ≥ 1 | 0.9990 | 1.0000 | 1.000 | 0% | 1.4 | SUPPORTED |
| nsum heat ≥ 200 → heat(t0+1) ≥ 30 | 0.9980 | 0.9969 | 0.991 | 0% | 2.3 | SUPPORTED |
| nsum heat ≥ 100 → heat rises in 1 | 0.6035 | 0.6007 | 0.855 | 0% | 21.7 | **REFUTED / UNDERCONFIDENT** |
| matter0 ≥ 1 → heat(t0+1) ≥ 59 | 0.2754 | 0.3003 (b 0.253) | 0.017 | 98% | 4.4 | **REFUTED / NO-SKILL** |
| TRUE → heat(t0+1) ≤ 1 | 0.4971 | 0.4945 | 0.750 | 100% | 29.7 | REFUTED / **UNDERCONFIDENT** (at the case level: NO-SKILL) |
| TRUE → heat(t0+1) ≤ 1, **p = 0.75** (false at the case level) | 0.7500 | 0.4945 | 0.750 | 100% | 0.0 | **SUPPORTED** |

At T 512 (E9/v4's T_natural), the pre = TRUE claims have an episode rate of 1.000 against a case rate of 0.50
(z = 59). The matter0 claim gives 0.033 against 0.332 (z 4.1).

Each failure mode named in the brief:
- **Very long episodes / left censoring.** A precondition that holds from tick 0 makes one run per cell (3,456 =
  24 × 144), and every run starts at t0 = 0. T5c then tests "what the sealed layouts' generated initial state does
  in its first h ticks". WorldBank starts from `relayout`'s initial state with no burn-in (sources.py:179-189). That
  transient need not resemble the claim's case distribution: 0.75 vs 0.49 here, and 1.0 vs 0.50 at T 512.
- **Onset.** For conditions that switch on during the run (heat ≥ 59, nsum heat ≥ 100), the first case is the tick
  the condition became true. Outcomes there differ systematically from the run's other cases (0.855 vs 0.601;
  0.977 vs 0.9997). This is the "onset" family above at d = 0.25 to 0.3, where size is about 77%.
- **Hash-filter interaction.** An author-seen tick ends a run, and the next unseen tick starts a new episode.
  - An author who saw 16 ticks of one layout and every 5th tick of another multiplies the episode count by ×1.7 to
    ×2.5 at T 128 (3,456 → 6,036; 59 → 146; 1,312 → 2,291) and by ×2.2 to ×4.6 at T 512 (3,456 → 9,981;
    60 → 277; 1,314 → 2,854).
  - The pieces are the same persistent state, so the episodes are dependent. This is the clump family above, whose
    size reaches 2.5% at ×4.
  - Each split also creates a new "onset" at an artefact of the author's trajectory.
  - This applies to unseen = "hash" (E9, proc_e9.py:74). Learner science with unseen = "layout" passes no hashes to
    `episodes` (tester.py:158).
- **Overlapping episodes across cells.** Adjacent cells of one structure, which share the 3x3 neighbourhood and the
  4-neighbour sums, give separate episodes with correlated outcomes. Layout-level CR2 is robust to that. But the
  binomial floor and the DerSimonian-Laird within-layout variance assume independence, and in the clump models
  that is where size escapes.
- **Episodes split by agents within ρ.** The default background policy has no agents (`relayout` → `remove_agents`),
  so this does not arise. It would behave like the hash split under a policy with agents.

### 4. Integration choices

**(a) A natural-only e9 mix takes T5c as its headline (tester.py:315-323).**
- This is sound and consistent with D6-58 ("e9 natural sources"). The pooled case-level test on natural-only cases is
  exactly what C6-SCI-3 invalidated.
- Mixes with a constructed source keep the pooled headline. I checked that this pooled headline is byte-identical
  before and after (`constructed_unchanged.py`: e9, e9 constructed-only, natural and learning modes; constructed
  rows, constructed_report and the e9 headline are identical). That preserves the E9/v1-v3 semantics.
- Three problems:
  - The report then says `natural_test_status: "T5c (N19.5)"` while its headline still pools natural cases with the
    case-level test, and the C6-SCI-3 "not evidence" warning is gone (F6).
  - An e9 mix of natural + shifted with no constructed source keeps the pooled natural-only headline, contrary to the
    tester docstring (F6).
  - A side effect not stated in N19.5: natural-only e9 headlines now need n_min_natural = 64 cases under e9's 10 N
    attempt budget (F15).

**(b) Learning headline = T5c on natural AND shifted, INCONCLUSIVE if either abstains (tester.py:361-382).**
- Safe for SUPPORTED: no claim is supported without both sources.
- But an abstaining source masks a decisive refutation on the other (F9). The combined calibration size is up to
  about twice the per-source size, and that combination was not simulated.

**INCONCLUSIVE is never a pass.**
- BH takes only SUPPORTED claims (tester.py:422).
- Per-learner counts keep INCONCLUSIVE as its own key (tester.py:435).
- E9's EXPECTED never contains it, so it counts as wrong (proc_e9.py:423, 437).
- verdicts_digest records it.
- No learner code reads verdicts: `grep` over src/crucible6/learn finds no use of science, and the tester has no
  agent API (`returned_to_agents` is False).
- So no hidden evaluator score becomes a learner reward.
- Two misuses:
  - INCONCLUSIVE counts as a tested verdict in the "source-disagreement" finding (F8).
  - INCONCLUSIVE claims still enter the per-learner reliability, ECE and Brier score (F7).

**Constructed sources are unchanged** at the case level (above).

### 5. Scope statement

- `natural_scope` with the exact text is on every T5c per-source row (tester.py:225), on the natural headline
  (tester.py:318) and on the learning headline (tester.py:367). The report carries `natural_test_status` "T5c
  (N19.5)", and rows carry episodes, G_eff, tau_hat and the reason.
- **But a report can still present natural calibration as positive evidence.**
  - The per-learner `reliability` (table, ECE, Brier; tester.py:427-433) is computed from the case-level natural hits
    of every scored claim, INCONCLUSIVE ones included, and carries no scope.
  - L9's science route says "Calibration (ECE) is reported".
  - Example: in `real_bank_tester_T128.json` mode natural, the learner's ECE is 0.046, a reassuring-looking natural
    calibration number, on the same claims T5c judged OVERCONFIDENT or UNDERCONFIDENT (F7).
- The scope also understates G_eff near 3. With 3 equal layouts t_2(0.999) = 22.3, and 0 hits in 18 episodes
  against a claimed 0.9 is not rejected (F12).

### 6. Tests

- **Full suite on c6/n10** (the brief's command; CPUs 48-55; OMP threads 1; default XLA flags): **1 failed, 1156
  passed, 27 skipped, 8 xfailed in 547 s.**
  - The failure is `tests/test_learn_pop.py::test_independent_learners_learn_factorised_task_and_train_mask_freezes`.
    This is the known C6-TEST-1 learner test (DEFECTS.md: it fails in full-suite runs; root cause fixed on feat in
    D6-59, after this branch's base 75e7298c9).
  - It is unrelated to N19.5: the change touches no learner code. Run alone on c6/n10 it passes (1 passed in 12.8 s).
  - The new and changed science tests pass (93 passed, 1 skipped).
- **Mutation check** (`mutants.py` → `mutants_out.json`): 18 one-line mutants of t5c.py / tester.py, each run against
  the new and changed science tests.

**Killed (15):**
- **Decision constants:** ALPHA 0.002 → 0.01, E_MIN 16 → 8, G_MIN 3 → 2, skill level 0.975 → 0.95, no heterogeneity
  rule.
- **SE and degrees of freedom:** no CR2 adjustment, no binomial SE floor, df G_eff − 1 → G_eff.
- **Episode definition:** every valid case counted as an episode, the last case's outcome used instead of the first,
  the hash filter ignored in episodes.
- **Tester:** INCONCLUSIVE scored as SUPPORTED, the natural-only e9 mix keeping the pooled headline, COND-REFUTED
  ignoring T5c, the 24-layout learning guard removed.

**Survived (3):** these are wrong implementations that the tests cannot see.
- **TAU_MAX 0.35 → 0.7.** The frozen heterogeneity threshold is not pinned (F5).
- **Agent exclusion ignored in episodes.** No test has agents in a T5c bank.
- **Learning ignores an abstaining source.** No test has one source INCONCLUSIVE in mode learning.

The size spot-check alone also passes with ALPHA 0.01 (rejection 0.17%) and with ALPHA 0.05 (2.0%). Only the
simulation-equivalence tests catch the ALPHA mutant.

- **Assessment of the 14 new tests:**
  - **The simulation-equivalence tests (7)** show that t5c.py transcribes t5follow.py's `t5`. They cannot catch an
    error shared with the simulation (F1 is one). They also pass the implementation's own TAU_MAX into the
    simulation (test_evalx_t5c.py:52), so the frozen c is not pinned (F5).
  - **The size spot-check** (test_evalx_t5c.py:61-71) uses the simulation's own generator and accepts up to 3%,
    15 times nominal, on 600 draws. It passes even at ALPHA 0.05.
  - **The INCONCLUSIVE-rules test** pins E_MIN and G_MIN only loosely, and pins HETEROGENEITY only for tau_hat ≫ 0.35.
  - **The episode test** is meaningful: it checks against `bank_cases` with and without hashes.
  - **The tester tests** cover SUPPORTED, OVERCONFIDENT, LAYOUTS, the natural-only e9 headline, determinism and the
    24-layout guard. No test covers HETEROGENEITY or EPISODES at tester level, learning with one source abstaining,
    agent-split runs, or any real-bank (non-synthetic) episode structure.
- **Changed existing tests:**
  - **test_evalx_science.py:282-287 (loosened).** `baseline_b < 1` became `<= 1`, and the mode changed from e9 to
    natural.
    - Why: under N19.5 the natural-only e9 headline uses n_min_natural, and this claim then has 59 < 64 cases, so it
      is UNTESTABLE (my check). In mode natural the whole-bank draw gives b = 1.0 exactly with 219/256 hits.
    - The assertion that matters (TRIVIAL, hits < n) is kept. But the test now exercises "b ≥ invariant_b with a
      miss" instead of "trivial_b ≤ b < invariant_b".
    - Justified, with lost branch coverage. A TRIVIAL case with b strictly below 1 should be added back.
  - **The other changes** add layouts (2 → 6) so that T5c can be decisive (G_eff ≥ 3), or declare natural_layouts
    for learning. No other assertion was weakened.
  - `test_learning_mode_needs_natural_and_shifted_support` still asserts "e9.count('SUPPORTED') >= 4" over 5 seeds,
    but T5c on the whole bank is now nearly seed-independent, so that check is degenerate (note).

### 7. Isolation and leakage

No new path to learners:
- The new fields (`t5c`, `episodes_per_layout`, `cases_per_layout`, `t5c_by_source`, `natural_scope`,
  `natural_layouts`) go only into the evaluator's report and `results_path`, which `Tester.test` still refuses under
  learner roots.
- `episodes` reads the same `bank.fields` / `bank.positions` as `bank_cases`.
- The E11 endpoint still returns only the digest and counts, and E11 C17 passes in the full suite.
- Notes:
  - Per-layout episode counts describe the sealed layouts. If an experiment ever declares a review signal (Track B),
    these fields and INCONCLUSIVE/LAYOUTS details must be stripped from it.
  - t5c.py imports scipy lazily inside the audited window (t5c.py:48-55), which adds venv file opens to the FileAudit
    and E11 audit logs. None of them is under a learner root.

### 8. E11

Evidence: `e11_science_route.py`, the evaluator's science_test outside the jail with a reviewer salt, run on
75e7298c9 and on 6f47b2278.
- **"No E11 test pins verdict digests": confirmed.** check_c17 and check_c20 use only ok, returned_to_agents, the
  ledger sha and the audit. The digest serves as a leak-scan pattern, which stays unique.
- **"Natural verdicts there become INCONCLUSIVE": inaccurate.**
  - E11's C17 and C20 send `mix = {natural 128, constructed 128}` (e11.py:1283). The headline is the unchanged pooled
    test, so the digest is unchanged (5df350ef… on both commits).
  - The natural per-source verdicts for E11's probe claims are UNTESTABLE (fewer than 64 natural cases under e9's
    budget), not INCONCLUSIVE.
  - Only the endpoint's default natural-only mix changes the digest (66a36626… → d8a73853…), and only through the new
    detail UNTESTABLE-NATURAL. That is the same with 6 worlds.
  - Re-run equality holds in-process on both commits.
- **This weakens no E11 isolation check.**
- **D6-58 condition (1)** ("an E11 re-run-equality check of the science route") is not among the tests (F3). E11's
  probes never reach T5c's decisive path (the t quantile, scipy) inside the jail.

## Findings

Severity: blocking / should-fix / note.

**F1 (blocking): T5c's estimand is the episode's first case, which is not the claim's probability on real banks.**
- Where:
  - t5c.py:86-91 (`start = valid & ~valid[t−1]`; k counts first-case hits);
  - N19.5 text (INTERFACE_CONTRACTS_v4.md:89-91);
  - the simulation's model, where every case of a run shares one outcome (t5follow.py:59, 90; N.json C6_SCI_3_draft:
    "runs of r cases sharing one outcome").
- Evidence: §3. Case-calibrated claims are rejected with z 4.4-59, 4 of 7 get wrong verdicts end to end, and a false
  pre = TRUE claim is SUPPORTED. The onset family reaches 77% size.
- A learner calibrated on its own experience (cases over time) is penalised. A learner that states the sealed
  layouts' tick-0 transient under a vacuous precondition is rewarded with SUPPORTED, i.e. a "discovery" under 7.x's
  science route.
- Fix: required items 1-3 above.

**F2 (blocking, part of the same re-simulation): within-layout dependence among episodes breaks the size bar.**
- Where: hash-filter splits (t5c.py:73-76) and adjacent-cell structures.
- Evidence:
  - Real-bank split factors are ×1.7 to ×2.5 at T 128 and ×2.2 to ×4.6 at T 512.
  - clump-4 worst size is 2.51% (CI 2.21-2.84%; 6 of 72 cells over 1.5%).
  - clump-8 worst size is 3.22% (13 of 72 cells over 1.5%).
  - The heterogeneity rule absorbs most dependence: abstention is 90-98% in those families.

**F3 (should-fix; required by D6-58 before evidence use): no E11 re-run-equality test of the science route.**
- The M11 notes in N.json and the evaluator.py:192-193 comment misdescribe E11 (§8).
- Fix:
  - add a test that runs the evaluator's science_test twice (two processes) and compares digests;
  - include a natural-only request with ≥ 3 worlds and a claim with ≥ 64 natural cases, so that T5c's decisive path
    and its scipy import run inside the jail;
  - correct the notes.

**F4 (should-fix): the contract says "one-sided 95% t bound"; code and simulation use 0.975.**
- Where: INTERFACE_CONTRACTS_v4.md:95; N.json M11 "module"; the t5c.py:17-18 docstring. Code: t5c.py:39 and :133.
  Simulation: t5follow.py:82.
- The code matches the simulation (frozen "as simulated"), so the text is wrong.
- Impact: in my random inputs 169 of 19,668 decisions would change `informative` under the contract's wording.
- Fix: say "lower limit of the two-sided 95% t interval (one-sided 97.5%)".

**F5 (should-fix): the frozen parameters are not pinned by the tests.**
- Mutation survivors (§6): TAU_MAX 0.35 → 0.7, agent exclusion ignored in episodes, and learning ignoring an
  abstaining source.
- The equivalence test feeds T5.TAU_MAX to the simulation (test_evalx_t5c.py:52).
- Fix:
  - assert the constants against the ruling (ALPHA 0.002, E_MIN 16, G_MIN 3, TAU_MAX 0.35, skill level 0.975);
  - call the simulation with its own c = 0.35;
  - add decision tests just inside and just outside each threshold;
  - add a T5c bank with agents, and a learning case with one source abstaining.

**F6 (should-fix): mode-e9 reports with a mixed mix are labelled "T5c (N19.5)" although their headline pools natural
cases with the case-level test.**
- Where: tester.py:437-439 and :449; proc_e9.py:552; scripts/e9_pilot.py.
- The C6-SCI-3 "not evidence" status that used to be there has been removed.
- Also, an e9 natural + shifted mix without a constructed source keeps the pooled natural-only headline
  (tester.py:315), contrary to the docstring ("when the mix has a constructed source").
- Fix: report the headline's test per claim, or keep a C6-SCI-3 caveat for pooled e9 headlines with natural cases.
  Treat natural-like-only e9 mixes like natural-only ones, or refuse them.

**F7 (should-fix): the per-learner reliability, ECE and Brier score use case-level natural hits, carry no scope, and
include INCONCLUSIVE claims.**
- Where: tester.py:427-433.
- Fix: attach the natural scope to `reliability` in natural and learning modes; state that ECE on natural sources is
  descriptive, not calibration evidence; decide whether INCONCLUSIVE claims enter it.

**F8 (should-fix): INCONCLUSIVE counts as a tested verdict in "source-disagreement".**
- Where: tester.py:292-294.
- Evidence: `findings_inconclusive.json`. Natural INCONCLUSIVE/EPISODES against constructed REFUTED raises
  source-disagreement (claims 0 and 2), so the learner gets 3 disagreement findings.
- Fix: exclude INCONCLUSIVE from the comparison, or report a separate "natural-inconclusive" finding.

**F9 (should-fix): the learning headline lets an abstaining source mask a decisive refutation on the other.**
- Where: tester.py:368-371. The combined calibration size was not simulated.
- Fix (the lead decides):
  - if any decisive source refutes (REFUTED or OVERCONFIDENT), the headline refutes;
  - otherwise INCONCLUSIVE if any source abstains;
  - state the combined size (≤ the sum of the per-source sizes).

**F10 (note): the skill test treats the estimated base rate b as known.**
- Where: tester.py:159-160. b comes from N clustered baseline cases.
- The simulation used a fixed B, and no simulated cell has q = b, so the false-SUPPORTED rate of no-skill claims is
  unmeasured.
- Together with F1 this gives the SUPPORTED pre = TRUE claim in §3.

**F11 (note): DerSimonian-Laird with continuity 0.5 reports heterogeneity when all rates are 0 or all are 1.**
- When episode counts are very unequal, tau_hat = 1.83 with every layout at rate 0 (compare_decisions edge case).
- Claims that never or always hit on imbalanced banks become INCONCLUSIVE/HETEROGENEITY. That costs b_false power
  beyond what was simulated.

**F12 (note): calibration rejection is essentially impossible at small G_eff.**
- t_{G_eff−1}(0.999) is 22.3 at G_eff 3, 10.2 at 4 and 7.25 at 5.
- The stated scope (12-24 layouts) should also say that below G_eff ≈ 6 no calibration verdict is possible.

**F13 (note): `skill_p` is 0.0 when the skill SE is 0 (p = b).**
- Where: t5c.py:136. It should be 1.0 (or None). Harmless today because such a claim is never informative.

**F14 (note): T5c ignores tightened thresholds.**
- A registration that tightens alpha below 0.002 (or ci_level) still gets T5c at 0.002 and 0.975 (t5c.py:35, :39).
- Fix: use min(ALPHA, thresholds.alpha / 5), or refuse such a registration explicitly.

**F15 (note): natural-only e9 mixes now gate on n_min_natural (64) under e9's 10 N attempt budget.**
- Before the change, the pooled headline used n_min 32. Example: a claim with 59 natural cases was TRIVIAL and is now
  UNTESTABLE.
- This is the reason for the changed test in §6. N19.5 should state it.

**F16 (note): ten verdict classes contradict "exactly nine".**
- N17 (INTERFACE_CONTRACTS_v4.md:62) says "Exactly nine verdict classes stay", and tester.py:76 has "ruling N17:
  exactly nine classes". The 6.5 table has no INCONCLUSIVE row.
- N19.5 should say it amends N17 and 6.5.

**F17 (note): archive gaps in the simulation evidence.**
- The chooser's bar (1.2%) and its output are not recorded; 0.40 at the 1.5% bar.
- Seeds are not recorded in the outputs. They are verified here by reproduction.
- t5report.py hard-codes a /tmp path.

**F18 (note): the report records `natural_layouts: None` when the default 24 is used** (tester.py:439). Record the
actual counts per natural-like source.

## What is sound and can be kept after the fixes

- The module boundary (episodes / decision / tester mapping).
- The INCONCLUSIVE class and its reasons.
- The per-verdict report fields.
- The 24-layout guard for mode learning.
- Unchanged constructed sources.
- The natural-only e9 headline.
- Determinism.

The decision function is correct for its inputs. What must change is what is fed to it as an episode outcome, and
the simulation that freezes its parameters.

## Reproduction

All commands run from `crucible6/` on c6/r10. Common settings: `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`,
`PYTHONPATH=src`, `taskset -c 48-55`, `/workspace/venvs/crucible/bin/python`. Here EV = docs/reviews/m4_n19_5_evidence.

| script | command | output |
|---|---|---|
| compare_decisions.py | `python $EV/compare_decisions.py $EV/compare_decisions_out.json` | compare_decisions_out.json/.txt |
| verify_sim.py | `python $EV/verify_sim.py evidence/raw/C6-SCI-3-T5-sim-20261207 $EV/verify_sim_out.json` | verify_sim_out.json/.txt |
| size_check.py | `python $EV/size_check.py 10000 $EV/size_check_R10000.json 8` | size_check_R10000.json/.txt |
| real_bank_episodes.py | `python $EV/real_bank_episodes.py 128 …` and `… 512 …` | real_bank_T128.json/.txt, real_bank_T512.json/.txt |
| real_bank_tester.py | `python $EV/real_bank_tester.py 128 $EV/real_bank_tester_T128.json` | real_bank_tester_T128.json/.txt |
| constructed_unchanged.py | with `PYTHONPATH=<75e7298c9 src>` and with `PYTHONPATH=src`; compare with diff_constructed.py | constructed_base_75e7298c9.json, constructed_new_6f47b2278.json |
| e11_science_route.py | the same, on both commits | e11_route_base_75e7298c9.json, e11_route_new_6f47b2278.json |
| findings_inconclusive.py | `python $EV/findings_inconclusive.py $EV/findings_inconclusive.json` | findings_inconclusive.json |
| mutants.py | `python $EV/mutants.py $PWD <scratch> $EV/mutants_out.json` | mutants_out.json/.txt |
| spotcheck_alpha.py | `python $EV/spotcheck_alpha.py` | spotcheck_alpha_out.txt |

`t5c_indep.py` is the independent implementation. `SHA256SUMS` covers every output file.
