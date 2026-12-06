# Crucible 6.0 — independent review of the E5/v4 evidence (workstream F, Track D)

Reviewer: workstream R. Date: 2026-12-06. Under review: the registered E5/v4 procedure (ACCEPTANCE_MANIFEST
`679e40130`; F.json section "E5/v4" at `c6/f db901cb92`, sha256 `e74b4f1e...43b6`; implementation pinned at
`5df14acb6`; D6-21 placebo-distribution test with K = 10 and margin 2; preconditions P1-P3, any failure of which makes
the run INVALID), run at clean `db901cb92`. Evidence record `c6/f 828a566a4 crucible6/evidence/E5v4.json`; raw output in
`/workspace/crucible6-runs/acceptance/E5v4/20261206T071316Z-db901cb92/`. CPUs 96-103. The fresh clone was deleted
afterwards. Scripts and outputs are in `docs/reviews/m2_e5v4_evidence/`.

## Verdict: **confirm, with scope limits.** The run is VALID and E5 PASSES under E5/v4.

**Scope:**
* Track D: scripted controllers with privileged knowledge and a privileged design search.
* 7 designed v2 worlds on the reference backend, horizon 64.
* **Not blind.** The variants passed E5/v1 and were seen under v2 and v3; the parameters were set after the v2 data.
  The procedure itself was validated on 6 disjoint development variants before registration.
* **One construction** across all variants (F-6).
* Generated worlds (reported section, G1G3 pre-L17): **0/3**, with no wire or chamber machine found in any of them.
* This is an engineering capability only, not evidence of learning.

---------------------------------------------------------------------------------------------------------------------

## 1. Integrity
* `sha256sum -c SHA256SUMS`: all OK. Every `raw.files_sha256` entry in the record matches the raw file, and
  `registered_F.json` hashes to the pinned `e74b4f1e...`.
* `git diff 5df14acb6 db901cb92 -- crucible6/src crucible6/tests` is empty, so the code run is exactly the pinned
  implementation. `src_dirty` is false.
* Timeline:
  * proposal commit at 07:12:09;
  * registration at 07:12:55;
  * evidence run from 07:13:16 to 07:15:01, one run.
  
  The raw `evaluation` and `verdicts.json` give PASS, and the record agrees with both.

## 2. Recomputed from the raw output (`recompute.py` → `recompute_raw.json`, my own D6-21 code)
* **Criteria:** E5v4.1-E5v4.7 each hold in **7/7** variants.
* **Assertions:** no structural assertion and no precondition fails in any variant. I checked independently that
  each test has exactly K = 10 distinct placebos, that each placebo is the same size, disjoint from the test, within
  Chebyshev distance 2, inside the Track-D-built field, and bond-matched, and that the registered parameters were used.
* **Recorded verdicts:** my recomputed effect, placebo maximum, bound and functional verdict equal the recorded ones
  for all 21 tests (7 variants × 3).
* **Numbers** (identical in all variants unless noted):
  * Composite under excise: effect **12**. Placebo effects are all 0, so the bound is 2 and the margin over it is
    **10**. The positive control (excise the wire part) scores 12, a margin of 10.
  * Composite under unbond: effect 12 against a bound of 2.
  * Chamber alone under excise: effect 12 against a bound of 2. Its positive control (excise the second chamber
    cell) scores 6, a margin of **4**.
  * Idle control: 0 target reactions.
  * Invariant records in 39 branch reports per variant, plus the factual run, the idle run and construction: no failures.
* **Preconditions:**
  * P1: the chamber holds its full reactant load (12/12 for each of the two reactant species) at both checkpoints.
  * P2: the factual branch fires 12 target reactions at both checkpoints, against a floor of 4.
  * P3: chamber-site heat during field construction peaked at 65, below the gated activation of 100.
  * Reported but not gated: heat during filling peaked at 88 (89 in threshold3), and at **93** before S0. That is
    only 7 below activation; P1 at S0 is what guards against thermal conversion of the reactants.

## 3. Re-execution from a fresh clone at `db901cb92`, instrumented (`rerun_instrumented.py`)
I re-ran 2 variants drawn at random (excitability, refractory1) and then the other 5 as well. All 7 results are
**identical** to the raw `full[variant]` after dropping wall-clock fields.
* **No state edits.** The state handed to `ref.step` always equals the previous tick's output: 1,033 ticks per
  variant (1,065 in threshold3), 0 mismatches.
* **Plain replay.** Replaying the construction log with plain `ref.step` reproduces the construction world exactly
  (905 ticks; 937 in threshold3).
* **Elementary actions only:** MOVE, TURN_L, TURN_R, GRASP, RELEASE, ATTACH, PUSH, ACTIVATE, WAIT.

## 4. Could the placebo test fail? Is the field inert, or is the outcome insensitive?
* **The measurement detects real effects with resolution 1.** A dose-response check (excise placebo 0 and also
  remove k reactant units from the chamber in the counterfactual) gives a measured effect of exactly **k** for
  k = 1, 2, 3 in 7/7 variants. The positive controls register 12 and 6. A placebo that cost the machine output would
  therefore be seen, and the test would fail if any placebo cost 10 or more of the 12 reactions.
* **The all-zero placebo effects are partly a saturation artefact.** The factual branch converts the entire design
  load (12 of 12) by tick **20** (17 in threshold3, 24 in refractory3) of the 64. At the registered horizon the
  outcome therefore ignores any perturbation that only delays reactions by up to about 40 ticks.
* **The field is not perfectly inert, but close.** Of the 10 composite-excise placebos, 3 (4 in refractory3, 0 in
  threshold3) shift reaction timing and matter elsewhere (O2/O3 diverge at +16), and 8 change heat (O4).
  * The largest gap in cumulative target reactions at any tick is **1** in five variants, 3 in refractory3 and 0 in
    threshold3. Each returns to 0 by the horizon.
  * At an unsaturated horizon of 16 the verdict still holds: the test effect is 8 against a placebo maximum of 1 in
    five variants, 3 against 0 in refractory3, and 11 against 0 in threshold3.
  * The functional verdict is therefore robust. The separation is narrowest in refractory3, where the outcome ramps
    slowly.
* **The unbond placebos cannot fail here.** Unbonding inert field translates diverges in no observable at all
  (0 of 10 placebos, every variant). E5v4.2 rests on the test effect, 12 against a bound of 2. It shows that bonds
  matter; it is not a placebo-calibrated result.
* **For E5/v5:**
  * use an unsaturated or time-resolved outcome, such as cumulative target reactions at several horizons or the
    time to the k-th reaction, so that the placebo distribution has variance;
  * add a calibrated positive control of moderate size;
  * report the placebos' secondary observables (O2-O4) beside the D6-21 total.

## 5. What I could not check
* The v2 invariant functions themselves; I relied on CD's tests and the recorded results.
* The development-set run, which was not required.
* Whether a generated world can host the machine. The reported section found no design in 3/3 worlds, so nothing
  was tested there.
