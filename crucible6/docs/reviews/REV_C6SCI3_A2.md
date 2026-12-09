# Independent review: C6-SCI-3 round 2 (WS-STAT): DISC_D3 v3 on Family A v2, the Phase 3 scope

Reviewer: WS-REV (independent; did not write the harness, the verifier or the pre-specification).
Date: 2026-12-09. DEVELOPMENT data only.

**Subject.** `origin/c6/stat-1` 52ce79966:
* `docs/STAT_C6SCI3_A2.md`: pre-specification 42c5a6818 (09:23Z); amendments B9 and R1-R10; results in sections
  11-13;
* `docs/STAT_C6SCI3.md` section 14 (the round-1 errata);
* `statval/a2_bank.py`, `a2_eval.py` and `a2_report.py`;
* `tests/test_statval_a2.py`;
* `evidence/raw/STAT-C6SCI3-A2-20261209/`;
* the run tree `/workspace/crucible6-runs/stat/r2/` (read only).

The rule: DISC_D3 v3 (c6/dx-2 1adb878b5; D6-106).

**Reviewer evidence and compute.** `docs/reviews/rev_c6sci3_a2_evidence/` holds two scripts and their logs. Compute
was about 0.5 CPU-h, all on CPUs 44-45, with taskset outside every wrapper and every shell pinned from its first
command.

## Recommendation: CLOSE C6-SCI-3 for the Phase 3 scope (design A), WITH CONDITIONS

The claims stand. I reproduced from the committed records and the run tree:
* every classification (199 cells, plus the 8 extensions from the run tree);
* every power figure;
* the multiplicity table, including the shared-world sensitivity.

At design A (W 64, S 5), every one of 142 cells HOLDS. The harness reproduces `DiscVerifier(dproto=V3).verify`
exactly, on 7 configurations: the 5 in the committed test and 2 of mine. All of my round-1 conditions were taken up.
The dependence-check fix is clean.

The conditions are documentary. None needs a re-run:
1. **Commit the R3 extension records.** The 8 n = 8,000 extensions are not in the committed evidence: the records
   hold only the first 1,000 subsamples of those cells. Two of them decide design-A classifications (thermal and
   mixing FH-A_k4_E4). I recomputed all 8 from the run tree, and they match.
2. **Cite the scope exactly as below.** In particular:
   * the per-claim size of the least-favourable structure (2.80-3.50%) is above the effective nominal 2.5%. In 8
     design-A cells it is not resolved below the 3.75% tolerance;
   * the multiplicity figure 0/250 is for the A4 structure. Under the least-favourable frozen structure, the
     fresh-seed confirmation bound is about 2.3% per arm (analytic, by independence).
3. **Re-validate the verification path.** The validation is of the in-process verification path. D6-106 ruling 5
   moves learner code to a separate process. That path's bit-equivalence test is a registration prerequisite, and
   if it fails, this validation must be repeated on the new path. This is already ruled; it is restated here because
   it bounds the scope.

## Verdict per item

| # | item | verdict | evidence in one line |
|---|---|---|---|
| 1 | Pre-registration integrity | CONFIRMED | Pre-spec 09:23Z. Banks from 09:32Z; heat-type banks from 10:38Z, after B9 (09:49Z). R1-R7 10:35Z, R8 10:56Z, R9 12:10Z, R10 12:30Z, all before the first evaluation output (13:11Z). Each type's evaluation began after its R10 sources were complete. The per-design verdict code (14:33Z) came after the results, but "Design A is the Phase 3 scope" is in R1-R7 (10:35Z), and the pre-specified per-type verdict is still reported. |
| 2 | Fidelity to `DiscVerifier(dproto=V3)` | CONFIRMED | 26 / 26 tests pass on 44-45. My extended equivalence check (7 configurations: A2 mixing, intake, ignition, thermal reference v2 at p 0.5 and 1.0, and catalysis S 5 with a frozen arm that differs from random) is exact on the verdict, every status, every reproducibility **and generalisation** test field, and every vanish field, including v3's `intervened_excess_ci95_lo`. Both VERIFIED and vanish-INCONCLUSIVE paths occur. |
| 3 | Round-1 conditions R1-R5 | CONFIRMED, one evidence gap | R1: every cell has a learner-like frozen arm with its own seeds; FH cells bind it with kappa_f 4. R2: L and G cells at A1, A4 and C4; FH at S 5 and S 3. R3: 8 of 8 extensions straddled 5% at n 1,000 and ran on independent `ext/` streams, classified on 8,000 only; no straddling cell was left unextended. R4: no cell was infeasible (vacuous). R5: the scope block is in every chunk's metadata. Gap: the extension records are not committed (condition 1). |
| 4 | Does R9 model the Phase 3 confirmation? | CONFIRMED for fresh-seed confirmation; one scope PROBLEM | The confirmation is an independent subsample of the same cell: fresh p_s, fresh frozen seeds, fresh worlds and controls. That is D6-106's re-trained arm on a fresh sealed block. It does not understate dependence for that rule (the shared-seed case is excluded by ruling). But the pools are A4 (frozen at chance), not the least-favourable FH structure. |
| 5 | Recompute headline cells and power | CONFIRMED | 199 / 199 committed-record cells and 8 / 8 extensions (from the run tree) match in k, n, CP bounds and class. Power: A4 k2 8.4-19.0, k4 58.1-92.6; A5 k2 4.3-12.3; C4 k2 4.9-14.9, k4 34.7-70.5. Multiplicity, re-implemented: A4 null base 42/250, Holm 12/250, per-type 0/250; C4 36 / 14 / 0. Per-type confirmation power at k2: 2, 19, 17, 4, 3 of 200 (1.0-9.5%); at k4: 114-185 of 200 (57-92.5%). All equal. |
| 6 | The dependence-check bug (237b59bfb) | CONFIRMED clean | It was a one-line fix inside `dependence()` (`M.draw` → `draw_a2`), with a regression test that passes. Buggy outputs are kept in `r2/discarded/` (ignition, mixing); the re-run outputs are all after the fix. All five banks are reference v2, so `draw_a2` never takes the v1 path in `evaluate_one`. ae53d0d12 → 237b59bfb changes no evaluation code. My recompute of the 200 shared-world families matches (22 / 8 / 0). |
| 7 | The scope statement | PROBLEM (wording; fixed by the text below) | Section 12 is accurate. To be citable it needs three more qualifiers: the secondary-bar status of the FH cells, the structure behind the multiplicity number, and the in-process verification path. |

## Evidence

### 1. Pre-registration integrity

Commit times are from git; output times are from the run tree's file mtimes (UTC).

| time | event |
|---|---|
| 09:23:26 | 42c5a6818 pre-specification |
| 09:27:08 | ee04d9bfd bank builder; `CODE_COMMIT` ee04d9bfd |
| 09:32:16 | first bank part (intake `sets.npz`) |
| 09:49:56 | f7c9cc1b2 B9 (256 worlds for heat types) |
| 10:35:52 | 0b8cc7a17 R1-R7 ("Design A is the Phase 3 scope") |
| 10:38:22 / 10:46:15 | first thermal / ignition bank parts |
| 10:56:49 | f0fa251b7 R8 |
| 12:10:10 | d51b4c45d R9 |
| 12:30:39 | ae53d0d12 R10; `EVAL_CODE_COMMIT` ae53d0d12 (12:30:56) |
| 12:47-13:35 | R10 reference-v2 sources; last per type: intake 12:47, mixing 13:10, thermal 13:33, ignition 13:34, catalysis 13:35 |
| 13:11:22 | first evaluation chunk (mixing) |
| first evaluation per type | mixing 13:11, thermal 13:34, ignition 13:35, intake 13:36, catalysis 14:10 |
| 14:00-14:41 | R3 extensions |
| 14:21:50 | 237b59bfb dependence fix; re-run outputs 14:27-14:40 |
| 14:33:05 | 4b48094ac per-design verdict, reporting only |
| 14:41:56 | `a2_results.json` |

* **R10 cannot be outcome-driven.** It rebuilt the candidate sources with reference v2 and regenerated the heat-type
  worlds before any evaluation output existed. Its trigger was WS-DX's E2 finding and the lead's GO (D6-106), not a
  size result.
* **The per-design verdict is reporting, not a rule change.**
  * It splits the pre-specified per-type verdict by design.
  * Design A's status as the Phase 3 scope was fixed in R1-R7, before evaluation.
  * The pre-specified verdict, NOT VALIDATED for intake, thermal, ignition and mixing because of the S = 3 FH cell,
    is still printed beside it.
* **Code after evaluation began.** Between ae53d0d12 and 52ce79966 only two files changed: `a2_eval.py`, by the
  one-line dependence fix, and `a2_report.py` (reporting).

### 2. Fidelity

* `tests/test_statval_a2.py`: 26 passed.
  * The first run on 45 had 11 failures, all `ModuleNotFoundError: test_statval`: my extraction lacked the round-1
    test module those tests import helpers from.
  * A re-run with it gave 11 / 11 passed.
  * Logs: `logs/a2_pytest_run1_missing_helper.log` and `logs/a2_pytest_run2_rerun11.log`.
* **How strong the committed equivalence test is.** It compares the verdict, the statuses, the reproducibility test
  fields and the vanish `status / hi / lo_drop`. It compares only the *status* of each generalisation part, and not
  v3's `intervened_excess_ci95_lo`, the statistic v3's FAIL rule reads.
* **My extended check (`a2_equiv.py`).** It adds both of those (every field of every generalisation test, and
  `rule` and `intervened_excess_ci95_lo`) and two configurations:
  * thermal reference v2 at p 1.0, a VERIFIED path on a heat type;
  * catalysis S 5 with a WAIT-like frozen arm (Phase 3's S).

  All 7 configurations are exactly equal. Vanish INCONCLUSIVE occurs in 3 of them (intake, ignition and catalysis
  fused); VERIFIED in 4.

### 3. Round-1 conditions

* **R1 (frozen control from initial weights).**
  * `A2Cell` gives every cell a frozen arm drawn from R1's model, with its own S seeds and E_f; the truth enters the
    boundary solve.
  * The FH cells use x_f 0.05, kappa_f in {inf, 4} and E_f in {4, 1}, at S 5 / W 64 and S 3 / W 32.
  * The solution files show delta_frozen = m exactly (e.g. thermal FH-A_k4_E4: 0.0500000000003), with the frozen arm
    binding.
* **R2 (LFC at every S).** L and G cells exist for A1, A4 and C4.
* **R3 (extension rule).** All 8 extended cells straddled 5% at n 1,000:

  | cell | n 1,000 | n 8,000 (independent stream) | class |
  |---|---|---|---|
  | thermal FH-A_k4_E4 | 4.50 [3.30, 5.98] | 3.33 [2.94, 3.74] | HOLDS |
  | mixing FH-A_k4_E4 | 3.70 [2.62, 5.06] | 3.49 [3.10, 3.91] | HOLDS |
  | intake FH-C_k4_E4 | 4.60 [3.39, 6.09] | 4.58 [4.13, 5.06] | UNRESOLVED |
  | thermal FH-C_k4_E4 | 4.50 [3.30, 5.98] | 4.88 [4.41, 5.37] | UNRESOLVED |
  | ignition FH-C_k4_E4 | 4.40 [3.21, 5.86] | 4.54 [4.09, 5.02] | UNRESOLVED |
  | mixing FH-C_k4_E4 | 4.80 [3.56, 6.31] | 4.85 [4.39, 5.34] | UNRESOLVED |
  | catalysis FH-C_k4_E4 | 5.00 [3.73, 6.54] | 4.26 [3.83, 4.73] | HOLDS |
  | ignition FH-C_k4_E1 | 3.80 [2.70, 5.18] | 2.57 [2.24, 2.95] | HOLDS |

  * The extensions use `ext/` rng labels and `-ext` bootstrap streams, i in 0..7999, all unique.
  * No other classified cell's interval straddles its bar.
  * The first-n figures are reported beside the extension figures.
  * Evidence gap: the committed `records_*.npz` hold only the first 1,000 of these cells (condition 1).
* **R4 (infeasible cells).** No cell was infeasible. M3 on natural A v2 worlds was declared unreachable in B3 before
  any run.
* **R5 (scope lines).** Every chunk's `meta.scope` carries:
  * the rule string with v3's sha;
  * the levels sha;
  * the family and block;
  * W, S, the candidate's E, the controls' E and E_f.
* **The round-1 errata** (`STAT_C6SCI3.md` section 14) address every required fix in REV_C6SCI3.md: the scope and
  version naming, the CI-rule explanation, the extension wording, infeasible cells, the frozen control, and the
  omissions.

### 4. R9 and the Phase 3 confirmation rule

* **The rule.** Phase 3 (D6-106 ruling 1): the arm is re-trained from scratch with 5 fresh seeds to the discovery
  checkpoint and verified on an independent sealed block.
* **What R9 does.** `family_outcome` takes each type's confirmation from the same cell's pool at an index outside
  every claim (A4_k1 index 1000 + f under the null; index 800 + f of the k2 / k4 pools for the true type). Each such
  subsample draws:
  * new candidate seed rates;
  * new frozen-arm seed rates;
  * new worlds;
  * new controls.

  That is the fresh-seed, fresh-block confirmation. It does not understate dependence for this rule. The dependence I
  measured earlier (REV_PHASE3_DRAFT) was for shared-seed confirmation, which D6-106 excludes.
* **Where the true effect sits.** The power families confirm the true type from the same k pool, so a real effect
  persists into the confirmation. That is right for a re-trained arm with the same population effect.
* **Scope problem.** The multiplicity pools are the A4 structure: the frozen control is at chance, and the per-claim
  size at k = 1 is 0.8% pooled.
  * At the least-favourable structure (FH-A, per-claim 2.80-3.50%), per-type fresh-seed confirmation is independent
    by construction.
  * Per type, P(first VERIFIED is false) <= 1 - (1 - a)^4 = 10.7-13.3%, and times a it is 0.30-0.46%.
  * So the per-arm FWER is <= 1.5-2.3% (`a2_recompute.py`), still under 5%.
  * Across 6 arms the independence bound reaches about 13%.
  * The 0/250 [0, 1.46%] figure should therefore be cited as the A4 result, with these FH figures beside it.
  * Across-arm statements (e.g. "some Phase 3 arm discovered something") are not controlled at 5% at either
    structure: about 8.5% (A4, CP upper) and about 13% (FH, analytic).

### 5. Recomputation

`a2_recompute.py` reads only the committed records.
* Clopper-Pearson is computed with my own code from beta quantiles.
* The family logic and Holm are re-implemented, not imported.
* The output is in `logs/a2_recompute.log`, as summarised in item 5 of the verdict table.
* Classifications by design:
  * design A: 142 / 142 HOLD;
  * design C: 53 HOLD, 4 UNRESOLVED (FH-C_k4_E4 for intake, thermal, ignition and mixing);
  * k = 0: 30 cells, all 0.00%.
* Nulls and maxima:
  * full rule at k = 1, design A: at most 1.40% (ignition A2, tier 2);
  * the vanish test's own size: 1.45-1.55% (S 5) and 1.30-2.00% (S 3).
* **Secondary bar (3.75%) at design A**, not mentioned in section 12: 8 FH-A cells are UNRESOLVED there:
  * mixing FH-A_k4_E4: 3.49 [3.10, 3.91] at n 8,000;
  * catalysis FH-A_k4_E4: 3.50 [2.45, 4.83];
  * intake FH-A_k4_E4 / E1;
  * ignition FH-A_k4_E4;
  * thermal and mixing FH-A_k4_E1;
  * catalysis FH-A_kinf_E4.

  None is VIOLATED. This means the rule runs at about 2.8-3.5% (one-sided effective nominal 2.5%; declared 5%) when
  a seed-heterogeneous frozen control binds. It is within the declared alpha, and the scope text says so.

### 6. The dependence-check fix

`git show 237b59bfb`:
* `a2_eval.py`, one line in `dependence()`: checkpoints 1..K-1 now use `draw_a2`, as checkpoint 0 did;
* `tests/test_statval_a2.py` adds `test_dependence_uses_the_same_reference_at_every_checkpoint`, which passes here.

The run tree:
* `discarded/dependence-buggy-ae53d0d12/` holds ignition and mixing (thermal crashed, so it wrote nothing);
* `dependence/<type>/A4_block_00..07.npz` were all written 14:27-14:40, after the fix;
* my family recompute from the committed `dep/` records gives base 22, Holm 8 and per-type 0 of 200, equal to the
  report.

No evaluation cell is affected:
* `evaluate_one` calls `draw_a2`;
* `draw_a2` takes the `M.draw` (reference-v1) path only for a bank without O2;
* all five banks have O2.

### 7. The scope text to cite (Phase 3 registration, `statistics.d3.size_in_scope`)

> **Per-claim size of DISC_D3 v3** (lead numbering; declaration sha256
> 0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df; levels.VERIFIER protocol sha256
> e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af) **on Family A v2** (A2-intake, A2-thermal,
> A2-ignition, A2-mixing, A2-catalysis; gen.disc family_a2), validated by WS-STAT round 2
> (docs/STAT_C6SCI3_A2.md, c6/stat-1 52ce79966; evidence/raw/STAT-C6SCI3-A2-20261209) and independently reviewed
> (docs/reviews/REV_C6SCI3_A2.md), **at W = 64 worlds per type and S = 5 seeds per arm**. Candidate E is 4 (E = 1 also
> validated). Controls have E = 4; the frozen control has E = 4 (E = 1 also validated). Candidate structures: M1
> (WS-DX's weak positive) and M2 (learner-like; seed heterogeneity kappa in {inf, 4}). The frozen control is modelled
> as a learner's initial-weights behaviour, including a binding, seed-heterogeneous frozen control (kappa_f = 4). The
> scope is conditional on the round-2 banks (block 60000-63999; 512 worlds per split, 256 for thermal and ignition),
> on the in-process verification path, and on the plug-in model of world and episode sampling.
>
> **Result:**
> * full rule at the boundary <= 1.40%;
> * every least-favourable component <= 3.50%. The worst is the binding seed-heterogeneous frozen control, at
>   2.80-3.50%: above the effective nominal 2.5%, within the declared 5%, and not resolved below the 3.75% tolerance
>   in 8 cells;
> * nulls 0%;
> * the vanish test's own size on passive mixing and catalysis worlds is 1.45-1.55%.
>
> **Multiplicity:** per-type confirmation by an arm RE-TRAINED with fresh seeds, on an independent block (D6-106),
> gave 0/250 false confirmed discoveries per arm (CP upper 1.46%) at the A4 structure. At the least-favourable
> structure the analytic per-arm bound is <= 2.3%. Across 6 arms the bound is about 8.5% (A4) to 13% (FH): claims
> are per arm. The power of that confirmation: 1.0-9.5% at 2x the margin, 57-92.5% at 4x.
>
> **Not covered:**
> * S < 5. At S = 3 a binding seed-heterogeneous frozen control is at the 5% bar: 4.26-4.88%, with 4 of 5 types
>   UNRESOLVED;
> * W other than 64 (and 32);
> * confirmation with shared seeds;
> * Family A v1 heat types under v2/v3;
> * other families;
> * D1/D2;
> * the Phase 3 contrast estimator (round 3);
> * the separate-process verification path until its bit-equivalence test passes;
> * learner structures beyond M1/M2: seed x world interaction, and competence concentrated in chance-rich layouts.

## Required (conditions of closure)

1. Commit the 8 R3 extension records (`<cell>+ext`, 8,000 subsamples each) into
   `evidence/raw/STAT-C6SCI3-A2-20261209/`, with an updated SHA256SUMS.
2. The Phase 3 registration cites the scope text above verbatim, or WS-STAT's section 12 amended to carry its three
   added qualifiers: the secondary-bar status, the structure behind the multiplicity figure, and the in-process path.
3. If the O2 separate-process verification path is not bit-equivalent (D6-106), repeat this validation on that path
   before registration.

## Nice to have

* Extend the committed v3 equivalence test to compare every generalisation test field and `intervened_excess_ci95_lo`,
  and to assert that a vanish-INCONCLUSIVE path occurs (`a2_equiv.py` shows how).
* Add an FH-structure family to the multiplicity pools, so that the least-favourable FWER is measured rather than
  bounded.
* Record the evaluation code commit in each chunk's metadata. Today it is only in the tree-level `EVAL_CODE_COMMIT`
  file, and the last catalysis cells ran on 237b59bfb.

## Reproduction

```
cd crucible6     # a checkout of c6/stat-1 52ce79966 (tests need tests/test_statval.py beside test_statval_a2.py)
taskset -c <lane> python -m pytest -q -p no:cacheprovider tests/test_statval_a2.py                  # 26 passed
taskset -c <lane> python -I docs/reviews/rev_c6sci3_a2_evidence/a2_equiv.py src <tmpdir>            # 7 configurations
taskset -c <lane> python -I docs/reviews/rev_c6sci3_a2_evidence/a2_recompute.py evidence/raw/STAT-C6SCI3-A2-20261209
```

The extension recomputation read `/workspace/crucible6-runs/stat/r2/eval/<type>/<cell>+ext/chunk_*.npz` (the
`frozen:lfc` column), read only.
