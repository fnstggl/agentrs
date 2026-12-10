# Team G: proposed registry edits (for the coordinator to merge)

## HYPOTHESES.md

### Update H-J1 / H-J2

| field | new value |
|---|---|
| status | `open, Stage 0 stopped (world 0)`: G1 FAIL, with oracle-in-context pooled N2 ∪ N3 0.22-0.23 (360M), 0.16-0.20 (0.6B) and 0.20-0.23 (1.7B reader check), vs blind 0.17-0.20; a CoT reader fixes single cases (0.6B 14 / 20 vs 0 / 20; LOG f6a1ae5de478) at ~40× CPU; G3 FAIL (NN-copy 0.44 / 0.51 vs blind 0.17-0.20); G2 vacuous; G4 PASS; G5 PASS |
| evidence | LOG cf490cef8918, df6608ba8531, 172cd08d18c1, 23f560691907, ffb6a2f2f6ce, 035c335a3d00, 370de0271df8, 2a40ee55a18c (earlier 15 / family runs: be301d4707eb, d132e65ed3ea, 876d71465a53, 9c809ab330c1, 764e9882bb12, 0d07933d755e, 68354d960850); `dni/teams/G/STAGE0_REPORT.md` |

### New rows (proposed ids)

| id | RQ | hypothesis | decisive discovery test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-G1 | D | From outcome-only PolicyDesk records (≤ 3 attempts), a LoRA adapter on SmolLM2-135M (retrieval off) acquires single-case decisions (N1) above its blind reset and at least as well as a kNN-vote over the same verified records; generic label-preserving surface operators raise accuracy on the never-seen JSON / renamed-key form (X4) | E-G1: arms `base` vs `ops` vs kNN-vote / blind on TA / TB / TC / X4 / F, world 0, 2 seeds + a no-unsolved ablation | (a) partly supported (discovery): seed 0 N1 0.53 vs kNN 0.18 / blind 0.09, seed 1 0.25; acquisition vanishes without the partial-label records; (b) refuted: X4 H items 0-0.03; F drops to 0.47-0.50 | G | LOG 69ca5e467c83, efa3f3b68b7f, a40dd86305e6, 6275098c2759, e4d28cb2b448 |
| H-G2 | D | Verified-hypothesis distillation (PROPOSAL_G1: induced, verification-consistent hypothesis ensemble → soft distillation over generic-operator transfer sets, plus partial-label loss, plus a generic-text KL anchor) beats B1 (FT + replay) by ≥ 5 on N2 ∪ N3 with retrieval off, and the C1 gain survives leaving the bundle operator out | PROPOSAL_G1 §6, tests T1-T6 | open (proposal) | G | – |
| H-G3 | D | A SmolLM2-360M reader LoRA-trained on single-case, oracle-in-context items from 20 disjoint dev worlds passes G1 on world 0 (A* ≥ 0.6 on every family, N2 / N3 forms never practised) without raising blind accuracy on N1-H above 0.3 | G1 / G2 on world 0 with the meta-trained base, after the form fixes | open (recommended next experiment) | G | STAGE0_REPORT.md §8 |

## FAILED_IDEAS.md (lines to add)

- **PolicyDesk-1k Stage 0 at ≤ 0.6B (Team G, world 0).**
  - What failed: the oracle-in-context ceiling fails G1 at SmolLM2-360M (pooled N2 ∪ N3 0.22-0.23, blind
    0.17-0.19), Qwen3-0.6B (0.16-0.20) and Qwen3-1.7B (0.20-0.23). LOG cf490cef8918, df6608ba8531, 172cd08d18c1.
  - What it taught: a frozen ≤ 0.6B reader cannot apply a 9-rule policy given verbatim in context, so every memory
    arm is crippled. Any weight-learner win there is the compilation confound, not evidence of better
    generalisation.
- **J's N2 / N3 forms as specified are copy-solvable** (G3: NN-copy 0.44 / 0.51 on N2 ∪ N3, with oracle stream
  labels, on the 300 evaluated items; 0.41 / 0.48 on all 520; LOG 035c335a3d00). Two reasons:
  - C1 / C2 / X2 / X4 decompose into single cases;
  - X3 has a trivial strategy: answering the lower bound is approved 100 %.
  - What it taught: "never-seen form" is not the same as "not solvable by nearest-case lookup". Novelty must be
    checked against the copier, not only against templates.

## Proposed fixes to DEMO_DESIGN (for Team J / the coordinator)

1. **X3.** Replace "propose an amount in [L, U] that would be approved" with "propose the **largest** whole-dollar
   amount in [L, U] that would be approved outright". Grade it correct iff the amount is approved and lies within
   the X1-style identifiability bracket below the threshold. The current form is solved 100 % by answering L, because
   every rule is monotone in amount.
2. **C2 composition.**
   - Items whose answer is option 1 depend on one single-kind option. They cannot be cross-phase compositions, which
     contradicts §4.4.4.
   - Either accept the exception (current implementation: all three options span two phases; minimal dependencies
     span two phases for 45 / 60), or replace the question with "how many of the options would be approved
     outright?" (0-3). That question needs all options.
3. **G3-resistant primary pool.**
   - Add a copy-resistant subset: N2 ∪ N3 items where both NN-copy baselines (computed with oracle stream labels)
     are wrong.
   - Report Δ_off on that subset next to the full pool, or generate items adversarially until NN-copy ≤ blind + 5.
   - On world 0 the copy-resistant pool is 106 / 280 items (C1 34 / 60, C2 11 / 60, X1 27 / 30, X2 22 / 50,
     X3 2 / 30, X4 10 / 50; `results/copy_resistant_pool_world0.json`). X3 and X4 nearly vanish, so they need
     regeneration, not filtering.
4. **Form-novelty rule.**
   - The account-detail line ("verification …, standing …, tenure … y, limit …") must not be reused in N2 / N3
     forms. In J's C1 example it is reused, which violates the 8-gram rule.
   - The implementation uses "limit …; tenure …; standing …; verification …" for N2 / N3.
5. **Decoder scoring rule.**
   - The mean-token-log-prob rule picks long multi-token codes (escalate:new_payee_review) regardless of the case.
     The sum rule picks `approve`.
   - Report a content-free-calibrated rule (sum minus the "N/A"-prompt sum) as well. Fix the rule on dev world 1
     calibration items before any comparison.
6. **X2 leaks its no-flip answers.** The prompt states the original decision, and half the items do not flip, so
   "copy the stated decision" scores 0.50.
   - Measured: the 360M and 0.6B readers copy it on 13-15 / 15 items and get 0 / 8 flip items right.
   - Fix: do not state the original decision, or grade X2 on flip items only, with chance reported.
7. **G2's F criterion is passed by a constant `approve` reader.** F is 54 / 60 approve.
   - Fix: build F with at least half documented non-approve outcomes (D7, H8′, H1′, H5′).
   - Then gate F against the majority-class baseline.
8. **G1 at ≤ 1B.** Either:
   - meta-train the shared base reader on disjoint worlds (H-G3); or
   - make Qwen3-1.7B (or larger, GPU-authorised) the primary reader if it passes G1.

### More FAILED_IDEAS lines (E-G1)

- **Generic surface operators as a route to form transfer** (Team G, E-G1; LOG efa3f3b68b7f, 6275098c2759).
  - What failed: training a 135M LoRA on verified PolicyDesk records with random line permutation / JSON-list /
    fragment / lower-case rewrites gave no accuracy on hidden-rule X4 items (0-0.03). The JSON / renamed-key form
    stays unsolved.
  - What it taught: surface diversity without the target vocabulary does not create semantic re-mapping at 135M.
- **Partial-label (exclusion) training without an anchor** (LOG 69ca5e467c83).
  - What happened: it acquires covered rules (N1 0.53), but F (documented behaviour) drops 0.90 → 0.50, and seeds
    disagree (N1 0.25).
  - What it taught: exclusion sets are the main signal in outcome-only streams; the ablation without them collapses
    acquisition (LOG e4d28cb2b448). They need a retention anchor and a learning-rate schedule.
