# ADV-CAM on CRISP (SYN-WILD): implementability, CAM-scale cost, CAM integration path, deployment failure modes

Reviewer: ADV-CAM (Round 4, session 2; CPU 97, 1 thread). I wrote no design and no Round-1 proposal.
Design under review: `reviews/R3/SYN-WILD/DESIGN.md` (sha256 `9e57ef08…35bf1`) and `PREDICTIONS.md` (`a915e7ab…3b1`),
both committed in a687526b7. I focus on §7, the CrispHead on a frozen φ_v inside REHAB-B's operator, and on the operator
(§1.3) as it would meet CAM's data. CAM Live was read only as source at c8db8c48a. Tags as in README rule 5. Every
number from `reviews/R4/checks/ADV-CAM_on_CRISP_*` is [EMP-ours: ADV-CAM], synthetic, single reviewer, dev-style seeds
0-2, not yet independently rerun.

## 1. Restatement (as it bears on CAM)

- **Unit of protection.** A certified *region* of input space: an axis-aligned box from leader clustering, with
  reference outputs on audit points, a band ε_k and a grade (sealed / closed-form / interval / sampled).
- **The operator** (§1.3), per batch:
  1. assign points to regions by a Gaussian consistency test |y − f| ≤ κ·σ_k·√(1+q);
  2. pool all evidence (exact sufficient statistics);
  3. deploy the pooled solution unless it moves a non-recipient region beyond its band; otherwise anchor or pin;
  4. grow a local gated block, exactly zero on all historical regions (Case 1, no archive), when outside points
     misfit;
  5. re-certify the regions that received consistent data;
  6. (W4) consolidate.
- **Guarantees.** G1 sealed-region bitwise invariance; G2 exact evidence without an archive; G3 banded sup bound,
  closed-form only for affine / LP-able blocks, the sampled grade "only a monitor"; G4 exchangeability coverage;
  G5 recoverability; G6 no archive. §2 lists what is *not* guaranteed: in-region conflicts, bitwise in banded mode,
  normalised forgetting without a metric-aware band.
- **CAM path** (§7):
  - A `CrispHead` replaces or augments `FastBeliefState` (verified: `nn/fast.py:704`, built by `new_fast_state`,
    `nn/model.py:312`). It reads a frozen, versioned φ_v ∈ R^128.
  - Region coordinates are a frozen projection P of (b, e_a, e_g) to d_p ≈ 8-16. Global families are "linear in
    φ_v" and "goal ⊗ φ_v".
  - It learns only from verified, matured outcomes and runs inside REHAB-B's transactional operator (write set
    {evidence, W, ledger}, validators = certificates).
  - The ledger is claimed to be the persistent, lineage-wide retention baseline.
  - Authority only through the existing betting tests.
  - Stage F conditions are compared on REHAB-A's worlds against REHAB-B's persistent analytic head.

## 2. Pre-registration audit

- **No frozen hash was given.** PREDICTIONS.md and DESIGN.md were committed once, after all checks
  (a687526b7, 23:35 UTC). The ordering rests on PROGRESS.md's timestamps: §A written 23:00, pre-run amendment 23:01
  before the 23:04 smoke cell, §C 23:16 before seeds 3-5, C-addendum 23:27 before CRISP-0c ran; file mtime 23:29. It
  cannot be verified from the repository. I record the hashes above for Round 5.
- **Post-hoc material is disclosed and labelled.**
  - CRISP-0b (F1-F4) and CRISP-0c (`seal_revert`) were written after the pre-registered failures.
  - E-B3 broken by the 0b fixes is reported against the design.
  - The A7.1 / A7.4 split into banded and sealed was made before data.
  - This is good practice. ADV-EMP covers the benchmark-level counterexamples.
- **The CAM path has no pre-registered prediction at all.** Table B has no CAM row. §5 says "L6 only after CAM
  Stage F". The §7 benefits ("established outcome predictions are protected on their regions of belief space … the
  head reports where it is certified") therefore carry no refutation criterion. §5 below supplies one.

## 3. Objections (strongest first), with counterexamples

### O1. CAM's binary, mostly-zero verified outcomes break the operator: silence certifies a zero band and freezes the head; onset evidence becomes "conflict"

Check `ADV-CAM_on_CRISP_cam_stream.py` runs SYN-WILD's own prototypes (imported read-only):
- Crisp0b banded with the concat ReLU-RF(512) family, the analogue of "linear in a frozen nonlinear φ_v";
- CRISP-0c sealed with the affine family used on E-B7;
- W0, pooled joint ridge on the same RF family (= a persisted analytic head);
- ridge with forgetting 0.98.

The stream is CAM-like: batches of 8 matured binary outcomes, 4 contexts in 6-d plus a 2-d action, 60 + 60 batches.
The region coordinates *are* the function inputs, which favours CRISP (see O2). Seeds 0-2; ≈ 15 CPU-min in all.
To stay within budget, two rows (CRISP-0b banded affine, W0 affine) were dropped before any of their cells ran
(recorded in the script).

| R1 discovery (new action outside phase-1 support), seeds 0 / 1 / 2 | learns it (gap ≥ 0.25 sustained) | final p̂ on the new cell (truth 0.60) | within-decision ranking accuracy | phase-2 batches pinned or sealed | local blocks | bytes | CPU s per batch |
|---|---|---|---|---|---|---|---|
| CRISP-0b banded, RF | 1/3 | 0.45 / 0.10 / 0.00 | 1.00 / 0.33 / 0.00 | 0 / all / all | 1 / 1 / 0 | 1.07-1.69 MB | 0.17-1.06 |
| CRISP-0c sealed, affine | 1/3 (s1 peaks, ends 0.20) | 0.46 / 0.20 / 0.00 | 0.80 / 0.33 / 0.00 | sealed at batch 61 / sealed 61 / all pinned | 1 / 1 / 0 | 9-113 KB | 0.004-0.036 |
| W0 pooled ridge, RF | 3/3 (3-11 batches) | 0.43 / 0.61 / 0.47 | 1.00 ×3 | — | — | 1.06 MB | 0.036 |
| forgetting ridge 0.98, RF | 3/3 (0 batches) | 0.52 / 0.59 / 0.64 | 1.00 ×3 | — | — | 1.06 MB | 0.011 |

| R2 onset inside established regions, seeds 0 / 1 / 2 | learns it | final p̂ (truth 0.60) | ranking | phase-2 batches pinned | conflict points in phase 2 |
|---|---|---|---|---|---|
| CRISP-0b banded, RF | **0/3** | 0.01 / 0.00 / 0.10 | 0.75 / 0.00 / 0.95 | all / all / 0 (anchored every batch) | 314 / 28 / 472 |
| CRISP-0c sealed, affine | **0/3** | 0.01 / 0.00 / 0.00 | 0.78 / 0.00 / 0.28 | all ×3 | 354 / 28 / 472 |
| W0 pooled ridge, RF | 0/3 (diluted by phase 1; still rising) | 0.22 / 0.16 / 0.25 | 1.00 ×3 | — | — |
| forgetting ridge 0.98, RF | 3/3 (13-36 batches) | 0.38 / 0.35 / 0.44 | 0.98-1.00 | — | — |

The runs whose phase-1 predictions are exactly 0 (R1 seeds 1-2, R2 seed 1) are the zero-band freezes described
below. Maximum deviation of the other contexts' predictions
from their (unchanged) truth in phase 2: CRISP 0.007-0.075, W0 0.004-0.072, forgetting 0.009-0.10. On these streams
the certificates buy no measurable protection of the unchanged contexts over pooled ridge. They cost the new action in
4/6 CRISP runs of R1 (final p̂ ≤ 0.20) and in 6/6 CRISP runs of R2.

**Mechanism (read from the code and the per-run logs).** When the first batch is all zeros (probability 0.97^8 = 0.78
at p = 0.03), every term of the band vanishes:
- rms(y) = 0, so ε_min = 10⁻³·rms(y) = 0 (`crisp0b.py:42, 64`);
- the noise estimate has RSS = 0 and prior s0 = yy/n = 0 (`crisp0.py:249-253`), so the new region's σ_k² hits its
  floor of 10⁻¹² (`crisp0b.py:236`) and κ·sd ≈ 4·10⁻⁶;
- std_k(y) = 0, so the ρ·std term is 0.

The first certified region then has ε_k ≈ 10⁻⁶ (`crisp0b.py:54-66`). Every later pooled move of the global block
violates it, and 13 anchoring doublings do not bring it back inside. The global block is pinned in every batch for the
rest of the stream (pinned 60/60 phase-2 batches in the frozen seeds).
- In R1 the new action lies partly outside the historical boxes, so learning can only come from a local block, and a
  local block is grown only if ≥ 4 outside points misfit by 4× the median region noise. That noise is itself ~0 after
  silence. The result is 0-1 local blocks and a ranking accuracy of 0.0-0.33.
- In R2 the onset happens inside established regions. There the successes are *conflict points*
  (|1 − 0.03| > κ·σ_k ≈ 4·0.17), and the region protects the stale prediction: "old knowledge wins unless W5
  identifies a regime change" (§1.3 step 1). This is what §4 promises for genuine in-region conflicts (RI Thm R1). In
  CAM, though, "an action that used to fail now works" is the signal the learner exists to pick up (Part 6 item 2),
  and CRISP's default discards it at the deployment level.
- R3 is the opposite failure: at p ≈ 0.6 a binary label is always "consistent" (κ·σ_k ≈ 4·0.49 > 1). Under a labelling
  fault on an established capability (truth 0.60 throughout), predicted p̂ on that cell from the end of phase 1 to the
  end of phase 2, seeds 0 / 1 / 2:

  | learner | p̂ on the capability | phase-2 certificate violations | pinned batches |
  |---|---|---|---|
  | CRISP-0b banded, RF | 0.22 → 0.22 / 0.48 → 0.39 / 0.42 → 0.37 | 60 / 3 / 0 | 60 / 0 / 0 |
  | CRISP-0c sealed, affine | 0.02 / 0.13 → 0.13 / 0.13 → 0.15 | 60 / 60 / 60 | 60 / 0 / 19 |
  | W0 pooled ridge, RF | 0.41 → 0.32 / 0.48 → 0.39 / 0.42 → 0.37 | — | — |
  | forgetting ridge 0.98, RF | 0.62 → 0.31 / 0.60 → 0.38 / 0.54 → 0.35 | — | — |

  - Where CRISP had acquired the capability (RF seeds 1-2), it followed the corrupted labels exactly as pooled ridge
    did. Seed 1's trace is identical to W0's: no certificate ever bound. It raised 0-3 violations.
  - Where it "held" (RF seed 0, frozen in phase 1; every affine run, which cannot represent the cell and grew no block
    in phase 1), it protected a capability it had never acquired (p̂ 0.02-0.22 against 0.60).
  - Neither case is the lineage detection §7.3 claims.

Binary outcomes thus sit at the two ends where a Gaussian κ·σ test carries no information: everything is a conflict
(rare successes) or everything is consistent (p near ½).

Note also that CAM's existing `FastBeliefState` is kind-aware, with GLM updates for binary, count and censored
time-to-event outcomes (`nn/fast.py:704-713, 924-945`). A Gaussian CrispHead replacing it downgrades the likelihood.
CRISP's exactness (G2, G5) depends on linear-Gaussian sufficient statistics and does not extend to the GLM kinds.

### O2. In CAM the region coordinates are not the function's inputs, so no certificate grade except "monitor" exists, and its audit points must be stored samples

- §7.1 places the boxes in a frozen projection P(b, e_a, e_g) ∈ R^{8-16} of a 2,304-dimensional input. The deployed
  function is linear in φ_v ∈ R^128, a nonlinear function of the full input.
- A P-box is a union of 2,288-dimensional fibres on which φ_v (and hence f) varies freely. sup_{box}|Δf| is
  therefore not a function of the box, and neither the closed-form nor the interval grade is defined.
- Only the sampled grade remains, which G3 itself calls "only a monitor". Its audit points cannot be drawn from the
  box (a P-coordinate does not determine φ_v), so they must be real stored inputs (φ_v rows).
- That is finite stored-sample protection, the unit §0 rejects (H2/H3: 0/3,840 fresh inputs certified, worst task
  −13…−35 points). It also contradicts G6 ("no raw row is stored at any time").
- G4's coverage bound covers fresh inputs falling inside the *box*. It does not bound |Δf| on them unless the grade is
  closed-form.
- [THM-ours, elementary: f is constant on fibres of P only if f factors through P.]
- **The fix** is to make the region coordinates the function's inputs: boxes in φ_v ∈ R^128 itself. The affine
  closed-form sup over a box, Σ_i h_i|ΔW_i| + |c·ΔW|, is then exact for the linear-in-φ_v family. Whether 128-d boxes
  stay capability-pure enough to avoid permanent interference (and fragmentation, D-SYNWILD-1) is the open question;
  CRISP must test it before any CAM claim.

### O3. Compute and memory at CAM scale: the implemented layout does not scale past ~10^2 growth events

Check `ADV-CAM_on_CRISP_cost.py` measured a Cholesky on 1 thread (0.44 s at D = 2,048, 2.06 s at D = 4,096) and
vectorised gate tests, and computed state from DESIGN §3's table. CAM mapping: φ_v 128-d, D_l = 129, d_p = 16,
M_a = 32. Growth rates are [HYP], swept.

| global family | shifts | regions / local blocks | D | evidence, dense / block-sparse | dense-layout time per quiet / interference batch |
|---|---|---|---|---|---|
| linear φ_v | 10^3 | 1,000 / 100 | 13,028 | 0.63 / 0.02 GB | 225 s / 1,395 s |
| linear φ_v | 10^4 | 10,000 / 1,000 | 129,128 | 62 / 0.19 GB | 2.2·10^5 s / 1.4·10^6 s |
| goal(16) ⊗ φ_v | 10^3 | 1,000 / 100 | 14,948 | 0.83 / 0.22 GB | 340 s / 2,107 s |
| goal(768) ⊗ φ_v | 10^3 | 1,000 / 100 | 111,204 | 46 / 45 GB | 1.4·10^5 s / 8.7·10^5 s |

[EMP-ours timings, THM-ours arithmetic]
- CRISP-0/0b keep one dense A over all blocks and refactorise it for every pooled solve, re-certification and λ
  choice, plus up to 13 anchoring solves per interference batch. Beyond ~10^2 local blocks this is infeasible, against
  CAM's ~60 matured batches per run.
- "goal ⊗ φ_v" with the 768-d goal embedding (§7.1 does not say otherwise) needs 38-46 GB of evidence before any
  growth.
- Explicit excluded-box lists in block specs reach 1.2-18 GB at 10^4 shifts. Vectorised gate tests take 1.3 s per
  query row at 1,000 blocks × 3,000 excluded boxes.
- **Required:** a projected goal (≤ 16-d), block-sparse storage with a block-arrow solver and rank-k updates (the design
  already names rank-B updates for E-B8 h10000), region-id lists and an R-tree. Both open-ended CAM support and the
  zero-band pathology of O1 drive growth up.

### O4. Integration: the operator host is right, but the ledger is not a lineage retention baseline, and validators are self-written

- **What is right.** §7.2 places CRISP inside REHAB-B's `LearningOperator`: one write path; declared write set
  {evidence, W, ledger}; certificate validators; rollback to the previous W and ledger. §7.2 also admits only
  verified, matured outcomes, and §7.4 keeps authority behind the betting tests. All three are correct.
- **Self-written validators.** The same transaction re-certifies recipients, so it writes its own validators' references
  (f_ref, ε_k, σ_k). The certificate validator must read the *pre-transaction* ledger snapshot. Re-certification must
  be a separately declared pathway with its own validator, for example a maximum cumulative drift per region against
  a lineage reference. Otherwise "validators = certificates" can be satisfied by construction.
- **§7.3 is not correct as stated.** G3's certificates are "relative to the last certification". A region that keeps
  receiving data that pass the κ·σ test re-certifies on it, so a slow destructive revision or a labelling fault passes
  every certificate (R3, O1). REHAB-B's `LineageGate`, which keeps the historical best on held-out verified data
  across warm starts, must remain in front. The ledger can feed it, but cannot replace it.
- **Sealed mode in an open-ended CAM.**
  - Sealing at the first growth event pins the global head for the rest of the lineage, and on an open-ended stream
    growth happens early.
  - All later learning goes into isolated local blocks, which generalise like fresh learners on their gate (§2(f),
    the H2 lesson).
  - In R1, CRISP-0c pinned or sealed in 3/3 seeds and learned the new action in 1/3.
- **Exchangeability (G4).** CAM's inputs within a "capability" are histories whose distribution drifts with the
  agent's own policy, so the coverage bound is approximate. CRISP-0 already measures coverage instead.

## 4. Guarantees that survive at CAM scope

- **G2/G5** (exact evidence on the current basis, joint solution recoverable): hold for the Gaussian surrogate on a
  frozen φ_v (tolerance, float64). Recovery is "release certificates and re-solve", one O(D³) solve. That is
  infeasible at the D of O3 without the block-sparse layout.
- **G1** (sealed bitwise): holds only for regions whose active blocks are all pinned. In CAM that means a frozen
  global head, so G1 buys protection exactly where the head no longer learns.
- **G3**: no CAM grade except "monitor" under §7.1's coordinates (O2). With φ_v-coordinates, closed-form for the
  linear family, and relative to the last certification.
- **G4**: approximate under CAM's non-exchangeable histories.
- No CAM decision-level claim is supported. Stage F is untested.

## 5. Minimal decisive experiment (Round 5, CAM lens)

**Separate CrispHead from REHAB-B's analytic head (= W0), REX-CAM and MLP + replay at matched persistent bytes, on
the same frozen φ_v.**
- **Environment.** REHAB-A's controlled worlds, 8-family cycle with warm starts, both regimes, plus two injected
  events per lineage:
  - an onset (an action class switches from p = 0.03 to 0.6);
  - a labelling fault on one established capability.
- **Arms:** CrispHead in banded and sealed mode with region coordinates = φ_v and a kind-aware band floor; W0; W0 with
  forgetting; REX-CAM; MLP + replay; kNN retrieval; `crisp_reset`. Every arm acts through LCL's tilt with
  betting-test α, plus the full-authority diagnostic.
- **Metrics:**
  - per-family held-out verified log-loss and within-decision ranking AUROC against the lineage best;
  - decisions to rank the onset action first;
  - REHAB-B lineage-gate verdict on the labelling fault;
  - share of pinned batches;
  - bytes and seconds per batch.
- **Pre-registered criteria**, ≥ 20 seeds:
  - Success: CrispHead's retention drop on revisited families ≤ 0.005 (normalised) while W0's is ≥ 0.02; onset latency
    ≤ 2× W0-with-forgetting; held-out return ≥ max(W0, REX-CAM, MLP + replay, retrieval) at matched bytes with a
    paired CI > 0; pinned batches ≤ 10 %.
  - Refuted: any pinned share > 20 %, onset never learned in > 1/5 seeds, or no retention gain over W0.

## 6. Verdict

**Do not proceed with the CAM path as specified. Proceed with named changes after CRISP passes its own E-B7/E-B3 gate**
(SYN-WILD §8.4 item 3, which I endorse). The certificate idea is sound and its sealed E-B7 result is distinctive. In
CAM, though, the operator meets binary, mostly-zero, onset-driven outcomes that its Gaussian band and consistency rules
mishandle in both directions. §7's coordinates void every non-monitor certificate grade. The dense layout does not
scale.

Required changes:
1. Region coordinates = φ_v (or prove a bound through P).
2. Kind-aware consistency and an absolute band floor (Bernoulli/Poisson scale), so that silence cannot certify ε = 0.
3. A W5-style onset path that revises in-region predictions when verified evidence contradicts them persistently.
4. Projected goal ≤ 16-d, block-sparse incremental solves, R-tree, id-list specs.
5. Pre-transaction validator snapshots and a re-certification pathway, with REHAB-B's LineageGate kept.
6. A pre-registered Stage F row.

Worth implementing first, in CAM order: (i) the evidence-selected family (exact log evidence) on frozen φ_v inside
REHAB-B's operator, which is cheap and robust but is W0 plus model selection, not certificates; (ii) the region ledger
as a *monitor* feeding REHAB-B's LineageGate; (iii) certificates only after (1)-(3).
