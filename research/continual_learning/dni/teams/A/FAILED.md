# Team A — failed / discarded ideas (what each taught). Run ids refer to dni/lab/LOG.jsonl.

- [A-F1] **One-class conformal regions (PPCA, k=10-150, or class-conditional feature Mahalanobis) as the protected
  region** — exact (bitwise) and well covered (0.989 of unseen old inputs), but a region fitted to old data alone
  contains 64-96 % of a 45-90°-rotated task's inputs and 93-98 % at 180° while the old column is 16-27 % accurate there
  (diag/region_sep.py); rotation acquisition 0.30 vs fresh 0.87 on 50-task mnist_shift; PPCA state 8 MB.
  Taught: one-class density protection blocks acquisition exactly where the old function is wrong; the region test
  must see the alternative (the new data) at protection time. — run 90c335ec3345.
- [A-F2] **Constant conformal level per growth event** — each later gate leaks α of the old mixture, so leakage adds
  over growths (avg forgetting 0.017, worst 0.07 over 50 tasks; protected fraction min 0.61). Taught: use a summable
  schedule α_k = α·6/(π²k²) (v2: 0.002 / 0.025). — run c2875b1b8c12.
- [A-F3] **Global takeover by a fresh column trained with replay of a 50/task buffer** — never certified (old-buffer
  accuracy 0.52-0.67 vs 0.85-0.94 for the isolated model): one small column cannot re-learn many isolated old tasks
  from 50 examples each. Taught: consolidation must be local (one parent's territory) and start from a copy of the
  parent. — debug runs only, not logged (10-task smoke).
- [A-F4] **Certified takeover with 50 held-out points per territory** (v3) — gives backward transfer on rotations
  (final 0.686 > acquisition 0.634) but the 50-point no-regression test admits bad promotions: worst-task forgetting
  0.175, overall 0.771 < replay 0.790. Taught: a statistical certificate needs a stated error probability and a
  larger held-out pool, or it is just replay with extra steps. — run 0364e694484f.
- [A-F5] **Read-only first-layer laterals as the reuse mechanism (H-A2)** — no forward transfer: at 200 ex/task CRG-D
  acquires 0.553 with 3 lateral parents vs 0.562 without; even PNN with ORACLE routing is only +0.010 over a fresh
  learner (+0.005 at 1,000 ex/task). Taught: "new units read old units" is not reuse unless the old features are
  general; on mnist_shift the features of one transform are nearly useless for another. — runs d5cb0a2e5608,
  e499ef604ae1, f2ddc8a1f652.
- [A-F6] **Certified gate on class-incremental CIFAR-100 from scratch** — the gate (new-vs-old discriminator at the
  conformal threshold) almost never opens: acquisition 0.042, final 0.040 vs replay 0.144; loosening to α = 0.2 gives
  0.288 / 0.091 with forgetting 0.21. Ceiling diagnostic: even all 1,800 old images certify only 17-29 % of new-class
  images at α = 0.01. Taught: on overlapping natural-image class sets the certificate's price (Prop. 3) is paid in
  full; label-free certified growth needs representations that separate regimes (TV → 1) before it can protect them.
  — runs dcd38e9bdb02, 2ef74b4cd00d; diag/cifar_gate_ceiling.py.
- [A-F7] **Hybrid: plastic replay trunk under certified columns, growth on immediate held-out gain** — the rule never
  fires (2 columns in 50 tasks) because the trunk fits every current task; forgetting arrives later (0.055); the hybrid
  is just replay (0.840 vs 0.866 for the 8M dense model). Taught: growth must be triggered by measured future
  interference / saturation, not by immediate gain. — run a15f2b9f5e0e.
- [A-F8] **ITG: interference-triggered growth (H-A4)**, pre-registered (HYPOTHESIS_CARD_HA4.md). Design: trunk 1000 +
  replay; a certified column when the held-out interference of a candidate trunk update exceeds 0.02. Result:
  - 100-task mix, seed 0: final 0.746 (perm 0.795, rot 0.689); 39 columns; 10.3M total / 5.3M active.
  - The trigger isolates the wrong regime: 29 of 46 rotations went to columns, only 10 of 54 permutations.
    Rotations interfere inside the trunk (shared inputs, conflicting features); permutations do not.
  - The isolated rotations then hit the certified-gate lockout (column-served certified fraction 0.33).
  - Per-update interference ≤ 0.02 still accumulates to 0.109 forgetting on trunk-served tasks over 60 updates.
  - What it taught: measured interference tells you *where sharing hurts*, but isolating exactly there is wrong when
    the inputs overlap. Isolation needs separability; interference marks overlap. A per-update interference bound
    does not bound cumulative forgetting.
  - Run fa5783412c41; early stop by coordinator rule 4.
- [A-F9] **STG: separability-triggered growth (H-A5)**, card HYPOTHESIS_CARD_HA5.md. A task goes to a certified column
  if the new-vs-old gate opens on ≥ 0.9 of its inputs; otherwise it goes to the replay trunk plus a gated pointer.
  - 100-task mix, seed 0: final 0.816 (perm 0.865, rot 0.758). Killers: D-1000 0.856, NC-route 0.773.
  - The trigger split exactly as intended: 53 of 54 permutations to columns, 45 of 46 rotations to the trunk.
  - But trunk-served inputs put 0.29 of their weight on perm columns. The trunk alone scores 0.879 on them, the
    model only 0.758.
  - What it taught: a *chain* of one-sided gates, each certified only against the past, is not future-proof. A
    column's gate is arbitrary on inputs of regimes that appear after it, and a pointer cannot veto it reliably.
  - Label-free routing has to compare against all regimes at test time (a global argmax, like NC-route), which
    gives up the "exactly zero on old regions" certificate.
  - Even the capture-free counterfactual (≈ 0.871, inferred, not run) would only tie dense + replay at 1.8M.
  - Run 597d19959eec. The first attempt with ITG pointers was stopped at task 29 and not saved.
