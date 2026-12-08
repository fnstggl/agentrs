# R2-PROT — proposed KB entries (format kb/SCHEMA.md; for the coordinator to merge)

Collected from R2-PROT_on_H2.md §7 and R2-PROT_on_H3.md §7. Evidence files: reviews/R2/checks/R2-PROT_on_*.

## from R2-PROT_on_H2.md
Claims:

- [C-R2PROT-1] PSM's `locked_digest()` does not cover the dependency closure of protected reads. Each of these
  mutations changed protected outputs with the digest unchanged (out of 1,495 probes):
  - unlocked values of sealed banks (read by probes protected in later banks): 10 changed;
  - gate type (`sig`→`mask`): 54; (`sig`→`sigwm`): 934;
  - signature-hash constants `_SIG_C` (generated at import from numpy's Generator, not stored): 1,193;
  - `sigwm` gate with written bitmaps cleared: 541.

  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json
- [C-R2PROT-2] A softmax-weighted PSM state loaded in a fresh process under numpy AVX2 dispatch
  (`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`) changed 51/797 protected probe outputs (≤ 64 ulp,
  4.4e-16 abs). The load succeeded and the digest was unchanged. Uniform weights: 0/797. Thread count 1→2: 0/797.
  `clr.verify` fresh-process verification reported FAIL and named `numpy_dispatch` — [EMP-ours]
  reviews/R2/checks/R2-PROT_on_H2_env.json
- [C-R2PROT-3] The H2 total of 895,063 bitwise probe re-evaluations comprises ≤ 419,697 distinct synthetic probe inputs
  (≈ 2.1 evaluations each) in 72 runs, on one host, one numpy build and one SIMD dispatch target. No operating condition
  was varied, so it is a regression test of the implementation, not a per-query reliability estimate (DIRECTIVE §11 H)
  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_count.out
- [C-R2PROT-4] PSM Theorem 1 survived adversarial *authorized* operation sequences and arbitrary batch composition:
  - authorized operations: contradictory, 1e300, NaN and inf targets on protected inputs; 40 consolidation rounds;
  - batch composition: permuted order, chunks, singletons, NaN, huge and random rows in the batch;
  - thread count 1 vs 2.

  Result: 0 protected bits changed — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json, _env.json
- [C-R2PROT-5] PSM state files carry no checksum, and cfg and read-path code are unverified. Each of these loads
  without error:
  - an edited cfg (`gate: mask`): 54/1,495 probes changed;
  - float32-cast values: 299/1,495;
  - a reversed signature array: 417/1,495;
  - a load override under `python -O`, because the config check is an `assert`: 54/1,495.

  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json

Open questions:

- [Q-R2PROT-1] How to verify an append-only protected closure incrementally? The requirement: old locked rows and
  sealed banks unchanged while new locks are added. `clr.verify` hashes whole state-dict leaves and would flag every
  newest-bank write. A Merkle or prefix hash over (bank, slot, lock epoch) is a candidate.
- [Q-R2PROT-2] Cross-host bitwise identity of softmax read weights: a correctly rounded `exp`, fixed-point weights, or
  per-host-class scoping with an environment fingerprint and refuse/downgrade on mismatch?

Disagreements:

- [D-R2PROT-1] H2 §10: "silent memory or disk corruption is *detected* by the locked-state digest" vs R2-PROT: the
  digest covers locked rows, address maps, signatures and sealed flags. It does not cover the unlocked sealed-bank
  values, the gate config or the signature function that protected reads depend on. Detection holds only for the
  hashed subset — status: open; fix proposed in §5.

## from R2-PROT_on_H3.md
Claims:

- [C-R2PROT-6] Committed-displacement projection does not cover secondary write paths. With Adam + committed
  projection on the live weights, a deployed EMA copy (β = 0.99) drifted 0.024–0.033 relative on protected probes
  over 5 tasks, while the live weights stayed ≤ 3.4e-14. Projecting the EMA increment with a protector built from
  the EMA copy's own activations: ≤ 2.1e-15 — [EMP-ours] reviews/R2/checks/R2-PROT_on_H3_breakers.json (B1)
- [C-R2PROT-7] Dense null-space protection in float64 is not step-size or horizon independent.
  - Protected drift grows linearly with lr for one SGD commit: 1e-7 at lr 1e6.
  - It also grows linearly with the number of futile Adam commits on a new input just outside the protected span:
    1.1e-9 relative after 5,000 commits, with zero learning progress. That exceeds H3's 1e-9 failure threshold.

  — [EMP-ours] R2-PROT_on_H3_breakers.json (B2)
- [C-R2PROT-8] Argmax/top-1 routing on a projected router is retention-compatible in floating point only with a
  margin certificate. Probes with relative router margin ≤ 1e-15 switched expert at the first projected Adam update
  in 9–20 of 20 trials; margins ≥ 1e-14 did not switch in 200 steps — [EMP-ours] R2-PROT_on_H3_breakers.json (B3)
- [C-R2PROT-9] H3 learner persistence does not cover the learning operator's closure:
  - a saved state loads silently into `proj="grad"`, with 0.29 anchor drift after 2 tasks;
  - binding keys are regenerated from the seed, neither stored nor hashed (seed + 1 ⇒ 1.11 drift on load);
  - `RoutedNSPLearner` persists no protectors (0.28 drift after a restart and 2 tasks, vs 1.4e-15).

  — [EMP-ours] R2-PROT_on_H3_breakers.json (B4, B5)
- [C-R2PROT-10] With Adam, projecting gradient *and* committed displacement (`both`) is as exact as committed-only
  projection (`disp`) — ≤ 1.3e-15 vs ≤ 2.6e-14 — and far more plastic:

  | metric (cig, 20 tasks, 3 seeds, unless stated) | disp | both |
  |---|---|---|
  | displacement energy kept at hidden sites | 4–45% | 82–99% |
  | task-1 just-trained accuracy | 0.29–0.45 | 0.88–1.00 |
  | final accuracy | 0.089 | 0.480 |
  | final accuracy, perm (12 tasks) | 0.47 | 0.75 |

  — [EMP-ours] R2-PROT_on_H3_plasticity.json
- [C-R2PROT-11] For every operator, including unconstrained Adam, the fraction of new-task gradient energy outside
  the span of 10 anchors/task at hidden sites fell to 4–9% (task 10) and 1.6–2.5% (task 19) on cig, with 157 and 67
  of 257 null dimensions still free: plasticity is bounded by residual energy, not nullity (independent confirmation
  of H3 Thm A3 / C-H3-4's mechanism) — [EMP-ours] R2-PROT_on_H3_plasticity.json

- [C-R2PROT-12] (supporting H3) `kns-ridge-m2` on 100-task class-incremental Gaussians, 3 seeds. Over all 200
  anchors and 10 checkpoints:
  - 0 anchors misrouted and 0 route changes;
  - end-to-end anchor drift ≤ 3.7e-15, growing with tasks from ≈ 5e-16 to ≈ 3e-15;
  - test routing 0.970–0.978, final accuracy 0.888–0.897, worst-task drop 0.12–0.14 — reproduces H3 C-H3-10.

  End-to-end anchor retention is empirical: router decisions are not protected — [EMP-ours]
  reviews/R2/checks/R2-PROT_on_H3_router_s{0,1,2}.json

Open questions:

- [Q-R2PROT-3] Can dense projection be given a horizon-free floating-point guarantee? Candidates: periodic exact
  re-imposition of protected outputs, compensated (Kahan) weight updates, or integer or fixed-point protected sites.
  Or must long-horizon bitwise protection be axis-aligned (slot)?
- [Q-R2PROT-4] What is the plasticity of `both` vs `disp` at H3's 100-task scale and in its capacity experiment (E6)?
  Do H3's capacity numbers (≈ width+1, ≈ 0.35 × width at 512) change?

Disagreements:

- [D-R2PROT-2] H3 (C-H3-4, §4.3): "without keys, exact protection lost plasticity within 0–4 tasks because of the
  plasticity–retention duality" vs R2-PROT: at task 1 the new-task residual was still 0.49–0.67 at the hidden sites
  (cig). Projecting gradients as well as commits (`both`) learned task 1 to 0.88–1.00 where `disp` reached 0.29–0.45,
  with equal exactness. The early collapse is mostly caused by Adam's moments under commit-only projection. The
  duality binds later (C-R2PROT-11) — status: open; resolve by rerunning H3 streams with `both`.
- [D-R2PROT-3] H3 §7: "dense projection: measured drift ≤ 8e-13 … ≥ 3 orders of margin, an architectural property"
  vs R2-PROT: drift grows with the number and size of commits, especially in the saturated duality regime (B2: 1e-9
  after 5,000 futile commits on one site). The margin is empirical and horizon-dependent — status: open.

