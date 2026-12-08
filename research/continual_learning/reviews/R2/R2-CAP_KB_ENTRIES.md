# R2-CAP proposed KB entries (for the coordinator to merge into kb/claims.md, kb/open_questions.md, kb/disagreements.md)

Format kb/SCHEMA.md. Evidence files are under reviews/R2/checks/. Reviewer authored no proposal.

## On X2 (LACE)
claims
- [C-R2CAP-1] LACE's persistent candidate statistic grows with experience unless the dictionary saturates
  (Σ_{|S|≤k} Π card ≪ n): on X2's ternary 11-variable world it is constant (149,520 counts) after 3k samples, but with 8
  continuous variables quantised at 3 resolutions it reaches 667 M numbers at n = 3·10^5 (69× the raw data, log-log slope
  still 0.28) and with one Zipf identifier variable 133 M (20× the raw data, slope ≈ 0.8). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_growth_vs_experience.{py,out,json}
- [C-R2CAP-2] LACE's candidate statistics are d_out·K·Σ_{r≤k}C(V,r)c^r = Θ(V^{k+1}) when d_out ∝ V (measured slope 4.1
  for k = 3; X2's own d = 6/10/14 table has slope 3.88, not "~d³"); the prototype's per-task update and first
  query after an update scale as V^4.8 and V^4.9 (3.7 s per query at V = 41); V = 100 needs 1.31·10^9 counts (10.5 GB
  int64) and 1.65·10^7 counter increments per sample while the active model is 8,019 numbers. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_candidate_scaling.{py,out,json}
- [C-R2CAP-3] X2's ledger-backfilled promotion (lace_p, A2 world) is history-proportional: its persistent state exceeds
  the order-4 dictionary (lace4, 951,420 ints) after 381 tasks and is 6.8× larger at 3,000 tasks; cumulative sleep CPU
  grows super-quadratically (357 s vs 13.7 s fast path at 3,000 tasks; ≥ 6,400 s extrapolated at 10,000); correctness
  holds (held-out 1.000, 10 promotions, none spurious, through 3,000 tasks). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_ledger_promotion_scaling.py → *_T1000_s0, *_T3000_s0 (.out/.json)
- [C-R2CAP-4] At X2's Exp C budget (40,960 stored numbers, 10k random facts) the additive hashed count memory recalls
  0.476 while a plain dict and an order-invariant, mergeable bottom-m exact store recall 1.000 and a 1-label-per-slot
  min-hash table 0.900; hashmem is dominated at every load from 2.5k to 80k facts (0.11–0.18 bits recalled per stored
  number vs up to 1.6). Time-symmetric aliasing is not specific to additive counts. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_hashmap_budget.{py,out,json}
- [C-R2CAP-5] ForkLACE over 1,000 tasks (d = 6, 10% noise): a stationary stream opens 1 spurious context; 99 A/B
  alternations end with 3/2 contexts on the affected outputs (recurrence recognised, accuracy 1.000); 99 never-recurring
  regimes freeze the context count at 7 per affected output by task 100 and the current regime is predicted at 0.437
  (chance 0.33) after 1,000 samples; with seeds 1–2 the current-regime accuracy falls from 0.94 to 0.37–0.63 as contexts
  freeze at 4–8, while X2's decay baseline stays at 0.95–1.00 — the bound on contexts is obtained by losing plasticity.
  — [EMP-ours] reviews/R2/checks/R2-CAP_on_X2_fork_growth.py → *_{stationary,recurring,fresh}_T1000_s0;
  R2-CAP_on_X2_fork_fresh_eval.py → *_{fork_s1,fork_s2,decay_s1} (.log/.json)
- [C-R2CAP-6] At LACE's own persistent budget (≈ 150 k numbers) on X2's Exp A world, LACE beats MLP + reservoir replay
  (3,205-sample buffer), exact RF ridge (D = 357), reservoir kNN and a full-input hash map at every checkpoint (held-out
  after 10 tasks 0.981 vs 0.834 / 0.742 / 0.683 / 0.333; 3 seeds). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_equal_budget_baselines.{py,out,json}
- [C-R2CAP-7] T1's order invariance does not extend to ForkLACE: the same blocks fed forward vs reversed give different
  context partitions in 3/3 seeds (plain LACE bitwise identical). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_X2_fork_order.{py,log,json} (independently of R2-CAUSAL §3.6)

open questions
- [Q-R2CAP-1] Can LACE's promotion be made history-independent by keeping incremental count tables for the
  "MAP group + one variable" candidates (memory d_out·V·c^{k+1}·K, O(V) work per sample) instead of a raw ledger, and
  which useful promotions fall outside that move set (derived variables, encoder releases, synergistic groups)?
- [Q-R2CAP-2] Which context rule keeps the number of contexts bounded on never-recurring regime streams without losing
  plasticity (retirement with decay, split–merge over blocks, hierarchical prior from the parent context), and what
  does each cost in persistent memory per context (currently a full candidate statistic per output)?

disagreements
- [D-R2CAP-1] X2 §0 "LACE grows with the number of mechanisms × cells, not with experience or tasks" vs R2-CAP: true
  for the active model and, for the candidate statistic, only on schemas whose dictionary saturates and without
  ledger or forks; on continuous / identifier schemas the candidate statistic grows with experience and exceeds the raw
  data 20–70× at n = 3·10^5 (up to ≈ 1,000× early), and with promotion the ledger grows linearly and sleep compute super-quadratically — open; decide
  with the everything-counted, schema-scaled experiment of §4 (E-CAP-X2).

## On H1 (HDAM)
claims
- [C-R2CAP-8] In H1's routed block memory (E9 configuration: D = 65,536, b = 256, 32 of 256 blocks protected, 20k
  stored facts) protected facts stay bit-identical while 2·10^5 new facts stream in, but the unprotected old facts go
  from relative error 0.000 to 0.70–0.71 (9.3–9.6% within 10^-2) and 12.3–13.0% of all new data is rejected; with
  task-level protection (protect the blocks a task touched; D = 16,384, b = 64, 500 facts per task) new tasks lose
  84–88% of their samples at task 2 and 100% from task 5 on. — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_protect_capacity.{py,log,json}
- [C-R2CAP-9] At H1's own persistent bytes, random-fact memorisation (d = 64, ε = 10^-2): a plain dict with float64 keys
  stores 4.4–63× more facts than HDAM (dense D = 1,024 / 4,096, routed D = 4,096 b = 256), a dict with 64-bit key
  fingerprints 143–2,048× more, and a 1-NN buffer retrieves 100% of facts under key noise σ ≤ 0.2 per coordinate where
  HDAM retrieves ≤ 0.76 (at half load) and 0.01–0.18 (at its capacity). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_hashmap_equal_bytes.{py,out,json}
- [C-R2CAP-10] H1's capacity drop with WTA sparsity is caused by unbalanced winners (random thresholds leave 26–28% of
  units winning < 10% of the mean rate at k = 8; rank 721–739 < N = 921), not by sparsity: balanced WTA and uniformly
  random k-subsets reach eps-capacity 1.0 D at k = 8, 32, 128 (D = 1,024, λ = 10^-6, 3 seeds). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_wta_balance.{py,out,json}
- [C-R2CAP-11] H1's HybridExact dual form keeps non-persistent caches of size N² + N·D; measured at D = 4,096 the update
  cost scales as N^1.9 and the restart (bit-identical replay) as N^3.0 (94 s at N = 8,192); extrapolated to 1,000 comp
  tasks (N = 64k) the Cholesky alone is 32.8 GB and a restart ≈ 13 h, and H1's switch-to-primal rule (raw bytes >
  primal bytes) fires only at N = 466,603 (D = 4,096) / 1.2·10^8 (D = 65,536). — [EMP-ours]
  reviews/R2/checks/R2-CAP_on_H1_dual_growth.{py,log,json}
- [C-R2CAP-12] At equal persistent bytes (the raw data), a tuned kNN memory scores 0.242 held-out R² on H1's
  compositional stream vs 0.905 for H1's exact Gaussian-kernel ridge and 0.864 for RFF D = 4,096, but on H1's two
  class-incremental streams kNN is within 0.4–0.9 points of the dense exact learners (0.995 / 0.982 vs 0.999 / 0.991)
  and beats MLP + replay and routed blocks. — [EMP-ours] reviews/R2/checks/R2-CAP_on_H1_knn_generalization.{py,out,json}
- [C-R2CAP-13] For discrete facts decoded by sign / argmax, H1's dense exact memory (D = 1,024) decodes all facts
  correctly up to 1.05–1.25 D and 1.7–2.9 D facts correctly at 2–4 D load; information recalled ≈ 0.5–1 bit per float64
  readout parameter. — [EMP-ours] reviews/R2/checks/R2-CAP_on_H1_label_capacity.{py,log,json}

open questions
- [Q-R2CAP-3] Can bit-exact protection be granted per fact rather than per routing cell (e.g. an immutable fact store
  consulted before the analytic readout) so that protecting a task does not freeze the input regions it touched, and
  what does it cost relative to a fingerprint hash map?
- [Q-R2CAP-4] What switching rule for exact hybrids (raw data ↔ statistic ↔ structured map) minimises persistent +
  active memory + restart time jointly, and at what N should a dual learner be retired?

disagreements
- [D-R2CAP-2] H1 §8.3 "fixed-router block memory as the protected store (the only 'forgetting impossible' mechanism)"
  vs R2-CAP: the guarantee is real but covers only frozen cells; per byte a plain / fingerprint hash map stores 4–150×
  more facts with the same bitwise retention and no rejection of new data, unprotected facts saturate (e 0.70), and
  task-level protection freezes the memory after ≈ 4 tasks — open; decide with E-CAP-H1 (§4).
- [D-R2CAP-3] H1.d "sparsity k cannot raise capacity; k-of-D WTA sparsity lowered it" vs R2-CAP: sparsity neither raises
  nor lowers the rank bound; H1's unbalanced winner selection lowered it (balanced k = 8 codes reach 1.0 D) — resolved
  by check 3 unless H1 shows a balanced sparse code below D.
