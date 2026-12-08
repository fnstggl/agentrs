# R2-GEN proposed KB entries (for the coordinator to merge; format kb/SCHEMA.md)

Reviewer R2-GEN (session 2, Round 2; lens: generalisation / baseline fairness). Targets X1 and H2. Every [EMP-ours]
entry points to a script and its saved output under `reviews/R2/checks/`. Not yet independently rerun (README rule 7).

## for kb/claims.md

- [C-R2GEN-1] X1 AEN-0 (hat basis, X1's final hyper-parameters, X1's own d=4 target and region centres) is accurate on
  fresh samples of the trained blobs (nMSE 0.0125 ± 0.006) but degrades 5–7× off the memorised support: blob tails
  0.063, never-trained regions 0.085, region hull 0.071; X1's untuned MLP + replay(all) degrades 3× (0.010 → 0.032 /
  0.027 / 0.022) and is better off-support on 3/3 seeds; RF ridge is unstable off-support (held-out regions
  0.44 ± 0.64) and kNN over the log is worse everywhere — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_regions.{py,json,out}
- [C-R2GEN-2] A lazily materialised local ledger generalises compositionally only along its family decomposition: on an
  exactly additive target over a hidden 2-D subspace, trained on diagonal factor combinations only, one joint 2-D
  family on the TRUE view gives nMSE 1.09 on novel combinations and AEN-1's family on the (correctly found, cos ≥ 0.9989)
  AGOP subspace 0.87, vs 0.002 for two 1-D families on the true directions, 0.41 RF ridge, 0.36 MLP + replay —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_novelcombo.{py,json,out}; [THM-ours] immediate from X1 Prop 2 (unvisited
  joint cells carry no evidence regardless of marginal coverage)
- [C-R2GEN-3] In X1's own Exp2 runs, log-mode (exact-backfill) family admissions accepted by the average-error gate
  made 0–14% of old tasks worse on fresh samples (max +28% relative, 2 tasks), while an ordinary exact evidence step
  made ≈ 45–50% of old tasks worse (median per-step max relative increase 4%, p95 25%); zero-padding admissions made up
  to 89% of old tasks worse (+123%) — supports X1's log-mode transactions and illustrates RET-G Thm 3(d) inside an exact
  learner — [EMP-ours, analysis of proposals/X1/proto/results/exp2_*.json] reviews/R2/checks/R2-GEN_on_X1_admission.{py,json,out}
- [C-R2GEN-4] X1's Exp2 hands AEN-1 the generator's true hidden dimension (exp2.py passes S["k"] = 2 as the view
  dimension), and X1's MLP baselines received zero tuning configurations on the dev seed vs 2–9 for AEN, RF and TileSGD;
  kNN over the raw log (named by X1 as the natural competitor) was never run — [CODE proposals/X1/proto/exp2.py,
  proposals/X1/proto/results/dev_tune_*@905b8d2d8]. In a short rerun (T = 40, seed 0) k = 1 and k = 3 did as well as or
  better than the true k = 2 (nMSE 0.18 / 0.28 / 0.16), so no inflation of X1's results by the k leak was found —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_order.{py,json,out}
- [C-R2GEN-5] H2's default product-key address map is exactly scale-invariant: the query is a bias-free random linear
  map and each half-query is L2-normalised, so address(a·x) = address(x) for all a > 0 (bit-identical weights for
  a = 0.5, 2; identical slots for a = 10; 100% of rows); a random affine query removes it (+0.05 final R2, +0.10
  held-out on comp) — [CODE proposals/H2/proto/slotmem.py Addresser.address@905b8d2d8]; [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-6] On compositional_nonlinear (T = 50, H2's comp hyper-parameters), exact joint ridge over PSM's own
  single-bank read-out features (N = 16 384 slots, 64 reads per input) reaches only R2 0.430 ± 0.011 (held-out
  combinations 0.240) vs 0.786 for ReLU random-feature ridge and 0.380 for H2's sequential unprotected PSM: ≈ 88% of
  unprotected PSM's gap to the analytic learner is the address map's function class, ≈ 12% the local write rule —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-7] A frozen learned address map does not make slot memory a generaliser on compositional_nonlinear: learned
  causally (MLP on tasks 0–9) it matches a random affine map under joint ridge (0.477 vs 0.482) and, with H2's local
  writes, raises just-trained R2 (0.56 vs 0.45) but lowers final R2 (0.20 vs 0.38, more overwriting); learned with
  oracle access to all training data it reaches 0.688, below random-feature ridge (0.786) and below the oracle MLP
  itself (0.847) — [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-8] H2 Theorem 1 holds with frozen learned address maps: 0 bit failures over 4 398 protected probes in three
  arms (random; one learned map for all banks; Q-H2-1 causal learned new bank) × 3 seeds at T = 40 plus T = 100 runs.
  But the protected set around a probe has radius r50 ≈ 0.005–0.007 (random) / 0.02–0.03 (learned) of the typical
  input norm while fresh inputs of the same task lie at median 0.92–0.95 from the nearest probe; 0/3 840 fresh task
  inputs are certified under random addressing (29/3 840 with a learned map; 4% with the Q-H2-1 bank at T = 100);
  ball-mass arithmetic puts footprint-identity protection at ~1e-17 of an 8-D task input distribution —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}; [THM-ours, elementary] mass of an 8-ball under N(0, I)
- [C-R2GEN-11] H2's Q-H2-1 (learned-then-frozen address map attached only to a new bank, trained on a 512-sample
  reservoir) is a modest, consistent improvement on compositional_nonlinear (3 seeds, T = 40): final R2 0.343 → 0.411,
  held-out combinations 0.17 → 0.33, protection intact; far below random-feature ridge (≈ 0.79) — [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}
- [C-R2GEN-9] H2 E3's MLP + replay baseline on ci is non-functional (8 Adam steps per task at lr 1e-3; just-trained
  accuracy 0.009 with all 6 000 samples in a 24 890-slot buffer), so E3 supports no PSM-vs-replay conclusion on ci;
  PSM-bitwise used 26.3 MB there vs 10.0 MB (analytic) — [CODE proposals/H2/proto/baselines.py MLPReplay,
  exp_general.py@905b8d2d8]; [EMP-ours, H2 team run, read from proposals/H2/proto/results/general_ci_*_s0.json]
- [C-R2GEN-10] X1's G2 (order invariance, exact replica merge) holds for a fixed ledger (reversed order reproduces
  predictions to 3.7e-11) but not for AEN-1 as a system: the same multiset of 40 tasks in original / reversed / random
  order admits different families (t = {3,10,20} / {3,10,30} / {3,10,20}) and yields predictions differing by RMS
  0.62–0.66 × sd(target) (final nMSE 0.28 / 0.20 / 0.28) — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_order.{py,json,out}
  (seed 0, X1's Exp2 stream and code, T = 40)
- [C-R2GEN-12] Without discovery, X1's AEN ledger does not transfer to the lab's standard compositional_nonlinear stream
  (IMPL-N sanity configuration, T = 50, 3 seeds, λ tuned on dev seed 100): additive 1-D families final R2 −0.04, 16 / 48
  random 2-D views 0.03 / 0.23, per-(state, descriptor) 2-D pairs (privileged structure) 0.41 with held-out combinations
  −0.39, vs ReLU random-feature ridge 0.786 / held-out 0.755 — [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_stdstream.{py,json,out}
- [C-R2GEN-13] With an equal 6-configuration dev-seed tuning budget, MLP + reservoir replay (1k buffer; selected: Adam
  1e-3, 60 epochs) ties X1's AEN-hat on mean error in X1 Exp1 (final nMSE 0.0112 ± 0.0025 vs 0.0116 ± 0.006) but keeps
  2× higher worst-task MSE (0.054 vs 0.026) and ~47× higher max forgetting (0.033 vs 0.0007); kNN over the raw log
  (k = 5 selected from 6) is 3× worse on mean error (0.037) — supports X1's in-support uniform-retention claim —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_X1_fairness.{py,json,out} (3 seeds; AEN numbers from X1's published runs)

## for kb/open_questions.md

- [Q-R2GEN-1] Can AEN discover *decompositions* (which hidden directions share a family), not only subspaces, from
  order-invariant statistics — e.g. block structure of the AGOP / gradient covariance, additive-index models, ANOVA
  search admitted by X1's transaction? The oracle additive ledger is near-perfect on novel combinations (C-R2GEN-2).
- [Q-R2GEN-2] For any local / slot / tile substrate (X1, H2, H1-routed), what is the measured retention on fresh,
  tail, held-out-region and held-out-combination inputs at matched persistent memory against MLP + reservoir replay
  with an equal tuning budget? (E-GEN-X1 / E-GEN-H2 in the reviews; DIRECTIVE §25 E-B3/E-B9/E-B12.)
- [Q-R2GEN-3] Does a parametric slot memory beat a hash map (or kNN exception store) as the exception layer beside an
  analytic learner on δ-neighbourhood recall at matched bytes? If not, PSM's bit-exact discipline should be kept and
  its substrate dropped (R2-GEN_on_H2 §4).

## for kb/disagreements.md

- [D-R2GEN-1] X1 ("exactness buys uniform retention: lowest worst-task error and forgetting") vs R2-GEN ("uniform
  retention of the memorised support; off-support and on novel combinations X1's own untuned MLP + replay retains
  capability better, C-R2GEN-1/2") — open; decisive test E-GEN-X1 (R2-GEN_on_X1 §4).
- [D-R2GEN-2] H2 ("generalisation in a slot memory is slot sharing, protection is freezing shared slots: a structural
  conflict; learned frozen addressing is the route forward") vs R2-GEN ("the binding constraint on these streams is the
  local lookup function class, not protection: even unprotected, exactly solved PSM features reach 0.43 vs 0.79, and an
  oracle-learned frozen map still loses to the representation it came from", C-R2GEN-6/7) — open; partial agreement
  that protection and sharing conflict (C-R2GEN-7 local-write arm).
