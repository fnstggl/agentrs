# R2-GEN on X1 (Additive Evidence Networks): generalisation and baseline-fairness cross-examination

Reviewer: R2-GEN (session 2, Round 2). I authored no proposal. Lens: generalisation to fresh samples, boundary
regions, unseen input regions and novel combinations; fairness of baselines (tuning budgets, matched memory, compute
and experience); whether results on self-designed toys transfer. Target: `proposals/X1/` (PROPOSAL.md,
APPENDIX_PROOFS.md, proto/ and proto/results/ at worktree HEAD `905b8d2d8`). Checks: `reviews/R2/checks/R2-GEN_on_X1_*.py`,
with outputs saved next to them (`.out` = console, `.json` = raw per-seed numbers). CPU: one thread, pinned
(CPU 47, then CPU 50 after the coordinator's lane change). Evidence tags follow README rule 5. "R2" below means the
coefficient of determination only where it says so.

STATUS: complete (all checks finished; numbers final).

## 0. Verdict (R2-GEN)

**The mathematics is sound and honestly scoped; order invariance for a fixed ledger is re-confirmed here
(reversed order reproduces predictions to 3.7e-11).** Under the generalisation lens, X1's demonstrated advantage — "uniform retention: lowest
worst-task error and forgetting" — is retention of the *memorised support*. Off that support (blob tails, never-trained
regions, the hull) AEN-hat degrades 5–7× and X1's own untuned MLP + replay retains capability better on 3/3 seeds; on
novel combinations of seen factor values AEN-1's discovered (correct) subspace, admitted as one joint family, is
2–3× worse than RF ridge or MLP + replay, while the *oracle additive* ledger is near-perfect (0.002) — compositional
power depends entirely on a decomposition AEN-1 does not search for; AEN-1 as a system is not order-invariant; and on
the lab's standard compositional stream AEN-0 does not transfer [§3 X1-c]. On fairness, X1's tuning budgets favoured
AEN (MLP: 0 configurations) and the true view dimension was handed to AEN-1, but my equal-budget rerun shows tuning
does *not* erase AEN's worst-task/forgetting advantage on the memorised support (supports X1), and the k leak did
not inflate results. Keep: evidence-as-state for analytic readouts, transactional log-mode growth, the
operator-vs-representation factorial, additive families. Do not carry AEN-1 forward as a primary architecture without
decomposition discovery and the off-support test E-GEN-X1 (§4). Top objections: O1 (in-support-only evaluation),
O2 (no compositional generalisation from the discovered ledger), O5/O6 (budgets and self-designed streams; standard
stream transfer).

## 1. Central claims and guarantees, restated with their exact assumptions

| id | claim (X1's words, condensed) | exact assumptions | type |
|---|---|---|---|
| Thm 1 | an additive state of dimension m is objective-exact for all non-negatively weighted datasets iff dim span{ℓ(·;d)} ≤ m | real non-negative weights; losses mod constants | [THM-ours], proof checked: sound |
| Cor 1 | squared loss: exact finite additive state iff h(x;θ) = ⟨φ(x), g(θ)⟩ (finite separation rank); (A, b) suffice | y free (≥ 2 values per x) | [THM-ours], sound |
| Cor 2 | one trainable tanh unit already has infinite separation rank: trainable hidden features admit no finite exact additive state | as stated | [THM-ours], sound |
| Prop 2–3 | a new feature is admissible without data iff it is in the span of the old features on the history (e.g. silent on it) | — | [THM-ours], sound |
| Prop 5 | D (features) ≤ covering number of the **visited region of each view** at each level; nnz(A) ≤ D(L·levels·2^r + 2) within a family; across families only nnz ≤ Σ a² | bounded view ranges; low view dimension r | [THM-ours], sound but the bound is exponential in r |
| G1 | for any order, predictor = joint ridge on all data **with the current ledger** (families present from the start or admitted in log mode); hence R_AEN[t,i] = R_jointridge[t,i] | exact arithmetic; solver tolerance | [THM-ours] + [EMP-ours] ≤ 7.6e-10 |
| G2 | order invariance and exact merge | **ledger fixed** (same families) | [THM-ours] |
| G3 | restart reproducibility | persisted state; solver tolerance (bitwise only if W persisted) | [THM-ours]/[EMP-ours] |
| G5 | head plasticity: posterior moves by n_new/(n_new + n_old + λ) | fixed features | [THM-ours] |
| H1–H4 | AGOP discovery finds the right views; sums of low-dim views suffice; growth tracks mechanisms; a change test can revise | — | [HYP] |

What is *not* claimed but is easy to read into the summary: (a) G1/G2 do not cover AEN-1 as a whole, because the
ledger itself is produced by an order-dependent SGD discovery step (F3); (b) "zero forgetting" in X1 always means "equal
to joint ridge on the same features" (F8) — X1 states this correctly; (c) nothing in §1–§3 says anything about inputs
outside the visited region of each view.

## 2. Strongest objections (generalisation / fairness lens)

**O1. Every reported X1 number is an in-support number.** X1 Exp1/Exp2 score each task on *fresh samples from the
same Gaussian blob it was trained on* (`proto/streams.py`: `Xte` drawn with the same `draw` as `Xtr`), and 60 of the 100
tasks revisit one of 40 regions. Prop 2 (lazy materialisation) makes the behaviour outside the visited support a
*structural* question: an unmaterialised cell carries weight 0, so a point outside the visited cells of a level is
predicted from coarser levels and the bias only [THM-ours, immediate from Prop 2 and `aen.py:AEN.features(grow=False)`].
Check X1-a regenerates X1's exact target and region centres (asserted bit-equal to `stream_lowdim`), holds out 10 of
the 40 regions, and scores the final predictor on four input sets (3 seeds, nMSE vs noiseless target / Var f) [EMP-ours]:

| method (X1 code, X1 final HPs) | in-blob (what X1 reports) | blob tail (Mahalanobis 3–4) | held-out regions | global hull |
|---|---|---|---|---|
| AEN-0 hat | 0.0125 (sd 0.0062) | 0.063 (0.028) | 0.085 (0.045) | 0.071 (0.051) |
| AEN-0 tile (4 levels × 4 tilings) | 0.064 (0.015) | 0.222 (0.055) | 0.261 (0.101) | 0.190 (0.086) |
| RF ridge D = 1478 | 0.0103 (0.0101) | 0.090 (0.099) | 0.441 (0.636) | 0.110 (0.130) |
| MLP + replay(all), untuned | 0.0102 (0.0021) | **0.032** (0.009) | **0.027** (0.006) | **0.022** (0.002) |
| kNN-5 over the raw log | 0.041 (0.016) | 0.165 (0.057) | 0.155 (0.055) | 0.137 (0.080) |

Reading: (i) AEN-hat's error grows 5–7× from in-blob to tail / unseen / hull, MLP + replay's 3×; MLP + replay beats
AEN-hat off-support on 3/3 seeds for held-out regions and for the hull. (ii) Honest counterpoint: AEN-hat does *not*
collapse off-support — its coarse (width 0.5) level is materialised over ≥ 97% of the hull, it is more stable than
RF ridge (which blows up to nMSE 1.17 on one seed's held-out regions) and far better than kNN over the log. (iii) The
pre-registered tile basis is 3–5× worse than hat everywhere, confirming X1's own P2b refutation off-support too.
So AEN's headline advantage — "uniform retention: lowest worst-task error and forgetting" — is a statement about
*memorised regions*. On the quantity the directive asks for (old-task capability on unseen instances, DIRECTIVE
Part 5 §11 C, §25 E-B3), the strongest simple baseline (MLP + replay) is better [EMP-ours].

**O2. Generalisation to novel combinations exists only along the ledger's family decomposition, and AEN-1's discovery
builds the wrong decomposition.** A single family on an r-dimensional view is a (smoothed) lookup table on that view:
a novel *joint* configuration of view coordinates lands in cells that no training sample activated, whatever the
coverage of each marginal [THM-ours, immediate from Prop 2]. An *additive* ledger (one family per 1-D view) generalises
to any combination whose marginal cells were visited. AEN-1 (`aen_growth.py:AEN1.consolidate`) admits the top-k AGOP
eigenvectors as ONE k-dimensional family. Check X1-b (exactly additive target y = g1(s1) + g2(s2) on a hidden 2-D
subspace of R^4; training only on the diagonal band s2 ≈ s1; testing on |s1 − s2| ≥ 1 where every marginal value was
seen; 3 seeds) [EMP-ours]:

| method (3 seeds, mean (sd)) | in-distribution (diag) nMSE | novel combinations nMSE |
|---|---|---|
| AEN joint 2-D family on the TRUE view (X1 Exp2 "oracle view", tile) | 0.017 (0.005) | **1.09** (0.32) |
| AEN joint 2-D family on the TRUE view, hat basis | 0.008 (0.002) | **1.10** (0.33) |
| AEN-1 as built: one family on the top-2 AGOP directions (subspace found: min principal cos ≥ 0.9989) | 0.003 (0.001) | **0.87** (0.25) |
| AEN additive: two 1-D families on the TRUE directions (oracle) | 0.0003 (0.0002) | **0.002** (0.002) |
| the same AGOP directions admitted as two 1-D families (a cheap fix) | 0.001 (0.001) | 0.37 (0.10) |
| AEN-0, one hat family on the raw 4-D input (X1 Exp1 style) | 0.140 (0.038) | 1.07 (0.30) |
| RF ridge (lengthscale chosen on dev seed 100, in-distribution error only) | 0.0007 (0.0005) | 0.41 (0.10) |
| MLP + replay(all), X1's untuned config | 0.0015 (0.0009) | 0.36 (0.15) |
| kNN-20 over the raw log | 0.012 (0.009) | 1.29 (1.10) |

(Every off-diagonal test point has both coordinates inside the trained marginal ranges: coverage ≥ 0.9995.)
An additive target is the best case for an additive-view learner, and yet the view AEN-1 actually builds — on the
correctly discovered subspace — is 2.1–2.4× worse than RF ridge and MLP + replay on novel combinations (nMSE ≈ 0.9, close
to predicting the training mean). The ledger is
not inherently compositional; it is exactly as compositional as its family decomposition, and nothing in AEN-1
searches for decompositions (H2 "sums of low-dimensional views" is untested where it matters). AGOP returns a subspace,
not a factorisation: its eigenvectors are an arbitrary rotation within the relevant subspace whenever the target's
gradient covariance is near-isotropic there, so "AGOP + 1-D families" only partly fixes it (0.37, on par with RF and
MLP). Only the oracle additive decomposition is excellent (0.002) — which shows the upside if decompositions could be
discovered, and that X1 has no mechanism for it.

**O3. The discovery network is a learned, order-dependent, privileged component sitting upstream of every
guarantee.** G1 and G2 are statements *relative to the ledger*; the ledger of AEN-1 is the output of an SGD-trained
MLP fitted to the residual of the stream seen so far (F3). Consequences:
- G2 (order invariance, replica merge) does not hold for AEN-1 as a system: two replicas fed the same multiset in
  different orders discover different views, hence different ledgers, hence different predictions. Check X1-f
  [EMP-ours, seed 0, T = 40]: with a fixed ledger the reversed order reproduces predictions to 3.7e-11 (G2 holds);
  AEN-1 in original / reversed / random order admits different families and its predictions differ by RMS
  0.62–0.66 × sd(f) (final nMSE 0.28 / 0.20 / 0.28). Replica merge of two AEN-1 instances is therefore undefined
  unless they first agree on a ledger. X1 states F3 but
  the Summary still advertises "order-invariant, mergeable between replicas" without the qualifier.
- `exp2.py` passes the TRUE hidden dimension `k = S["k"] = 2` to AEN-1 (`AEN1(rand_fams(), d, k, mode, …)`). The
  view dimension is the single most consequential hyper-parameter of a tile ledger (F1: O((range/w)^r) cells), and it
  is set from the generator. This is privileged information about the stream and must be removed or tuned on a dev
  stream (DIRECTIVE Part 5 §5.6: remove such advantages progressively). Honest result of check X1-f: in a short run
  (T = 40, one seed) k = 1 and k = 3 did as well or better than the true k = 2 (nMSE 0.18 / 0.28 / 0.16), so I found
  no evidence that this leak inflated X1's numbers; it remains a protocol defect, and k = 3 cost 5.5× the features.
- Nothing forgets *inside* the discovery network because it is re-trained from scratch at each consolidation; but in
  log mode that re-training is an MLP fit on the **entire log** (= one full-replay MLP training per consolidation),
  and in res/zero mode discovery sees only a reservoir, so directions relevant only to under-sampled old tasks are
  never proposed. The learned component is not forgotten; it is *re-derived from stored data*, which is the replay
  baseline's resource.
- The admission gate checks only average held-out error. Check X1-e (X1's own saved R matrices, Exp2) finds this is
  mostly benign in log mode: accepted admissions made 0–14% of old tasks worse (max +28% relative on 2 tasks at
  t = 3), against ~45–50% of old tasks worse at an *ordinary* exact step (median per-step max relative increase
  4%, p95 25%); admissions explain ≤ 2% of tasks' largest single error increase. Zero-mode admissions are harmful
  (one admission raised 89% of old tasks, max +123%), as X1 itself reports [EMP-ours, supports X1 for log mode].

**O4. Exact joint equivalence (G1) says nothing about old-task performance on fresh samples beyond what joint ridge
does on the same ledger — and joint ridge on a shared, finite ledger is not monotone for old tasks.** This is RET-G
Thm 3(d) [THM-ours, theory/RETENTION_GUARANTEES.md] applied to X1. In X1's own Exp2 data (check X1-e), at an ordinary
exact step about half of all old tasks get *worse* on fresh samples. X1 is careful to say "zero forgetting" only means
"equal to joint ridge on the same features" (F8); the Summary's "nothing that exists is ever modified" is true of the
ledger, not of any old task's predictions.

**O5. Baseline budgets were not equal (but equalising them does not overturn X1's in-support result).** From `proto/results/dev_tune_*`: tile AEN 6 configurations, hat AEN 2 logged
(4 scripted), RF ridge 9 (Exp1) + 9 (Exp2), TileSGD 4 — the MLP baselines **0** (the scripted `MLPseq_lr0.001` /
`MLPreplayAll_lr0.001` dev runs never appear in the logs; one fixed config: Adam 1e-3, 30 epochs, width 256, 1:1
replay). The competitor X1 itself names as "natural given F4" (kNN / kernel regression over the raw log, §5) was
never run. The hat basis was introduced after the tile failure appeared on the dev seed (disclosed). Memory was not
matched either: AEN-hat persists 0.55 M floats (no log needed), MLP + replay(1k) ≈ 0.21 M (67 k params + 134 k Adam +
5 k buffer), MLP + replay(all) ≈ 0.30 M; in Exp2 AEN-1 log persists 7.1–8.5 M evidence floats + 0.59 M log + 33 k
validation samples, ≈ 9–10× MLP + replay(all) (0.88 M), takes ≈ 30× its wall time (6 575–6 890 s vs 198–251 s,
same lane) and still loses on mean and worst-task error. Check X1-d gives the MLP and kNN an equal 6-config budget on the dev seed. **Result (supports X1):** the selected configuration (Adam 1e-3, 60
epochs) on seeds 0–2 reaches final nMSE 0.0112 ± 0.0025 (X1's untuned 0.0126), worst-task MSE 0.054 ± 0.029, max
forgetting 0.033 ± 0.008 — so tuning lets the MLP tie AEN-hat on mean error (0.0116) but **not** on worst-task error
(AEN 0.026, 2× lower) or max forgetting (AEN 0.0007, ~47× lower); kNN-5 over the raw log (selected from 6 k) is 3×
worse on mean (0.037) and worst-task (0.078) error [EMP-ours, X1's own run_stream/metrics, R after every task for the
MLP]. So AEN's in-support uniform-retention advantage is robust to equal tuning; my objection is to its scope (O1, O2),
not its existence. Also: X1's offline "MLP joint" reference in Exp2 (0.026) is *worse* than MLP + replay(all) (0.019),
which says the reference is undertrained, so "gap to joint" numbers in Exp2 should not be quoted.

**O6. The streams are favourable to a local exact ledger by construction.** (a) One fixed global target: the
domain-incremental setting in which joint ridge is the correct answer and nothing ever conflicts (only Exp3 has a
change); (b) 60% recurrence of 40 regions: a local basis stops growing once regions are covered; (c) in-blob tests
(O1); (d) d = 4, or an exactly 2-D *linear* subspace with isotropic Gaussian nuisance orthogonal to it — the ideal case
for AGOP — with the subspace dimension handed to the learner (O3); (e) Exp1's target is drawn from the RF prior
(favours the RF baseline; X1 says so). X1 never ran on the lab's standard streams (`src/clr/streams.py`: random facts,
linear subspaces, mechanism regression, compositional_nonlinear, class-incremental Gaussians, digits). Check X1-c runs
AEN-0 (X1's code; exact joint ridge, solved in the dual for compute; λ tuned on dev seed 100 over 5 values per variant)
on `compositional_nonlinear` in the IMPL-N sanity configuration (T = 50, 8 state + 8 descriptor inputs) [EMP-ours, 3 seeds]:

| learner | final R2 | worst task | held-out combinations | evidence floats |
|---|---|---|---|---|
| analytic ReLU random features d = 1024 (lab baseline) | **0.786** (0.003) | 0.347 | **0.755** (0.031) | 0.53 M |
| AEN, one 1-D hat family per input (additive) | −0.043 (0.007) | −0.339 | −0.303 | ≤ 0.60 M |
| AEN, 16 random 2-D views | 0.027 (0.007) | −0.381 | −0.101 | ≤ 60 M (bound) |
| AEN, 48 random 2-D views | 0.232 (0.051) | −0.810 | 0.097 | ≤ 534 M (bound) |
| AEN, one 2-D family per (state, descriptor) pair (privileged structure) | 0.405 (0.023) | −0.133 | −0.390 | ≤ 948 M (bound) |

(Evidence sizes are upper bounds min(D², n·a²/2); forming the primal A was itself too expensive here — an instance of
X1's F4.) Without discovery, the AEN ledger does not transfer to the lab's standard compositional stream: the best
variant — which is told which inputs are task descriptors — reaches half the analytic learner's R2 and is negative on
held-out combinations, because the target c·G(x) couples all 8 state coordinates through each mechanism and no
low-dimensional additive family structure exists. AEN-1's discovery was not run here (≈ 10^3 CPU-s per 100 tasks in
X1's runs, and the view dimension would have to be chosen); the result says that X1's d = 4 / k = 2 toys are not
representative of the lab's own stream, so X1's positive numbers should not be extrapolated without E-GEN-X1.

**O7. Unreported or under-reported growth.** The registry is not free: 7.1–8.6 M ints in Exp2 (`registry_ints`), on
top of 7.1–8.5 M evidence floats. Prop 5's "bounded by covering numbers" is exponential in the view dimension and
in the number of levels, never saturates in Gaussian tails (Exp1b, honestly reported), and cross-family co-activation
is bounded only by Σ a² (F4). For CAM-scale inputs every useful view must be discovered (random views fail
completely, Exp2) and each discovery costs a full-log MLP fit plus an O(N · a_new · a_all) backfill.

## 3. Counterexamples and executable checks

All scripts: `reviews/R2/checks/`, one thread, `taskset -c 47` (X1-a) then `taskset -c 50`; outputs `.out` (console)
and `.json` (per-seed raw numbers) next to each script; queue log `R2-GEN_queue.log`. Every guarantee of X1 whose
assumptions might be violated is paired with a check; I report honestly where a check supports X1.

| check | guarantee / claim probed | assumption at risk | result | verdict |
|---|---|---|---|---|
| X1-a `R2-GEN_on_X1_regions.py` (3 seeds, ≈ 16 min) | "uniform retention" (§6.1), G1 read as old-task retention | evaluation only on the memorised support | AEN-hat 0.0125 in-blob → 0.063 tail / 0.085 held-out regions / 0.071 hull; MLP + replay 0.010 → 0.032 / 0.027 / 0.022 (better off-support on 3/3 seeds); RF ridge unstable off-support (0.44 ± 0.64) | counterexample to the reading "uniform retention of capability"; partial support (AEN-hat degrades gracefully, better than RF/kNN) |
| X1-b `R2-GEN_on_X1_novelcombo.py` (3 seeds, ≈ 9 min) | H2 "sums of low-dimensional views are expressive", compositional transfer | the ledger's family decomposition matches the target's | joint 2-D family (oracle view) 1.09 and AEN-1's AGOP family 0.87 nMSE on novel combinations vs RF 0.41, MLP + replay 0.36, oracle additive families 0.002 | counterexample for AEN-1 as specified; strong positive for additive ledgers with the right decomposition |
| X1-c `R2-GEN_on_X1_stdstream.py` (3 seeds + dev, ≈ 8 min) | transfer of the toy results to the lab's standard stream | low-dimensional, view-friendly inputs | AEN-0 variants final R2 −0.04 … 0.41 and held-out −0.39 … 0.10 vs analytic 0.786 / 0.755 | counterexample to transfer (AEN-0; AEN-1 not run) |
| X1-d `R2-GEN_on_X1_fairness.py` (6-config dev budget each + 3 seeds; ≈ 43 CPU-min, over the 15-min budget: kNN distance evaluation) | AEN's worst-task / forgetting advantage over replay; kNN never run | unequal tuning budgets | tuned MLP + replay(1k) (Adam 1e-3, 60 epochs): final nMSE 0.0112 (0.0025), worst-task 0.054 (0.029), max forgetting 0.033 (0.008) vs AEN-hat 0.0116 / 0.026 / 0.0007; tuned kNN-5 over the log: 0.037 / 0.078 / 0.0013 | **supports X1**: tuning lets the MLP tie AEN on mean error but not on worst-task error (2×) or max forgetting (~47×); kNN over the log is 3× worse on mean |
| X1-e `R2-GEN_on_X1_admission.py` (analysis of X1's saved R) | validation-gated admission is safe for old tasks; G1 ⇒ old-task retention | gate checks the average only; shared capacity | log-mode accepted admissions made 0–14% of old tasks worse (max +28% on 2 tasks) vs ≈ 50% at ordinary exact steps; zero-mode: up to 89% worse (+123%) | **supports X1** (log mode); illustrates RET-G Thm 3 inside X1's own data |
| X1-f `R2-GEN_on_X1_order.py` (seed 0, T = 40, ≈ 6 min) | G2 order invariance / exact replica merge for AEN-1; sensitivity to the privileged k | fixed ledger; k given by the generator | positive control (fixed ledger, original vs reversed): max |Δpred| 3.7e-11 (**G2 holds**); AEN-1 log, same multiset in original / reversed / random order: admitted families at t = {3,10,20} / {3,10,30} / {3,10,20}, final nMSE 0.280 / 0.203 / 0.277, predictions differ by RMS 0.62–0.66 × sd(f) (max 1.6); k = 1 / 2 (true) / 3: nMSE 0.179 / 0.280 / 0.161 (k = 3 uses 63 k features vs 11.5 k) | **counterexample to G2 for AEN-1 as a system** (the ledger is order-dependent); the privileged k = 2 is present in the code but did NOT advantage AEN-1 in this short run (other k as good or better) |

Mathematical counterexamples (no code needed):
- **Off-support behaviour is fixed by construction** [THM-ours, from Prop 2]: if every cell of levels ≥ ℓ containing x
  is unmaterialised, ŷ(x) depends only on the weights of levels < ℓ and the bias; if x lies outside every
  materialised cell, ŷ(x) = w_bias. No amount of exact evidence elsewhere changes this.
- **Joint families cannot compose** [THM-ours]: for one family on an r-D view, two training sets with identical
  marginal coverage of each view coordinate but disjoint joint cells give no shared feature, so the joint-cell
  predictions of one carry no information from the other — X1-b is the executable instance.
- **G1 does not imply monotone old-task error** (RET-G Thm 3(b): ΔZ₁W = Z₁A'⁻¹Z₂ᵀR₂ ≠ 0 whenever old and new rows share
  a feature, which the always-on bias and the coarse levels guarantee).

## 4. The most decisive experiment (pre-registrable)

**E-GEN-X1: retention of capability off the memorised support, at matched persistent memory.** (Instantiates
DIRECTIVE Part 5 §25 E-B3 + E-B9 + E-B12 for X1.)
- *Stream* (BENCH generator, sealed seeds): ambient d ∈ {16, 32}; hidden factors s = Uᵀx (dimension 4–6, unknown to
  learners); target = sum of K = 6 mechanisms, each a smooth function of 1–2 hidden factors (some additive, some
  pairwise interacting); 1 000 task shifts, each task a region of factor space, 50% recurrence; the training
  stream covers only a pre-registered subset of factor-region combinations.
- *Evaluation per old task i after every 50 tasks*: (a) fresh in-support samples, (b) tails (Mahalanobis 3–4),
  (c) held-out regions, (d) held-out combinations of seen factor values; plus new-task acquisition AUC vs a fresh
  learner. Report F_i(t) per DIRECTIVE §11 C (mean, p95, worst) separately for (a)–(d).
- *Learners*: AEN-1 (view dimension NOT given: selected on a dev stream; log mode; pruning on), analytic RF ridge,
  MLP + reservoir replay, kNN over the raw log, plus the other five proposals' best variants. Equal dev-stream
  tuning budget (≥ 8 configs each, same selection rule). Total persistent floats matched at three budgets
  (0.25×, 1×, 4× the raw log), counting evidence, registry, log, buffers, optimiser state and validation reservoirs.
- *Pre-registered criterion*: AEN-1 is supported if, at ≥ 2 of 3 budgets, its p95 old-task error on (c) and (d) is
  ≤ MLP + replay's and ≤ RF ridge's (paired over 5 seeds, 95% CI of the difference below 0), with in-support mean
  error ≤ 1.2× the best baseline. It is refuted if MLP + replay is better on (c) or (d) at ≥ 2 of 3 budgets.
  Discrimination from H2 is automatic (H2 already fails (a)); from H1/X2/X3 by the same table.

My prediction from checks X1-a/b [HYP]: AEN-1 wins (a) worst-task and loses (c)/(d) unless decomposition discovery
is added.

## 5. What is genuinely complementary (what I would adopt)

- **Evidence as state** for every analytic readout over frozen features: exact, order-invariant, mergeable,
  restart-safe — with the honest qualifier that it guarantees the objective, not old outputs (RET-G Thm 3).
- **Transactional, validation-gated, append-only growth with bit-identical rollback.** Check X1-e shows log-mode
  admissions rarely harm individual old tasks; the reservoir-backfill disaster X1 found is exactly what such a gate
  must catch.
- **The operator-vs-representation factorial** (same features, exact vs SGD operator) is the right ablation design
  for every proposal; H2's PSM-none is the "sparse × local-write" cell of that table (see R2-GEN_on_H2 §2).
- **Additive families are compositional when the decomposition is right** (X1-b: 0.002 on novel combinations with
  the true 1-D families). This is the strongest positive result in my checks for any proposal, and it points to a
  concrete next component: discover *decompositions* (which hidden directions belong together), not only subspaces —
  e.g. block-diagonalising the AGOP / gradient-covariance, additive-index models, or a hierarchical ANOVA search,
  each admitted as a family by X1's transaction.
- **The hat basis's graceful off-support behaviour** (better than RF ridge off-support in X1-a) is a real property
  of multiresolution partition-of-unity bases worth keeping.

## 6. DIRECTIVE Part 5 §10 — the 17 questions

1. **What exactly is preserved?** The sufficient statistics (A, b, n, Σy²) and the append-only ledger (families,
   registry). Consequently the *objective*: the predictor equals joint ridge on all data with the current ledger (G1)
   [THM-ours, EMP-ours ≤ 7.6e-10]. Not preserved: any individual old prediction, any old task's fresh-sample score
   (RET-G Thm 3; check X1-e: ~half the old tasks get worse at each ordinary exact step in Exp2).
2. **What may change?** The materialised weights w (re-solved), the set of materialised features (append), the set
   of families (append by validated transaction), and — in the Exp3 variants — the weighting of old evidence.
3. **Mathematical guarantees.** Thm 1, Cor 1–2, Props 1–6 (all checked, sound for their stated class); G1/G2 only
   for a FIXED ledger or log-mode admissions; G4 exact pruning/linear transport.
4. **Numerical approximations.** G1 holds to the CG tolerance (relative residual ≤ 1e-12), reload to ≤ 6.8e-10,
   never bitwise unless W is persisted (RET-G determinism result applies); float accumulation of A over 10^7 samples
   is unaddressed (F6, planned); res-mode backfill is O(R^-1/2) and lost definiteness.
5. **Privileged routing?** No task identity or router at test time (content addressing) — a real strength. But
   privileged *design* information: AEN-1 is given the true view dimension k = 2 (O3); the "oracle view" rows use
   the true subspace; Exp1's target is drawn from the RF prior.
6. **Unseen examples?** In-support fresh samples: good. Off-support (blob tails, held-out regions, the hull): AEN-hat
   degrades 5–7×, MLP + replay 3×, MLP + replay better on 3/3 seeds (X1-a). Novel joint combinations: fails with a
   joint family (nMSE ≈ 0.9–1.1), perfect with the right additive families (X1-b).
7. **Contradictory evidence?** Commutative evidence averages the regimes (Exp3: changed-half MSE 0.85); revision needs
   recency weighting, which leaves the exact class (X1 F2, honestly reported).
8. **Mechanism changes and later returns?** Not tested (Exp3 has one change and no return). With commutative evidence
   the returning regime is "remembered" only as a count-weighted average; with global/local forgetting it has to be
   relearned. Era-versioned evidence (keeping A per era) is the obvious design and is unbuilt [HYP].
9. **Saturation?** No hard saturation: the ledger grows. "Soft" saturation is capacity competition on an inadequate
   ledger (random views: nMSE 1.06, max forgetting 0.83) — exactness does not help there (X1's own F8).
10. **Noisy observations?** Ridge averages noise; fine cells visited by few samples are noisy (tile ≫ hat error); λ
    is global, so shrinkage is not adapted to per-cell evidence. No noise sweep was run.
11. **1 000 / 10 000 shifts?** Exp1b: 1 000 recurrent shifts in d = 4, D × 2.37, evidence 3.6× the raw log, no
    plasticity loss. 10^4 not run; AEN-1 consolidation cost grows with N (full-log MLP fit + backfill) and the 2%
    acceptance gate is a multiple-testing procedure with no error control over thousands of proposals.
12. **When shared representations must change?** They cannot: families are immutable; change = append + (log-mode)
    backfill; old families stay until exact pruning (planned). An upstream encoder change invalidates every view (F9).
13. **Persistent memory complexity.** O(nnz(A) + D·targets + registry) plus, for exact growth, the raw log O(N·d).
    Measured nnz(A) exceeded the raw log 3.6–11× (d = 4) and 13× (Exp2 AEN-1). Registry ints ≈ nnz(A).
14. **Active computation.** Per query: view projections O(Σ_j d·r_j) + active features; per update: O(a²) evidence
    add + a lazy sparse CG re-solve (D up to 1.25 × 10^5, iterations grow with conditioning); per consolidation: MLP
    training on the log + O(N·a_new·a_all) backfill. Wall time ≈ 30× MLP + replay in Exp2.
15. **Outperforms simple replay?** Not on mean error in either X1 experiment (X1 says so); not off-support (X1-a);
    **yes**, in-support, on worst-task error (2×) and max forgetting (~47×) in Exp1, even against an equally tuned
    MLP + replay(1k) (X1-d), whose mean error ties AEN's.
16. **Novel combinations?** Only along its family decomposition (X1-b); AEN-1 as specified builds joint families.
17. **Truly learns neural parameters?** It learns a parametric linear head (persistent, no retrieval at inference)
    over fixed, append-only nonlinear features; the only neural network (the AGOP MLP) is discarded after each
    consolidation and survives only as frozen view matrices. Cor 2 shows this is a necessity for exactness, not an
    omission. It is genuine persistent parametric learning of a generalised additive / kernel model, not
    representation learning in a neural network.

## 7. Proposed KB entries

The full text (kb/SCHEMA.md format) is in `reviews/R2/R2-GEN_KB_ENTRIES.md`; the entries for this target are
C-R2GEN-1, -2, -3, -4, -10, -12, -13, Q-R2GEN-1, Q-R2GEN-2, D-R2GEN-1. They are reproduced here for convenience.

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
- [Q-R2GEN-1] Can AEN discover *decompositions* (which hidden directions share a family), not only subspaces, from
  order-invariant statistics — e.g. block structure of the AGOP / gradient covariance, additive-index models, ANOVA
  search admitted by X1's transaction? The oracle additive ledger is near-perfect on novel combinations (C-R2GEN-2).
- [Q-R2GEN-2] For any local / slot / tile substrate (X1, H2, H1-routed), what is the measured retention on fresh,
  tail, held-out-region and held-out-combination inputs at matched persistent memory against MLP + reservoir replay
  with an equal tuning budget? (E-GEN-X1 / E-GEN-H2 in the reviews; DIRECTIVE §25 E-B3/E-B9/E-B12.)
- [D-R2GEN-1] X1 ("exactness buys uniform retention: lowest worst-task error and forgetting") vs R2-GEN ("uniform
  retention of the memorised support; off-support and on novel combinations X1's own untuned MLP + replay retains
  capability better, C-R2GEN-1/2") — open; decisive test E-GEN-X1 (R2-GEN_on_X1 §4).
