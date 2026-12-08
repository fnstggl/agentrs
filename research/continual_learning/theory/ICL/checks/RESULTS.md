# ICL numeric checks: recorded results

Run: 2026-12-08T10:47:14Z (UTC), recorded by ICL-MATH. Machine: CLR research lane, `taskset -c 48,49`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`,
no GPU. Python 3.12.16, numpy 2.5.4, scipy 1.18.1, torch 2.14.1+cpu (CPU) from `/workspace/venvs/clr`.

Command (from `research/continual_learning/theory/ICL/checks`): `bash run_all.sh`. Each script is deterministic
(fixed seeds) and prints one `[PASS]/[FAIL]` line per check: measured value, then expectation. Wall times include
interpreter start-up.

These are [EMP-ours] numerical checks of mathematical claims, not learning-performance experiments. They need an
independent rerun before being used as major results (README rule 7).

## Summary: 102/102 checks passed

| script | passed | exit | wall s |
|---|---|---|---|
| `c01_clr_icl.py` | 19/19 | 0 | 28 |
| `c02_cmf_icl.py` | 12/12 | 0 | 3 |
| `c03_layerwise_nullspace.py` | 31/31 | 0 | 86 |
| `c04_noise_relaxation.py` | 10/10 | 0 | 84 |
| `c05_conflict_test.py` | 7/7 | 0 | 51 |
| `c06_backfill.py` | 6/6 | 0 | 1 |
| `c07_rl_icl.py` | 6/6 | 0 | 1 |
| `c08_minimality.py` | 6/6 | 0 | 1 |
| `c09_plasticity_expansion.py` | 5/5 | 0 | 3 |

## Map from checks to claims

| check | claim (file, theorem) |
|---|---|
| C01a-d | Paper Prop. 1, Prop. 4, Prop. 5 (CLR implementation reproduced); dual = CMF on rows (EXT Thm Q2.6) |
| C01e-f | Paper Props. 8-9 (OGD = GD on the ICL objective); error freezing; quantitative OGD bound (NOTES §5.3) |
| C01g | Paper Example 1 (Past = Present) and its skew generalisation (NOTES §5.5); absolute rank tolerance needed |
| C01h | Population backward transfer under exact ICL can be negative (NOTES §5.6, EXT Thm E2c) |
| C01i | Long-horizon orthonormality and rank decisions (1000 tasks) |
| C02a-d | Paper §3.2.2 CMF reproduced; Remark 4; App. G dual; growth = intrinsic linear rank (EXT Thm Q4.1) |
| C02e | Thresholded expansion under noise with leakage (EXT Thm Q4.2) |
| C02f, C02f′, C02g | Non-linear manifold and drift counterexamples (EXT Thm Q4.3); single-pass orthogonality loss (NOTES §6.2) |
| C03 A1-A8 | EXT Thm E1 and corollaries E1.a-c; Thm E2a (closure); Thm E5 (round-off amplification) |
| C03 B1-B2 | Attention (E1.d) and saturation |
| C03 C1-C2 | Top-1 MoE per-expert null spaces and routing margins (E1.g, Q6.2) |
| C03 D1 | Softmax class growth not exactly protectable (E1.h) |
| C03 E1-E2 | float32/float64 drift; bit-exact slot memory (E5, E1.f) |
| C03 F1-F2 | ReLU-polyhedral protection: exactness, DOF, capacity × 1/p (Thm E4) |
| C03 G1 | Layer-wise protection is incomplete; an exact path exists (Thm E3c) |
| C03 H1-H2 | Function-level (Jacobian null-space) protection is only first order (Thm E3d) |
| C04a | Generic emptiness of the ICL intersection under noise (Thm Q2.1; NOTES Thm G1) |
| C04b | Inconsistency of literal ICL† under recurrence (Thm Q2.2) |
| C04c-d | χ²-slab and RLS-ellipsoid relaxations: coverage and per-task bounds (Thms Q2.3-Q2.4) |
| C04e | Rank-truncation forgetting bound (Thm Q2.5) |
| C05 | Conflict test from sufficient statistics: identity, Pythagoras/forgetting budget, size, power, F-test (Thms Q7.1-Q7.2) |
| C06 | Backfill impossibility, zero-padding criterion, linear migration (Thms Q5.2-Q5.4) |
| C07 | RL: bootstrapping counterexample, world-model ICL, value conflict and contextualisation (Thms Q8.1-Q8.3, Q7.4) |
| C08 | Corrected minimality: chains, C(n,n/2) vs 2^n−1 memory states (NOTES Thm P1) |
| C09 | Exact unit freeing, compact-support expansion, layer-local least squares, saturation vs compatibility (Thms Q10.4, Q3.4, Q3.2, Q10.1) |

## Notes on individual checks

* C03 A1 deliberately reports the protected change at displacement scales 1/10/100/1000. Exactness holds in exact
  arithmetic. The growth with scale is round-off amplified by the enlarged downstream weights (Thm E5); it is not a
  violation of Thm E1.
* C03 F2's saturation counts are averages over a subsample of units. The prediction (d+1)/p is an order-of-magnitude
  law; the measured values exceed it by about 20%.
* C04d coverage 0.893 is within one binomial standard error (0.0095) of the exact 0.9.
* Checks print `(expected: ...)` strings that state the theoretical prediction. For a few purely descriptive lines
  (D1, E1, F2) the PASS flag is unconditional, and the numbers themselves are the result.

## Raw outputs

### `c01_clr_icl.py`

```
[PASS] C01a Prop.1: max relative residual of w_t on all tasks <= t (noise-free): 1.36e-15 (expected: <1e-10)
[PASS] C01b range(K_t)=null(stacked X), sin(max principal angle): 2.00e-15 (expected: <1e-10, dims equal)
[PASS] C01b dim K_T: 20 (expected: n - rank = 20)
[PASS] C01c Prop.4: min-norm point of K_T vs min-norm multitask minimiser (random alpha): 2.54e-15 (expected: <1e-10)
[PASS] C01d dual row-space representation == primal (iterate + subspace): 2.16e-15 (expected: <1e-10)
[PASS] C01e Prop.8: OGD iterate == GD on ICL objective (max gap over 2000 its): 1.48e-15 (expected: <1e-10)
[PASS] C01e Prop.8: OGD converges to a common minimiser (rel. residual task 4): 0.00e+00 (expected: <1e-6)
[PASS] C01e OGD keeps old tasks optimal when started in K_{t-1}: 1.71e-14 (expected: <1e-10)
[PASS] C01e [THM-ours] inexact OGD: old fitted outputs X_i w frozen exactly after task i: 8.37e-16 (expected: <1e-10)
[PASS] C01e   ...while the frozen state is sub-optimal (mean rel. residual): 0.035 (expected: >0 (error is preserved, not repaired))
[PASS] C01f [THM-ours] sqrt(L_t) <= sqrt(c_t) + ||X_t(I-KK^T)e||, overlapping task (50 trials): min / max ratio: 0.899 / 1.000 (expected: 0 < ratio <= 1)
[PASS] Ex.1 parallel tasks: K_2 == K_1 (dimension and span): dim 6->6, sin 3.4e-16 (expected: unchanged)
[PASS] Ex.1 parallel tasks: w_2 == w_1 (task 2 ignored), regret on task 2: |dw|=0.0e+00, regret=8.52 (expected: dw=0, regret>0)
[PASS] Ex.1 skew (rank 4+7>10, no A1): zero forgetting of task 1 but positive regret on task 2: forget=2.3e-15, regret=0.84, dim K_2=0 (expected: forget=0, regret>0, dim 0)
   task-1 population error along the stream: 8.88 8.64 10.65 9.01 7.57 5.89 5.93 4.75 5.25 5.17 4.88 0.00
[PASS] C01h [THM-ours] task-1 population error of min-norm ICL point reaches 0 once rank = n: 1.0e-25 (expected: ->0 (eventual positive population BWT))
[PASS] C01h [THM-ours] total parameter error ||w_mn - w*|| non-increasing in t (200 runs): True (expected: True)
[PASS] C01h [THM-ours] runs in which task-1 POPULATION error increases at some step (negative population BWT under exact ICL): 192/200 (expected: >0 (possible, so ICL does not protect generalisation))
[PASS] C01i 1000 rank-1 tasks in R^300 (rank 250), reorth=False: novel rows / dim K / max|K^TK-I| / max rel residual: 250 / 50 / 1.4e-14 / 2.5e-14 (expected: 250 / 50 / <1e-12 / <1e-10)
[PASS] C01i 1000 rank-1 tasks in R^300 (rank 250), reorth=True: novel rows / dim K / max|K^TK-I| / max rel residual: 250 / 50 / 1.4e-14 / 2.1e-14 (expected: 250 / 50 / <1e-12 / <1e-10)
   (long-horizon wall time 16.9s)
   storage after T=8 (n=60, protected rank r=40): primal n(1+k)=1260, dual n(1+r)=2460, covariance+rhs n(n+1)/2+n=1890, affine-Grassmannian dimension r(n-r+1)=840
== c01_clr_icl: 19/19 checks passed
```

### `c02_cmf_icl.py`

```
[PASS] C02a reconstruction of every past task with K_t (max rel. error over t): 7.7e-16 (expected: <1e-10)
[PASS] C02a final span == span(all data) (sin max principal angle): 1.0e-15 (expected: <1e-10)
[PASS] C02b growth per task == Grassmann increment; growth sequence: 312021000001100000000000000000 (expected: matches rank increments; zeros on recurrences)
[PASS] C02c order invariance of the final span (5 random orders, max sin angle): 1.7e-15 (expected: <1e-10)
[PASS] C02c dual basis B_t: #cols = n - dim, annihilates all past Y_i: final 39 cols (expected: 39)
[PASS] C02d 300 experiences from 12 linear mechanisms: total columns: 12 (expected: 12 (intrinsic rank, not #experiences))
[PASS] C02e noise sigma=1e-3: exact-rank expansion size after 10/50/300 experiences: 30/50/50 (expected: -> ambient n=50 (growth ~ #samples))
[PASS] C02e threshold = noise level only (tau=4 sigma(sqrt n+sqrt m)=0.035): size: 14 (expected: >12: spurious growth from leakage ||Y0||*sin(angle) of earlier noisy basis estimates)
[PASS] C02e threshold with leakage margin (tau=0.3, max||Y0||=7.8): size; sin angle to true span: 12; 1.5e-02 (expected: 12; small)
[PASS] C02f circle (intrinsic dim 1) in 50 Fourier features: expansion size: 50 (expected: 50 = linear span, not 1)
[PASS] C02f' literal single-pass update on the same stream: #cols / max|K^TK-I|: 399 / 1.0e+00 (expected: >50 cols (impossible for an orthonormal basis): loss of orthogonality; CGS2 version above gives 50)
[PASS] C02g drifting 1-dim subspace along a curve in R^20: expansion size after 200 steps: 20 (expected: 20 (=n): every task is 1-dim, the span is not)
== c02_cmf_icl: 12/12 checks passed
```

### `c03_layerwise_nullspace.py`

```
[PASS] A1 projected random displacement x{1,10,100,1000} (all W, b, LN gain/shift): max rel. change of protected outputs: 8.5e-14 / 7.7e-11 / 8.2e-08 / 8.0e-05 (expected: round-off only at x1 (<1e-12); grows with the new weight norms (round-off amplified by ||W'||, exact in exact arithmetic))
[PASS] A1 unprojected displacement x1e-3: change: 6.0e-03 (expected: >1e-5)
[PASS] A2 weights projected on input space only, biases updated freely: change: 4.0e+00 (expected: >1e-3 (bias must be in the augmented projector))
[PASS] A3 400 projected GD steps on a new task: new loss start->end; protected rel. change: 1.960->0.001; 4.1e-15 (expected: decreases; <1e-10)
[PASS] A4/A5 Adam 200 steps, proj_grad: protected rel. change; new loss: 6.3e-01; 0.000 (expected: >1e-4 (violation))
[PASS] A4/A5 Adam 200 steps, proj_disp: protected rel. change; new loss: 3.0e-15; 0.000 (expected: <1e-10)
[PASS] A4/A5 AdamW 200 steps, proj_grad: protected rel. change; new loss: 6.3e-01; 0.000 (expected: >1e-4 (violation))
[PASS] A4/A5 AdamW 200 steps, proj_disp: protected rel. change; new loss: 3.1e-15; 0.000 (expected: <1e-10)
[PASS] A6 heavy-ball momentum across a projector change (keep_buffer): task-2 protected rel. change: 1.4e-02 (expected: >1e-4 (stale buffer leaks))
[PASS] A6 heavy-ball momentum across a projector change (project_displacement): task-2 protected rel. change: 1.2e-15 (expected: <1e-10)
[PASS] A7 ReLU+LN net: output change at the midpoint of two protected inputs / at fresh inputs: 9.99e+00 / 8.53e+00 (expected: >1e-3 (not protected))
[PASS] A7 deep AFFINE net (biases): change at affine / non-affine linear combinations of protected inputs / at fresh inputs: 4.2e-11 / 7.2e+04 / 2.3e+05 (expected: <1e-9 (affine-hull closure) / >1e-3 / >1e-3)
[PASS] A7 ReLU net: change at convex combinations of protected inputs: 5.2e+00 (expected: >1e-3 (span closure fails after a nonlinearity))
[PASS] A8 BatchNorm (train mode), zero weight change: output of the same protected sample in two batches differs by: 2.00 (expected: >0 (per-sample function assumption violated))
[PASS] B1 2-block self-attention, 3 protected sequences x 6 tokens, projected displacement x1 / x100: protected rel. change; fresh-sequence change: 8.2e-14 / 5.0e-06; 2.6e+10 (expected: <1e-12 at x1 (larger at x100: near-dependent attention outputs fall under the rank tolerance and round-off is amplified))
[PASS] B1 per-map remaining input DOF (d+1 - rank of 18 token rows): 7 (expected: 25-18 = 7)
[PASS] B2 5 protected sequences (30 token rows > d+1=25): remaining DOF: 0 (expected: 0 (saturated: every position of every protected sequence costs a dimension))
[PASS] C1 40 protected tokens, d=16: remaining DOF dense layer vs 4 top-1 experts: 0 vs 448 (expected: 0 vs >0 (each expert only protects the tokens routed to it))
[PASS] C1 projected router + per-expert displacements x10: routing identical; protected output change: True; 2.3e-13 (expected: True; <1e-10)
[PASS] C2 new expert with logit below every protected top logit / with a key aligned to a protected token: #re-routed protected tokens: 0 / 20 (expected: 0 / >0 (routing margin condition))
[PASS] D1 adding a class whose weights lie in null(protected features): max change of old-class probabilities: b=0: 3.6e-02; b=-10: 1.7e-06; b=-30: 3.6e-15 (expected: logit preserved but probabilities change unless bias -> -inf (exact only in the limit))
[PASS] E1 float32: protected rel. drift after 10/100/1000 projected updates (projector computed once, float64->cast): 2.6e-07 / 4.2e-07 / 3.1e-06 (expected: grows ~ sqrt(#updates) x eps_mach; not bit-exact)
[PASS] E1 float64: protected rel. drift after 10/100/1000 projected updates (projector computed once, float64->cast): 4.8e-16 / 1.3e-15 / 4.5e-15 (expected: grows ~ sqrt(#updates) x eps_mach; not bit-exact)
[PASS] E2 disjoint-slot memory (embedding rows never addressed by protected inputs), float32, 1000 updates: max |change| of protected rows: 0.0e+00 (expected: 0.0 exactly (bit-exact))
[PASS] F1 activation prob 0.5: mean per-unit DOF null-space vs polyhedral (N=30 > d+1=21); max |change| of protected hidden activations after polyhedral step: 0.0 vs 5.8; 1.5e-14 (expected: 0 vs >0; <1e-12 (exact for finite steps))
[PASS] F1 activation prob 0.1: mean per-unit DOF null-space vs polyhedral (N=30 > d+1=21); max |change| of protected hidden activations after polyhedral step: 0.0 vs 18.3; 2.7e-15 (expected: 0 vs >0; <1e-12 (exact for finite steps))
[PASS] F2 protected samples needed to saturate a unit (polyhedral rule) vs activation probability: p=0.5: N_sat=50 (pred (d+1)/p=42); p=0.25: N_sat=110 (pred (d+1)/p=84); p=0.1: N_sat=250 (pred (d+1)/p=210) (expected: ~(d+1)/p: sparse activations multiply exact capacity by 1/p)
[PASS] G1 f(x)=v1 relu(w1 x)+v2 relu(w2 x), protect f(1)=1, new task f(-1)=1: best |error| reachable by layer-wise null space: 1.00 (expected: 1.00 (stuck: dw=0, dv in span(1,-1)))
[PASS] G1 exact path (zero the outgoing weight, move the now-irrelevant unit, re-grow it) keeps f(1)=1 and reaches f(-1)=: 1.00; f(1) preserved on every waypoint: True (expected: 1.00; True)
[PASS] H1 f=a*b*x, step along the Jacobian null direction: log-log slope of |df| vs eta: 2.00 (expected: 2 (second order, never exact))
[PASS] H2 MLP, step in the null space of the output Jacobian on protected samples (DOF 1756): log-log slope; |df| at eta=0.1: 2.47; 5.8e-03 (expected: >=2 (first-order exact only), |df|>>round-off)
== c03_layerwise_nullspace: 31/31 checks passed
```

### `c04_noise_relaxation.py`

```
[PASS] C04a noisy tasks, ranks 3+4 (direct sum): rank(stack)=7, sum ranks=7; fraction of 200 trials with non-empty intersection: 1.00 (expected: 1.00)
[PASS] C04a noisy tasks, ranks 6+6 > n: rank(stack)=10, sum ranks=12; fraction of 200 trials with non-empty intersection: 0.00 (expected: 0.00)
[PASS] C04a noisy tasks, recurrence X2 = X1: rank(stack)=3, sum ranks=6; fraction of 200 trials with non-empty intersection: 0.00 (expected: 0.00)
[PASS] C04b same full-rank task repeated T=1/4/16/64 times (sigma=1): ICL-dagger mean ||w-w*||^2: 0.325 / 0.352 / 0.357 / 0.329 (expected: constant = sigma^2 tr((X^TX)^-1) = 0.339 (inconsistent))
[PASS] C04b ... pooled least squares (RLS): 0.3246 / 0.0879 / 0.0208 / 0.0054 (expected: 0.339/T)
[PASS] C04c per-task chi2 slabs (T=20, delta=0.1): coverage of w* over 1000 trials: 0.910 (expected: >= 0.9)
[PASS] C04c bound ||X_i(w-w*)|| <= 2 sqrt(s_i) for feasible points (tested on the pooled LS estimate when feasible): held in all 943 feasible cases (expected: always)
[PASS] C04d aggregate ellipsoid (storage n^2): coverage: 0.893 (expected: >= 0.9)
[PASS] C04d per-task bound ||X_i(w-w*)||^2 <= 4 beta on ellipsoid boundary points (when covered): True (expected: True)
[PASS] C04e truncated ICL (tau=1e-2,1e-4,1e-6): max_i ||X_i(w_T-w_i)|| / (tau ||w_T-w_i||): 0.798 (expected: <= 1)
== c04_noise_relaxation: 10/10 checks passed
```

### `c05_conflict_test.py`

```
[PASS] C05a Delta from raw data vs from sufficient statistics (A,b) only: 0.761648 vs 0.761648 (expected: equal)
[PASS] C05b Pythagoras: Delta == ||X_o(w_p-w_o)||^2 + ||X_n(w_p-w_n)||^2: 0.761648 vs 0.761648 (expected: equal)
[PASS] C05c H0 full rank (q=8): q from ranks = 8; empirical type-I error at alpha=0.05: 0.0548 (expected: 0.05 +/- 0.0103)
[PASS] C05d power full rank (q=8): |d|=0.1: lambda=0.3 pred=0.061 emp=0.062; |d|=0.2: lambda=2.2 pred=0.140 emp=0.135; |d|=0.4: lambda=8.5 pred=0.504 emp=0.495 (expected: empirical == noncentral chi2 prediction)
[PASS] C05c H0 partial overlap (q=2): q from ranks = 2; empirical type-I error at alpha=0.05: 0.0452 (expected: 0.05 +/- 0.0103)
[PASS] C05d power partial overlap (q=2): |d|=0.1: lambda=0.4 pred=0.077 emp=0.080; |d|=0.2: lambda=1.6 pred=0.186 emp=0.188; |d|=0.4: lambda=5.8 pred=0.566 emp=0.597 (expected: empirical == noncentral chi2 prediction)
[PASS] C05e unknown sigma, F(q, m_o+m_n-r_o-r_n) test: empirical type-I error: 0.0503 (expected: 0.05 +/- 0.0103)
== c05_conflict_test: 7/7 checks passed
```

### `c06_backfill.py`

```
[PASS] C06a identical old statistics (A,B,y^Ty) for D1={e1,e2} and D2={rotated}: True (expected: True)
[PASS] C06a ...but joint ridge solutions with new feature x1*x2 differ by: 0.533 (expected: >0 => backfill needs the raw data)
[PASS] C06b zero-padded RLS vs joint ridge, ReLU feature (active on old data) (fraction of old samples where feature != 0: 0.41): rel. gap 3.2e-03 (expected: >1e-3)
[PASS] C06b zero-padded RLS vs joint ridge, compact-support feature silent on old data (fraction of old samples where feature != 0: 0.00): rel. gap 7.9e-16 (expected: <1e-12)
[PASS] C06c lambda=0: migrated statistics == joint LS on re-featurised raw data; prediction change on fresh inputs: 2.3e-15; 2.8e-15 (expected: <1e-10; <1e-10)
[PASS] C06c ridge lambda=5, non-orthogonal M: migrated == joint ridge in new coordinates; but predictions change by: 2.7e-14; 5.4e-01 (expected: <1e-10; >0 (regulariser not invariant))
== c06_backfill: 6/6 checks passed
```

### `c07_rl_icl.py`

```
[PASS] C07a one-state MDP, 50 value iterations: ICL-constrained value vs plain iteration vs V*: 1.000 vs 9.948 vs 10 (expected: ICL stuck at the first target 1.0)
[PASS] C07b world-model ICL over 4 tasks with different visited state slices: max error on ALL past transitions: 5.8e-15 (expected: <1e-10)
[PASS] C07b sequential gradient fine-tuning (to convergence on each task): max error on earlier tasks' transitions: 0.26 (expected: >0.05 (forgets when visited slices are non-orthogonal))
[PASS] C07b dim of ICL null space vs unvisited input directions; error on a fresh visited-span / unvisited input: 2 vs 2; 3.2e-15 / 2.42 (expected: equal; ~0 / >0 (null space = epistemic uncertainty))
[PASS] C07c task-agnostic Q-regression, rewards differ: regret on task 2 after ICL: 12.0 (expected: >0, task-1 values kept)
[PASS] C07c task-conditioned features [s, s*1{task1}, s*1{task2}]: both tasks exact: 8.9e-16, 2.2e-16 (expected: ~0, ~0)
== c07_rl_icl: 6/6 checks passed
```

### `c08_minimality.py`

```
[PASS] C08 n=3: incomparable K pairs can never share a memory state (1-step continuation): True (expected: True)
[PASS] C08 n=3: comparable pairs / a maximal chain of length 3 can (smallest-first rule, all continuations of length<=3): True / True (expected: True / True)
[PASS] C08 n=3: minimal #memory states without / with violation detection: 3 / 7 (expected: C(n,n/2)=3 / 2^n-1=7)
[PASS] C08 n=4: incomparable K pairs can never share a memory state (1-step continuation): True (expected: True)
[PASS] C08 n=4: comparable pairs / a maximal chain of length 4 can (smallest-first rule, all continuations of length<=3): True / True (expected: True / True)
[PASS] C08 n=4: minimal #memory states without / with violation detection: 6 / 15 (expected: C(n,n/2)=6 / 2^n-1=15)
== c08_minimality: 6/6 checks passed
```

### `c09_plasticity_expansion.py`

```
[PASS] C09a freeable units = H - rank(A(P)); protected rel. change after freeing + re-initialising them: 44 = 64 - 20; 1.2e-15 (expected: <1e-12)
[PASS] C09b bump gadget: protected max |change| / new-input output / output change at a nearby non-protected input: 0.0e+00 / 7.000 / 5.54 (expected: 0 / 7.000 / >0 (local, non-generalising learning))
[PASS] C09c layer-local constrained LS, consistent targets: residual on new targets / change on protected inputs: 2.7e-15 / 1.0e-15 (expected: ~0 / ~0)
[PASS] C09c layer-local constrained LS, target changes the in-span sample: residual on new targets / change on protected inputs: 1.0e+00 / 1.4e-15 (expected: >0 (unreachable) / ~0)
[PASS] C09d after saturation (dim K = 0): loss on a new compatible task / on a conflicting task: dimK=0; 3.3e-25 / 3.33 (expected: 0 / >0 (saturation only bites when Assumption 1 fails))
== c09_plasticity_expansion: 5/5 checks passed
```
