# PROPOSAL E2 — Fast statistics, slow features: class prototypes transported by stored anchors

Family 2, RQ-D; it touches RQ-B (H-B2, representation transport). Code: `cls_lab.py`, the `stale_proto` /
`transported_proto` entries of every CIFAR row, available for any learner.

## 1. Idea

The literature and our first runs give two facts.
- In class-incremental learning, a nearest-class-mean read-out over learned features often beats the parametric head,
  because it has no recency bias (SCR, iCaRL; our DER++ / ER at M = 720: NCM 0.224 / 0.182 vs head 0.174 / 0.165).
- NCM over the *store* uses only the M stored items.

A CLS-shaped alternative splits the work:
- The **fast system** stores, for every class, a prototype p_c: the mean feature of **all** N_c training items of
  the class, computed once at acquisition. That is 256 floats per class, and it summarises items the store no
  longer holds.
- The **slow system** keeps learning the features.

The problem is staleness: p_c lives in the features of the time it was computed. E2 transports p_c with the drift
measured on the few stored exemplars of that class (its *anchors*). Biologically this is reconsolidation: a trace is
re-expressed through the current cortex when it is reactivated. Computationally it is first-order transport of a
sufficient statistic.

## 2. Formulation

Let φ_t be the normalised penultimate features of the slow model after task t.
- At the acquisition of class c (end of task t_c), store:
  - the prototype p_c = mean_{i ∈ D_c} φ_{t_c}(x_i), over all training items;
  - for each stored exemplar a ∈ S_c, its anchor feature φ_{t_c}(x_a). It is invalidated if the reservoir evicts a.
- At time T:

      δ_c(T) = mean_{a ∈ S_c still stored} [ φ_T(x_a) − φ_{t_c}(x_a) ]      (anchor drift)
      p̂_c(T) = normalise( p_c + δ_c(T) )                                   (transported prototype)
      ŷ(x) = argmax_c ⟨ φ_T(x), p̂_c(T) ⟩

- Comparators, all at the same time T:
  - stale prototypes, p_c without δ;
  - store-only NCM, the class means of S_c in φ_T. This is retrieval-enabled inference;
  - the parametric head.

Persistent state: C × d floats for the prototypes, plus |S| × d floats of anchor features. That is 80 × 256 + M × 256
floats: 0.08 MB + 0.18 MB at M = 180. It is far smaller than one stored image per class.

## 3. Why it can carry knowledge beyond the store

- p_c is a sufficient statistic (first moment) of all N_c items, not of the M_c stored ones. Its estimation error
  shrinks like 1/N_c, against 1/M_c for store-only NCM.
- Transport is exact if the feature change restricted to class c is a translation. It is first-order otherwise.
- The anchors measure the drift; they do not estimate the class mean. A few anchors can therefore correct a
  prototype that is built from all the data.
- This is the statistics analogue of the lab's exact cumulative learning (exact on frozen features, R1-R7), extended
  to features that keep learning.

## 4. Protected unit, closure, exactness

- **Protected unit:** the class prototype, a statistic of all past data.
- **Closure:** the feature map φ, which is NOT protected. It drifts, and the transport compensates first-order.
- **Exactness:** exact only for a translation drift. Bounded error otherwise:
  ‖p̂_c − p_c^true(T)‖ ≤ ‖δ_c − δ_c^true‖ + the non-translation part of the drift. Both are measurable at run time
  from the spread of the anchor drifts.
- **Plasticity:** unaffected, since the representation learns freely.

## 5. Failure modes

1. Non-translational drift: features rotate, or the class's cluster changes shape. A first-moment transport cannot
   follow that. The fix is affine transport (Procrustes on the anchors), which needs more anchors than dimensions,
   or a lower-dimensional projection.
2. Too few anchors at M = 180 (≈ 2 per class, some classes have 0): δ_c is noisy and may be unavailable.
3. Head-free NCM read-outs need features in which classes are mean-separable. Within-class multimodality is lost.

## 6. Decisive tests

On the same CIFAR runs as E1, for every learner and every M:

| id | test | kill if |
|---|---|---|
| T1 | transported prototypes vs store-only NCM, both in φ_T | not better at binding M → statistics add nothing beyond the store |
| T2 | transported vs stale prototypes | not better → no measurable drift, or transport fails; then the stale version is the mechanism |
| T3 | transported prototypes vs the parametric head | reported separately: the prototype memory is a retrieval-like read-out but holds statistics, not items |
| T4 | the gap T1 as M grows | must shrink to ≈ 0 at generous M, where the store holds the class means itself |

## 7. Status after the discovery runs (RESULTS.md §4)

| test | result |
|---|---|
| T1 | Passed. Transported prototypes ≥ store-only NCM in every measured case, by +0.00 to +0.10, largest at binding memory. |
| T2 | Passed. Transported vs stale: +0.03 to +0.46. Stale statistics collapse under feature drift (FE-3). |
| T3 | Transported prototypes beat the head of non-EMA learners (DER++ CIFAR M=3,600: 0.319 vs 0.217). They are about equal to a slow EMA head. |
| T4 | Passed. The gap to store-NCM shrinks to ≈ 0 at generous M. |

E2b (all-data LDA, transported means, stale covariance):
- worse than NCM at M = 180;
- better at M ≥ 3,600 (CLIP DER++ M = 36,000: 0.781 ≥ frozen-CLIP SLDA 0.769).

**Supported (discovery) as a component.** It is not yet a winner: it stays below exact statistics on a strong fixed
space (CLIP SLDA) and below the random-2048 exact head on CIFAR.

**Recommended next step:** class-conditional second-moment transport (AdaGauss-style) plus a wide feature base.
