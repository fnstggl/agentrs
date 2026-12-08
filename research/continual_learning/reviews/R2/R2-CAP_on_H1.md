# R2-CAP on H1 (HDAM) — capacity, persistent memory, active compute

Reviewer: R2-CAP (session 2; authored no proposal). Lens: capacity, persistent-memory and active-compute complexity,
storage walls, growth with experiences vs mechanisms. Numbers tagged [EMP-ours] come from
`reviews/R2/checks/R2-CAP_on_H1_*.py` with saved `.json`/`.log`/`.out` (CPU 49, 1 thread; H1's own classes imported
read-only from `proposals/H1/proto/hdam.py`). Status: complete (all six checks finished; per-seed data in the JSON files).

## 0. Version reviewed

The FINAL version: `proposals/H1/PROPOSAL.md` as assembled by H1-FIN (FINAL marker 21:49 UTC, 788 lines; tables =
`results/SUMMARY.md` regenerated 21:36; 26 data-driven edits listed in `FINALIZATION.md`), `proto/` and `results/` as
recovered in `2399e4f61`. H1 is unusually self-critical: it already falsifies "fixed-size", "capacity grows with D" and
"interference-free" for dense features. This review therefore concentrates on what H1 still *recommends* (§8): the
storage-optimal hybrid, the fixed-router block memory as the protected store, and its capacity accounting.

## Verdict (capacity lens)

**H1's own falsifications stand; its two memory recommendations do not survive DIRECTIVE §19; its generalisation result
does.** H1 already shows that dense exact HDAM is not fixed-size (Θ(min(Nd, D²))), that capacity is ≈ D, and that
interference returns at saturation; my checks agree (T7 bit-exactness reproduced; capacity ≈ D up to the decoding
criterion). What H1 still recommends fails the capacity test: (1) the routed block memory "as the protected store"
stores 4–150× fewer facts per byte than plain / fingerprint hash maps, which give the same bitwise retention; its
guarantee covers only frozen cells while unprotected facts saturate (e 0.70), and protecting tasks freezes the whole
memory within ≈ 4 tasks; (2) the "storage-optimal" dual/hybrid is storage-optimal only in persistent bytes — its
caches grow as N², updates as N^1.9 and restarts as N^3, so "D = 65k while N is small" means ≈ 10^4 samples, and the
switch rule fires only after terabyte caches. (3) "Sparsity lowers capacity" is an artefact of unbalanced WTA winners.
What survives and should be carried forward: exact ridge on a *structured* feature map (TPR, D ≈ 4.6k, primal,
170 MB, constant in N), which beats a kNN memory of the same bytes by +0.68 held-out R² (kernel ridge +0.66) on compositional
generalisation; on H1's class-incremental streams kNN matches it, so those streams are not evidence for HDAM.

## 1. Central claims and guarantees, restated with their exact assumptions

| id | H1 statement | exact assumptions | tag |
|---|---|---|---|
| T1 / H1.a | exact joint equivalence (≤ 5e-11), order/boundary-free | fixed, never-trained feature map; quadratic (ridge) objective; float64; retention = joint optimum, not non-interference | THM-ours + EMP-ours |
| T2 / H1.c | storage wall: an exactly joint-equivalent learner needs ≥ log2 C(N+K−1, K−1) bits, K = dim span{zzᵀ}; dense K = D(D+1)/2; routed K ≤ D(b+1)/2; hybrid attains min(N(d+m), K + Dm) reals | lemma needs V = Sym(D) or an inverse-closed block algebra; bound counts *bits* (≈ K·log2(1+N/K)) or *reals* for continuous injective encodings — not float64 words; persistent state only (caches excluded) | THM-ours |
| T3 / H1.d | capacity = rank ≤ D facts per output = one real per trainable readout parameter; sparsity cannot raise it, WTA lowered it | exact retrieval of arbitrary real values with a linear readout (ε-retention); WTA result is post hoc (P12) on unbalanced random-threshold winners | THM-ours + EMP-ours |
| T7 / §8.3 | routed block memory: bit-exact protection, "the only mechanism here with forgetting impossible"; capacity linear in D at storage D(b+1)/2 | fixed router; g = 0; protected blocks reject all new samples routed to them; same build/threads/query path | THM-ours (program invariant) + EMP-ours |
| H1.e | practical: dense 4k yes, 16k marginal, 65k impossible; "dual: any D while N is small"; routed 65k/262k in 0.14/0.56 GB | persistent bytes only; "N small" not quantified | EMP-ours |
| H1.f / T8 | D helps generalisation only up to the kernel limit; structure (TPR) beats dimension; routing destroys generalisation | comp/cigauss/digits streams, N ≤ 6,400 per stream, 3 seeds, baselines = MLP + replay only | EMP-ours |

## 2. Strongest objections (capacity lens)

**O1 — The DIRECTIVE §19 comparison against plain hash maps and nearest-neighbour memories was not run, and H1's own
arithmetic already says the analytic memories lose it.** H1 computes (T3(d), §8.5) 16.4 kB of packed persistent state
per storable fact for dense D = 4,096, ≈ 1.2 kB for routed b = 256, vs 0.52 kB for a raw (key, value) record, but runs
no hash-map or kNN learner in E2 and no kNN in E4/E5. Check 2 runs them at H1's own measured persistent bytes
(E2 facts: x ~ N(0, I_64), y ~ N(0, 1), ε = 10^-2; 3 seeds; all seeds agree to the digit) [EMP-ours]:

| H1 learner (bytes as stored) | facts within ε (H1 learner) | dict, float64 key + value (520 B/fact) | dict, 64-bit fingerprint + value (16 B/fact) | 1-NN buffer: exact key / key noise σ = 0.05 / 0.2 | H1 learner under key noise 0.05 / 0.2 (at 0.5 D load, its best) |
|---|---|---|---|---|---|
| dense D = 1,024 (8.4 MB) | 1,024 | 16,147 (16×) | 524,800 (512×), 0 collisions | 1.000 / 1.000 / 1.000 | 0.68–0.76 / 0.20–0.25 |
| dense D = 4,096 (134 MB) | 4,096 | 258,174 (63×) | 8,390,656 (2,048×), 0 collisions in 2·10^6 materialised | 1.000 / 1.000 / 1.000 | 0.62–0.64 / 0.17–0.19 |
| routed D = 4,096, b = 256 (8.4 MB) | 3,484–3,686 | 16,194 (4.4–4.6×) | 526,336 (143–151×) | 1.000 / 1.000 / 1.000 | 0.70–0.74 / 0.18–0.20 |

At the load where the analytic memories hold their most facts (N ≈ D) they are also the *least* robust to key noise
(at σ = 0.05: 0.01–0.05 within ε for dense at N = D, 0.29 for routed at its best load 0.9 D), whereas 1-NN retrieval is exact for random 64-d keys
up to σ = 0.2 per coordinate. Packed storage halves H1's bytes but leaves every ratio ≥ 2×. Neither memory variant of
HDAM is a competitive *fact store* under DIRECTIVE §19; their only possible advantage is generalisation, which is
the dense / kernel / TPR learners' (E4) and which the routed store lacks (E4 B ≥ 64).

Check 5 asks the complementary question — does the analytic machinery beat a nearest-neighbour memory of the *same
raw data* where generalisation matters? kNN (k and weighting tuned on stream seed 99 exactly as H1 tuned its learners,
H1's `continual_eval`, seeds 0–2) [EMP-ours]:

| stream | kNN (bytes) final / held-out / forgetting max | H1 rbf D = ∞ (bytes) | H1 rff D = 4,096 | H1 routed B = 16 | H1 MLP + full replay |
|---|---|---|---|---|---|
| comp (unseen combinations) | 0.513 / **0.242** / 0.183 (0.92 MB) | 0.918 / **0.905** / 0.004 (0.92 MB) | 0.892 / 0.864 | 0.670 / 0.560 | 0.898 / 0.851 |
| Gaussian class-incremental | **0.995** / – / 0.010 (0.79 MB) | 0.999 / – / 0.010 (3.17 MB) | 0.998 | 0.776 | 0.948 |
| split digits | **0.982** / – / 0.009 (0.65 MB) | 0.991 / – / 0.006 (0.75 MB) | 0.989 | 0.959 | 0.930 |

This **supports H1** where it matters most: on compositional generalisation the exact kernel / RFF learners are
+0.62–0.66 held-out R² above a kNN memory of identical bytes (and +0.06 above MLP + replay). On the two
class-incremental streams kNN is within 0.4–0.9 points of the dense exact learners at ≤ 1/4 of H1's bytes (H1's dual
stores one-hot float targets: 100 numbers per label on Gaussian CI), beats MLP + replay (+0.05) and the routed memory
(+0.02 to +0.22) — those streams cannot discriminate HDAM from the simplest memory and should not be cited as
evidence for it.

**O2 — The routed "forgetting impossible" store is protection by freezing a region of input space; its price in
capacity and plasticity is not reported.** (a) Protection is per routing cell (1/B of input space), not per fact:
in E9 the 32 protected blocks reject 12.5% of all future data forever. (b) E9 reports only the 2.5k protected facts;
the other 17.4k stored facts sit in unprotected blocks that keep receiving new facts against a capacity of
b = 256 each. Check 1 part 1 (H1's E9 configuration, 3 seeds, 2·10^5 new facts instead of 10^6) [EMP-ours]: the
protected facts stay bit-identical (supports T7; 12.3–13.0% of new samples rejected), but the **unprotected old facts
go from e = 0.000 (100% within 10^-2) to mean e = 0.45 after 10^5 and 0.70–0.71 after 2·10^5 new facts (9.3–9.6% within
10^-2)**; the newest facts are equally bad (0.69–0.71) because the unprotected blocks are saturated. At E9's 10^6 facts
they are near Var(y). "0 mismatches in 760,900 comparisons" therefore describes the 12.8% of memory that was frozen,
not the memory. (c) A *task* can be protected only by protecting every block its inputs touch. Check 1 part 2
(D = 16,384, b = 64, 256 blocks, 500 facts per task, protect after each task, 3 seeds) [EMP-ours]: after task 1,
216–222 of 256 blocks are protected (2% of capacity used); task 2 loses 84–88% of its samples to rejection; **from
task 5 on 100% of every new task is rejected** and the memory has stopped learning for good, with ≈ 2,000 facts
stored in a 16,384-capacity memory. With more clustered tasks (keys N(μ_t, 0.5² I), ‖μ_t‖ = 3) the collapse takes
2–5 tasks (≥ 96% rejected by task 5, 100% by task 10–20). At 1,000 or 10,000 task shifts, task-level bit-exact
protection in this design is equivalent to a frozen model. (d) E9 Part B's
"untouched cells are bit-identical without protection" uses a new task constructed by rejection-sampling inputs on
the router's own first two bits (exp_protect.py:part_b), i.e. aligned with the routing by construction — that is a
privileged-routing assumption, not a property of real task shifts. (e) A plain hash map gives bit-exact retention of
every stored fact with no rejection of new data, at 2.3× (float64-key dict) to 75× (fingerprint dict) fewer bytes per
fact than the routed store's packed 1.2 kB (O1, check 2).

**O3 — "The dual (raw-data) form runs D = 65,536 and 262,144 while N is small": "small" is ≈ 10^4 samples, and the
hybrid's switching rule ignores the active memory.** The persistent state is 8N(d+m) bytes, but the dual keeps a
non-persistent N × N Cholesky factor and an N × D float64 feature cache (hdam.py:HybridExact._extend), every update
costs O(ND + N²) and every restart replays the whole Gram build (O(N²D)). H1's rule switches to the primal only when
the raw data exceed the packed primal statistic: at D = 65,536 and d + m = 18 that is N ≈ 1.2·10^8 samples, while the
caches alone reach 16 GB at N ≈ 3·10^4 (feature cache) / 4.5·10^4 (Cholesky). Check 4 (H1's HybridExact, D = 4,096,
comp-stream shapes d = 16, m = 2, 64-sample batches = one comp task) [EMP-ours]:

| N (tasks) | persistent (H1 accounting) | non-persistent caches | observe one task | W recompute | reload (restart) | reload bit-identical |
|---|---|---|---|---|---|---|
| 1,024 (16) | 0.15 MB | 0.04 GB | 0.03 s | 0.02 s | 0.4 s | yes |
| 4,096 (64) | 0.59 MB | 0.27 GB | 0.31 s | 0.56 s | 9.1 s | yes |
| 8,192 (128) | 1.18 MB | 0.81 GB | 1.50 s | 2.71 s | 94 s | yes |
| log-log slope in N | 1 | 1.5 (→ 2) | 1.9 | 2.1 | **3.0** | |

Extrapolated to 1,000 comp tasks (N = 64k): Cholesky 32.8 GB (+ 2.1 GB feature cache at D = 4,096, 33.6 GB at
D = 65,536), ≈ 75 s per 64-sample update plus ≈ 200 s to recompute W, and ≈ 13 h per restart (slopes above); at 10,000 tasks (N = 640k): 3.3 TB of Cholesky. Even at
D = 4,096, where the primal statistic is 0.13 GB, H1's rule keeps the dual until N = 466,603 (7,290 tasks), at which
point the Cholesky would be 1.7 TB. The persistence result (E6) survives — reloads stay bit-identical — but the
restart cost is cubic in history. The switch must be decided on active memory and restart time (switch near N ≈ D),
not on persistent bytes. Consequence: H1's best unstructured generaliser (D = 65k / D = ∞, held-out 0.90) is not reachable at 1,000 comp
tasks (N = 64k: 33 GB Cholesky + 34 GB feature cache) and the primal at D = 65k is 17–34 GB plus an ≈ 10^14-flop
solve; the scalable exact options are primal D ≤ 16k and the structured TPR map (D = 4,609 → 170 MB primal), which is
also H1's best learner.

**O4 — "Capacity = one stored real per trainable readout parameter" is a statement about exact real-valued retrieval,
not about facts or bits.** (a) For discrete facts decoded by sign/argmax (H1's own classification readout), check 6
(H1's DenseExact D = 1,024, λ = 10^-6, 3 seeds) [EMP-ours]: all facts are decoded correctly up to N = 1.05–1.10 D
(binary) and 1.10–1.25 D (10 classes, m = 10), and the number of correctly decoded facts keeps rising past D (binary
1.66–1.68 D at N = 2 D, 2.81–2.89 D at N = 4 D). So D is the right order of magnitude (this **supports** T3 in
substance), but "exactly D facts" is criterion-specific. In information terms the readout recalls at most ≈ 1.1 D bits
(binary) and ≈ 5.3 D bits (10 classes) — ≈ 1 and ≈ 0.5 bits per trainable float64 parameter, 0.8–1.7% of the
readout's 64·D·m bits. (b) At H1's ε = 10^-2 tolerance each retrieved real carries
≈ ½·log2(1/ε) ≈ 3.3 bits of a 64-bit parameter. (c) T2's lower bound is in *bits* (log2 C(N+K−1, K−1) ≈ K log2(1+N/K)) or
in reals for continuous encodings; it does not establish that 8 bytes per entry are needed — the 34 GB (17 GB packed)
wall at D = 65k is a float64 design choice (float32 is known to fail on ill-conditioned data, E-A1), not a
consequence of T2.

**O5 — "Sparser WTA codes store less" is a property of H1's unbalanced winners, not of sparsity.** H1's WTA uses
random thresholds c ~ N(0, 0.25), so some units almost never win (T3(e); P12 post hoc, with a retest requested by H1).
Check 3 is that retest (D = 1,024, λ = 10^-6, exact ridge, 3 seeds) [EMP-ours]:

| code | k = 8 | k = 32 | k = 128 |
|---|---|---|---|
| H1's WTA (random thresholds): eps-capacity / rank of Z at N = 0.9 D (= 921) / units winning < 10% of mean rate | **0.5 D** / 721–739 / 26–28% | 0.9 D / 921 / 14–15% | 1.0 D / 921 / 4–5% |
| balanced WTA (unit-norm projections, no thresholds) | **1.0 D** / 921 / ≤ 0.2% | 1.0 D / 921 / 0% | 1.0 D / 921 / 0% |
| uniformly random k-subsets, Gaussian values | **1.0 D** / 921 / ≤ 0.1% | 1.0 D / 921 / 0% | 1.0 D / 921 / 0% |

H1's 0.5 D at k = 8 is reproduced exactly, and its explanation (rarely-winning units ⇒ rank deficit, s_min² ≈ 10^-32)
is confirmed; but with balanced winners or random supports, k = 8 of 1,024 reaches the full rank bound D. The verdict
H1.d "sparsity k cannot raise it (k-of-D WTA sparsity lowered it)" should read: sparsity neither raises nor lowers the
rank bound; unbalanced winner selection lowers it. This matters for DIRECTIVE §19's sparse-memory programme: sparse
codes are not capacity-penalised per se, only cheaper (k² per update) — and still bounded by D.

**O6 — Active compute walls are as binding as the storage walls.** Dense primal at D = 65,536: 2D² = 8.6 GFLOP per
sample update and D³/3 ≈ 9.4·10^13 flop per re-solve (E1 at 16k measured 7.4 ms/sample and 29 s per solve with 2
threads; ×16 and ×64 at 65k → ≈ 0.12 s/sample and ≈ 31 min per solve). The arrowhead (the only variant that restores
generalisation for routed memories) re-solves the global Schur complement over all blocks after any update: 39 s per
solve at D = 66,560 (E1) — every query that follows new data pays it. Routed blocks are cheap (2b² per sample,
b³/3 per dirty block) but are the variant that does not generalise.

**O7 — Baselines and budgets in E4/E5.** The only trained baseline is one MLP + replay architecture with a 4-point grid
(H1 §9 says so); no kNN, no hash map, no tuned RF ridge at equal bytes beyond H1's own variants; "persistent bytes"
for the dual/kernel learners count the raw data only (the N × N factor and N × D cache are excluded), so the
equal-memory comparison with the MLP (whose Adam moments are counted) is tilted toward the analytic learners.

## 3. Counterexamples and executable checks

| # | guarantee / claim attacked | script (`reviews/R2/checks/`) | outcome |
|---|---|---|---|
| 1 | routed protection = "forgetting impossible" at linear storage (T7, E9, §8.3) | `R2-CAP_on_H1_protect_capacity.py` (.log/.json, < 1 CPU-min) | T7 **supported** (protected facts bit-identical in 3/3 seeds); **counterexample** to its use as a memory: unprotected old facts e 0.000 → 0.70 after 2·10^5 new facts; task-level protection rejects 100% of new data from task 5 on |
| 2 | §19 hash-map comparison (memorisation at equal bytes) | `R2-CAP_on_H1_hashmap_equal_bytes.py` (.out/.json, 534 s) | **counterexample**: plain dict stores 4.4–63× more facts, a fingerprint dict 143–2,048×, 1-NN is exact under key noise where HDAM is not |
| 3 | "sparser WTA codes store less" (T3(e), H1.d, P12) | `R2-CAP_on_H1_wta_balance.py` (.out/.json) | H1's mechanism (rarely-winning units) **confirmed**; H1.d's attribution to sparsity **refuted**: balanced / random-support k = 8 codes reach 1.0 D |
| 4 | "dual: any D while N is small"; storage-optimal hybrid (T2(c), §8.2) | `R2-CAP_on_H1_dual_growth.py` (.log/.json, 5 CPU-min) | persistent storage-optimality **supported** (raw data only, reload bit-identical); **counterexample** for practicality: caches ∝ N^1.5→2, update ∝ N^1.9, restart ∝ N^3.0; H1's switch rule fires only after the Cholesky would exceed 1.7 TB (D = 4,096) |
| 5 | §19 nearest-neighbour comparison on E4/E5 streams at equal bytes | `R2-CAP_on_H1_knn_generalization.py` (.out/.json, 69 s) | **supports** H1 on comp (kernel 0.905 vs kNN 0.242 held-out); class-incremental streams **non-discriminating** (kNN 0.995 / 0.982 vs dense 0.999 / 0.991; kNN beats MLP + replay and routed) |
| 6 | "capacity = D facts / one real per parameter" (T3(a)) | `R2-CAP_on_H1_label_capacity.py` (.log/.json, 8 s) | order of magnitude **supported**; criterion-specific: decoded labels all-correct to 1.05–1.25 D, 1.7–2.9 D correct at 2–4 D load; ≈ 0.5–1 bit recalled per float64 parameter |

## 4. Decisive experiment (pre-registrable)

**"Equal-bytes Pareto test" (E-CAP-H1).** Question: is any HDAM variant on the Pareto frontier of
(persistent bytes + active RAM, CPU per sample) × (facts retained, generalisation) against the simplest memories?
Streams (generated by BENCH, not by H1): (i) 10^6 random facts with exact keys; (ii) the same facts queried with key
noise σ ∈ {0.05, 0.2}; (iii) a compositional stream with 1,000 tasks (64k samples) and 20 held-out combinations;
(iv) a 100-class class-incremental stream; (v) a stream where 30% of tasks must be protected bit-exactly (the
protected set is declared by the stream, not chosen by the learner's designer).
Budgets: persistent B ∈ {10 MB, 100 MB, 1 GB} **and** active RAM ≤ 4·B, CPU ≤ 20 ms per sample on one core, everything
counted (caches, Cholesky factors, buffers, Adam moments). Learners: dense primal (largest D within B), hybrid with a
switch rule based on *active* memory, TPR features (primal), routed b ∈ {64, 256} with task-level protection,
arrowhead, plain hash map (64-bit fingerprints), 1-NN / k-NN, MLP + reservoir replay, exact RF ridge, and the other
proposals' prototypes at the same B.
Registered endpoints: facts within ε = 10^-2 per MB on (i)/(ii); held-out R² on (iii) at t = 100 and 1,000;
final / worst accuracy and forgetting on (iv); fraction of new data accepted after protection and bit-exactness of
protected facts on (v).
**H1's §8 recommendations pass** iff (a) the routed store accepts ≥ 50% of non-protected new data after 1,000 tasks in
(v) while keeping protected facts bit-exact, and stores ≥ 1/2 as many facts per MB as the fingerprint hash map on
(i)–(ii); (b) the hybrid / TPR exact learner reaches held-out R² ≥ kNN + 0.05 and ≥ MLP + replay + 0.02 at every B on
(iii) at t = 1,000 within the RAM/CPU budget. **Fail** otherwise; in particular if the hash map + TPR ridge combination
dominates every HDAM variant on all five streams, HDAM's memory components should not enter the synthesis.

## 5. What is genuinely complementary / worth adopting

(I authored no proposal; this is what the lab synthesis should take from H1.)
- **The storage-wall theorem T2 and the co-activation span K** as the lab's yardstick for "fixed-size exact" claims: it
  turns a vague question into one number (dim span{zzᵀ}), and it applies to X1/X2's additive statistics too (X2's
  candidate statistic is exactly this K for conjunctive indicator features).
- **T3/T4 as falsifiable laws**: the (1 − D/N) saturation law and the per-fact ε phase transition were confirmed to
  three decimals; T4's λ/‖z⊥‖² interference law gives a cheap, exact novelty monitor for any ridge component.
- **Structure beats dimension** (TPR > D = ∞ kernel, +0.013 held-out): a compositional feature map at D ≈ 4.6k is both the
  best generaliser and the one that scales (170 MB primal state, constant in N) — this is the variant to carry forward.
- **Persistence engineering**: content-hashed seeded feature maps, replaying the original blocking for bit-identical
  reloads (E6), blocked Cholesky past 2^31 bytes (F13), and the explicit statement that batch composition is not
  bit-stable (canonical query paths are required for any bitwise guarantee).
- **Honest negative results** (H1.c/H1.d falsified by the team itself) — they should be merged as accepted constraints.
- Not adopted: the routed block memory as *the* protected store (O2; a fingerprint hash map or an immutable replay
  log gives bit-exact protection of stored facts at a fraction of the bytes and without freezing input regions), and the
  dual form beyond N ≈ 10^4 (O3).

## 6. DIRECTIVE Part 5 §10: the 17 questions

1. **What exactly is preserved?** The sufficient statistic (S, B) (or the raw data in the dual phase), exactly up to
   float64 summation order (E0 ≤ 5e-11; E6 bit-identical across restarts when the original blocking is replayed). In the
   routed memory with g = 0, the arrays of every block that receives no write, bitwise (T7); in protected blocks this is
   enforced by rejecting their new data. Old *predictions* of dense learners are not preserved: they follow the joint
   optimum and saturate past N = D.
2. **What is allowed to change?** Dense: every readout weight with every sample. Routed: the touched, unprotected
   blocks. Arrowhead: everything (the global block couples all cells; no bitwise guarantee).
3. **Mathematical guarantees.** T1 (joint ridge equivalence, exact arithmetic); T2 counting lower bound for exactly
   joint-equivalent learners (V = Sym(D) or inverse-closed block algebra; bits or reals, not float64 words); T3(a)
   rank bound for exact real retrieval; T4 Sherman–Morrison interference identity; T5 FD bound (from the cited
   source); T6 a-posteriori CG certificate; T7 a program invariant conditional on deterministic floating point.
4. **Numerical approximations.** Joint equivalence ≤ 5e-11; batch-vs-single predictions differ by up to 2.3e-14
   (8.2e-12 kernel); dual reload is bit-identical only by replaying the original batch blocking; LAPACK/BLAS segfault on
   ≥ 2^31-byte matrices required a blocked Cholesky (F13); CG solves are certified-approximate; FD and diagonal
   statistics are approximate.
5. **Privileged routing?** No task ids. The LSH router is data-independent. But E9's protected set is chosen by the
   experimenter (32 blocks), and E9 Part B's new task is rejection-sampled on the router's own bits (aligned with the
   routing by construction).
6. **Unseen examples.** Dense / kernel interpolate (comp held-out 0.86–0.905); TPR 0.918; routed fragments (0.56 → −0.11
   as B grows); for random facts nothing generalises by construction.
7. **Contradictory evidence.** Joint ridge averages it (no versions, no contexts); protected blocks *refuse* it, so a
   wrong protected answer can never be corrected without unprotecting.
8. **Mechanism changes and returns.** No mechanism: the joint optimum averages regimes; nothing recalls an earlier
   regime except by retraining (and the dual's raw data could support re-weighting, not implemented).
9. **Representations saturate.** Dense: a phase transition at N = D (every fact degrades: 26% within 1e-2 at 1.1 D);
   routed: local balls-in-bins overflow (eps-capacity 0.75–0.86 D); WTA with unbalanced winners loses rank (0.5 D at k = 8), balanced sparse codes do not (check 3); protected blocks: zero
   plasticity in their cells.
10. **Noisy observations.** Ridge averages noise; λ trades capacity for conditioning (P14: with d = 8 keys the
    eps-capacity falls to 0–0.25 D at λ = 0.1).
11. **1,000–10,000 task shifts.** Dense primal: constant state, but memorisation capacity D is exhausted after D facts
    and all old facts degrade together; dual / kernel: N² RAM and O(N²D) restart make 1,000 comp tasks (64k samples)
    infeasible at D ≥ 16k (check 4); routed: blocks saturate one by one; with task-level protection, plasticity → 0
    (check 1: 100% of new data rejected from task 5 on).
12. **Shared representations must change.** Not possible by design: the feature map and router are frozen (F9); a new
    map needs the raw history (dual) or starts from scratch.
13. **Persistent memory complexity.** Dense 8(D(D+1)/2 + Dm) packed; dual 8N(d+m) (+ non-persistent 8N² + 8ND);
    routed 8B(b(b+1)/2 + bm); arrowhead + 8(g(g+1)/2 + gm + Bbg); WTA 12·nnz(S) + 16Dm with nnz growing in N (E8);
    kernel 8N(d+m). In facts per byte (memorisation) 4.4–63× below a plain dict and 143–2,048× below a fingerprint dict (check 2).
14. **Active computation complexity.** Query 2dD + 2Dm (dense), 2d(bits + b) + 2bm (routed); update 2D² (dense),
    O(ND + N²) (dual), 2b² (routed); re-solve D³/3 (dense), b³/3 per dirty block (routed), full Schur complement
    (arrowhead, 39 s at D = 66,560); restart O(N²D) for the dual.
15. **Outperform simple replay?** Yes against H1's MLP + replay on all three streams (comp held-out +0.055 kernel,
    +0.068 TPR; class-incremental 0.999 vs 0.948); against kNN at equal bytes: far ahead on comp (0.905 vs 0.242 held-out), within 0.4–0.9 points on the class-incremental streams (check 5).
16. **Novel combinations?** Yes on comp (unseen descriptor combinations), best with the structured TPR map; routed no.
17. **Truly learns neural parameters?** Only the linear readout of a fixed random-feature network, in closed form; no
    representation is learned (by design).

## 7. Proposed KB entries (format kb/SCHEMA.md; also collected in `reviews/R2/R2-CAP_KB_ENTRIES.md`)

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
