# I1 RESULTS — LIBRA toy (discovery mode; claims are "supported (discovery)" at most)

Code: `grids.py` (bitboard DSL, tested by `test_grids.py`), `toy_libra.py` (world, stream, search, learners,
oracle raw memory), `rawmem_sim.py` (non-oracle raw memory), `analyze.py`. Batches: `run_batch.sh`, `run_rawsim.sh`.
Run ids = result file names in `results/main/`, `results/adv/`, `results/rawsim/` (e.g. `curriculum_p0.5_s3_B50000`).
All runs: CPU 103, one thread, each run < 3 min.

## 1. Setup

**World.** 8×8 binary grids, 16 primitives (4 zero-fill shifts, flip_h, flip_v, transpose, rot90, invert, dilate,
erode, outline, gravity-fill, sym_h, sym_v, xor_h). Per seed a hidden hierarchy is generated:
- 6 level-1 concepts = 3 primitives each, rejected if equal (on 24 probes) to any ≤ 2-primitive program;
- 5 level-2 concepts = 2-3 level-1 concepts (6-9 primitives), rejected if equal to any ≤ 3-primitive program;
- 4 level-3 concepts = 2 level-2 concepts (12-18 primitives);
- held-out **novel** compositions never shown in the stream: 4 new triples of level-1 concepts (L2-novel), 3 new
  pairs of level-2 concepts (L3-novel). All concepts non-degenerate on 24 probe grids.

**Stream (curriculum).** Each concept appears in 4 tasks; phase 1 = 24 level-1 tasks, phase 2 = 20 level-2, phase 3
= 16 level-3 (shuffled within phase). A task = concept, with probability p_noise one random **nuisance** primitive
prepended or appended; 3 train pairs; scored on 5 held-out test inputs; **solved = all 5 test outputs exact**.
After the stream: **retention** probes (one fresh noise-free task per seen concept, 15) and **novel** probes (7);
no learning during probes. p_noise = 0.5 (main) and 1.0 (always-nuisance, adversarial).

**Compute.** Every method searches with the same uniform-cost (prior-ordered) search with observational-equivalence
pruning. Budget B = 50,000 **primitive applications** per decision; a library token of inlined length k costs k.
"Decision compute" = primitive applications until the first consistent program (or the whole budget).

**Methods.**
| id | what | learns? |
|---|---|---|
| frozen | 16 primitives, uniform prior | no ("frozen model") |
| prior | learns a unigram prior over primitives | prior only |
| macro | OOPS-like: every solved MAP program frozen as a token, one Dirichlet-multinomial prior, no gate | yes |
| libra_syn | MDL-gated abstractions, syntactic refactoring | yes |
| libra | MDL-gated abstractions, refactoring modulo behavioural fingerprints (probes = own experienced inputs) | yes |
| libra_c | libra + reuse-weighted episodic program cache (empirical-Bayes mixture weight) | yes |
| rawmem_eq / _inf | frozen + **perfect raw memory** + **ORACLE retrieval** of the 2 most recent past tasks of each hidden component concept, re-solved recursively at decision time; macros = their solutions + sub-fragments (½ prior mass on full solutions). eq: whole decision ≤ B; inf: each sub-search ≤ B | no |
| rawsim_eq / _inf | frozen + perfect raw memory + **similarity retrieval** (fixed embedding of example pairs, top-4, recursive depth 2), after a direct frozen attempt with B/2 | no |

All learning methods get the same DreamCoder-style offline retries of their 3 most recent failures every 3 tasks
(counted as offline compute). Frozen/raw-memory methods get none (they do not learn).


Determinism check: `results/guard` re-ran frozen / macro / libra_c with identical seeds; their numbers are identical
to `results/main` (the pipeline is deterministic per seed).

## 2. Headline: curriculum stream, p_noise = 0.5, 5 seeds (mean ± sd over seeds; compute = median primitive applications per decision)

**Online stream (each task scored when it arrives, before learning from it)**
| method | L1 | L2 | L3 | compute L1 / L2 / L3 |
|---|---|---|---|---|
| frozen | 0.95 ± 0.04 | 0.13 ± 0.07 | **0.00** ± 0.00 | 1.7k / 50k / 50k |
| prior | 0.94 ± 0.05 | 0.17 ± 0.09 | 0.00 | 1.6k / 50k / 50k |
| macro (OOPS-like) | 0.86 ± 0.11 | 0.62 ± 0.25 | 0.47 ± 0.34 | 1.1k / 4.3k / 50k |
| libra_syn | 0.95 ± 0.05 | 0.52 ± 0.17 | 0.17 ± 0.13 | 2.0k / 18k / 50k |
| libra | 0.95 ± 0.05 | 0.73 ± 0.16 | 0.38 ± 0.25 | 1.7k / 4.4k / 50k |
| **libra_c** | 0.92 ± 0.11 | **0.86** ± 0.10 | **0.78** ± 0.19 | 0.85k / 2.2k / **6.7k** |
| libra_cg (guarded) | 0.96 ± 0.05 | 0.81 ± 0.09 | 0.62 ± 0.24 | 0.83k / 2.4k / 12k |
| rawmem_eq (oracle retrieval, = B) | 0.95 ± 0.04 | 0.67 ± 0.26 | 0.20 ± 0.24 | 1.7k / 19k / 50k |
| rawmem_inf (oracle retrieval, unbounded) | 0.95 ± 0.04 | 0.76 ± 0.15 | 0.65 ± 0.28 | 1.7k / 19k / **98k** |
| rawsim_eq (similarity retrieval, = B) | 0.95 ± 0.04 | 0.05 ± 0.06 | 0.00 | 1.7k / 50k / 50k |
| rawsim_inf (similarity retrieval, unbounded) | 0.95 ± 0.04 | 0.36 ± 0.16 | 0.12 ± 0.14 | 1.7k / 214k / **506k** |

**Retention probes after the stream (fresh noise-free instance of every seen concept, no learning)**
| method | L1 | L2 | L3 | compute L1 / L2 / L3 |
|---|---|---|---|---|
| frozen | 0.93 | 0.16 | 0.00 | 756 / 50k / 50k |
| macro | 0.93 | 0.80 | 0.55 | 40 / 103 / 319 |
| libra | 0.97 | 0.92 | 0.65 | 10 / 65 / 3.7k |
| **libra_c** | **1.00** | **1.00** | **0.90** ± 0.20 | 31 / 36 / **96** |
| rawmem_inf (oracle) | 0.93 | 0.88 | 0.75 | 756 / 12k / 86k |
| rawsim_inf | 0.93 | 0.52 | 0.15 | 756 / 350k / 672k |

**Novel compositions never seen (L2-novel: new triple of known L1 concepts; L3-novel: new pair of known L2 concepts)**
| method | L2-novel | L3-novel | compute |
|---|---|---|---|
| frozen | 0.00 | 0.00 | 50k / 50k |
| macro | 0.75 | 0.47 | 26k / 7k |
| libra | 0.90 | 0.73 | 1.5k / 6.8k |
| **libra_c** | 0.85 ± 0.20 | **0.93** ± 0.13 | 8.2k / **570** |
| rawmem_inf (oracle) | 0.95 | 0.40 | 20k / 94k |
| rawsim_inf | 0.20 | 0.00 | 368k / 554k |

Paired per-seed differences (all levels pooled, 5 seeds; mean [min, max]):
- libra_c − frozen: stream **+0.44** [+0.30, +0.55]; retention **+0.55** [+0.33, +0.67]; novel **+0.89** [+0.71, +1.00].
- libra_c − rawmem_eq (oracle, equal compute): stream +0.20 [+0.05, +0.42]; retention +0.27 [+0.07, +0.47];
  novel +0.34 [0.00, +1.00].
- libra_c − rawmem_inf (oracle, unbounded compute): stream +0.05 [−0.13, +0.33]; retention +0.11 [−0.13, +0.40];
  novel +0.14 [−0.14, +0.40]. **Not separated in solve rate**; the difference is compute (below).
- libra_c − rawsim_inf (non-oracle, unbounded compute): stream +0.33 [+0.08, +0.45]; retention +0.39 [0.00, +0.53];
  novel +0.76 [+0.57, +0.86].

## 3. Against "frozen model + perfect raw memory"

- With an **oracle** telling it which past tasks hold the components, the frozen searcher can re-derive the needed
  structure from raw data at decision time. At **equal** per-decision compute it reaches L3 0.20 vs libra_c 0.78.
  With **unbounded** compute it reaches 0.65 (libra_c 0.78), at a median **98k vs 6.7k** primitive applications per
  L3 decision (≈ 15×; on solved L3 tasks only: 62.5k vs 3.5k, ≈ 18×). On *novel* L3 compositions it stays at 0.40
  vs 0.93, because it can only retrieve the components the oracle names, not discover reusable parts.
- With **realistic similarity retrieval** (no oracle) and unbounded compute it reaches L3 0.12 at a median ~506k per
  decision (≈ 75× libra_c) and 0.00 on novel L3.
- Lifetime compute (all stream decisions + offline retries): libra_c 1.43M, frozen 1.79M, rawmem_inf 2.75M,
  rawsim_inf 13.0M primitive applications. The learner's sleep-time refactoring is NOT included in these counts
  (it is CPU time: libra_c ≈ 11 s wall per 60-task run in total, vs 16 s for frozen's searches).

This is the predicted pattern (PROPOSAL §0.3): raw memory holds all the information; the learner's advantage is
amortized computation, plus not needing to know *which* experiences are relevant. Depth here is only 3, so the
predicted growth of the compute gap with depth is **not yet shown** (it is the decisive next experiment).

## 4. The compounding signature (bits of solutions)

Mean code length of solved stream programs under the learner's own prior at solve time vs the same program under the
uniform 16-primitive code (4 bits per primitive), p_noise = 0.5:

| method | L1 | L2 | L3 |
|---|---|---|---|
| frozen | 13.5 vs 13.5 | 18.5 vs 18.5 (13 solved) | — (0 solved) |
| libra | 13.2 vs 13.8 | 12.3 vs 29.4 | 14.8 vs 52.3 |
| libra_c | 10.5 vs 14.1 | 11.2 vs 31.3 | **11.8 vs 60.8** |

Level-3 solutions are ~5× shorter in the learned code than in the birth code, so they sit inside the same ~15-bit
search horizon as level-1 tasks did at birth: reach moved by two levels at fixed compute. The learned library is
small: libra_c ends with 9.6 abstractions + 33 cached programs on average (macro: 32 macros).

## 5. Which storage mechanism matters (ablations)

- **Semantic vs syntactic refactoring:** libra − libra_syn: stream +0.12 [−0.02, +0.27], novel +0.20. Refactoring
  modulo behavioural fingerprints finds reuse that syntax hides (commuting / rewritten variants).
- **Abstraction alone is too conservative:** libra (MDL only) L3 0.38; it admits only ~7 entries because 4
  repetitions of a 3-primitive concept barely pay for its definition under the strict MDL + log2(#candidates) gate.
- **Cache alone (macro) is fragile:** strong under exact repetition (L3 0.47) but see §6.
- **Both channels (libra_c) are best** on every L2/L3 metric at p_noise = 0.5.

## 6. Adversarial streams and failures (reported as prominently as the successes)

**6.1 Always-nuisance stream (p_noise = 1.0; every instance wrapped in a random primitive), 5 seeds.**
| method | stream L1 / L2 / L3 | retention L1 / L2 / L3 | novel L2 / L3 |
|---|---|---|---|
| frozen | 0.90 / 0.08 / 0.00 | 0.93 / 0.16 / 0.00 | 0.00 / 0.00 |
| macro | **0.51** / 0.11 / 0.00 | **0.67** / 0.20 / 0.00 | 0.25 / 0.07 |
| libra | 0.89 / 0.50 / 0.06 | 0.97 / 0.60 / 0.15 | 0.35 / 0.13 |
| libra_c | 0.82 / 0.51 / 0.15 | 0.97 / 0.76 / 0.40 | 0.65 / 0.27 |
| rawmem_inf (oracle) | 0.90 / 0.37 / 0.06 (335k at L3) | 0.93 / 0.64 / 0.20 | 0.50 / 0.33 |

- Compounding largely **stalls**: L3 0.15. Cause (diagnosed in `scratch/debug3.py`): the nuisance primitive
  algebraically absorbs or cancels part of the concept (e.g. `sym_h·outline·flip_h·sh_u` is minimally
  `sym_h·outline·sh_u`), so the concept is not a sub-span of any minimal program, even modulo fingerprints. Only 3-5
  abstractions get admitted.
- **Naive caching is worse than learning nothing:** macro L1 0.51 vs frozen 0.90 (paired −0.15 overall). Every
  macro carries nuisance and dilutes the base grammar: accessibility forgetting.
- libra_c also loses L1 accuracy (0.82 vs 0.90): the reuse-weighted cache still dilutes base access.

**6.2 Flat stream (no shared structure; 60 random 3-4 primitive programs), 3 seeds.** frozen 0.92, libra 0.91,
libra_c 0.90, libra_cg 0.92, **macro 0.33**. The MDL gate admits ~0 abstractions (correct); libra_c caches 59
programs that are never reused and costs ~0.02. Naive macro caching collapses (−0.59).

**6.3 No curriculum (only L2 then L3 tasks), 3 seeds.** Everyone fails: frozen 0.08 / 0.00, libra 0.17 / 0.00,
libra_c 0.13 / 0.08, rawmem_eq 0.08 / 0.00 (L2 / L3). Confirmed failure mode: LIBRA cannot bootstrap structure that
starts beyond base search reach.

**6.4 Shuffled order (all levels interleaved), 3 seeds.** libra_c 0.97 / 0.58 / 0.38, macro 0.89 / 0.43 / 0.21,
rawmem_eq (oracle) 0.93 / 0.55 / 0.10, frozen 0.93 / 0.03 / 0.00. Order robustness is partial: retries let deep
tasks be solved later offline, but online deep-task accuracy halves vs the curriculum.

## 7. Accessibility and the guard

- With per-token prior mass, every stored unit taxes access to everything else. libra_c's L1 online accuracy fell
  on one seed (seed 4: 0.71 vs frozen 0.92) and at p_noise = 1.0 (0.82 vs 0.90).
- The **guard** (`libra_cg`, `macro_g`: half the budget under the learned prior, then half under the birth prior =
  program-level mixture, ≤ 1 bit penalty per program) restores base access: L1 libra_cg 0.96 (p 0.5), 0.87 (p 1.0),
  0.92 (flat); macro_g 0.95 / 0.88 / 0.89 (vs macro 0.86 / 0.51 / 0.33).
- **But it costs reach:** libra_cg L3 0.62 vs 0.78 (p 0.5) and L2 0.35 vs 0.51 (p 1.0), because deep tasks near the
  budget edge lose half their budget. No free lunch at fixed compute.
- Recommended fix (untested): a context-conditioned mixture, i.e. a recognition model that predicts *which* prior
  (birth / library / cache) to spend budget on, keeping the ≤ 2× worst-case bound by interleaving.
- Old abilities stay accessible: level-1 retention probes for concepts last seen > 40 tasks earlier needed a median
  of 40 (libra_c) / 12 (libra) primitive applications vs 729 for frozen, and were all solved. At this scale there is
  no measurable age effect (D5 needs much longer streams).

## 8. Verdict (discovery mode)

Supported (discovery), toy grid DSL, depth ≤ 3, 5 seeds:
1. MDL abstraction + reuse-weighted program cache makes capabilities compound at fixed per-decision compute:
   frozen 0.00 → libra_c 0.78 on depth-3 tasks; 0.93 on never-seen depth-3 compositions.
2. Against frozen + perfect raw memory, the learner wins clearly at equal compute and against realistic retrieval
   at any compute tested. Against *oracle* retrieval it is not better in solve rate, only ~15× cheaper per deep
   decision and better on novel compositions.
3. Immutable units give perfect retention *of what is stored* (retention L1/L2 1.00, L3 0.90), but accessibility
   forgetting through prior dilution is real (macro catastrophically; libra_c mildly).

Not supported / failed:
- Compounding when context absorbs the concept (p_noise = 1.0): stalls (L3 0.15).
- Bootstrapping without a curriculum: fails.
- The guard fixes accessibility only by giving up reach.
- Growth of the compute gap with depth: not tested (depth 3 only).
- Representation learning: not tested at all. The DSL is hand-given and matches the generator, which hugely favours
  program-library learners. Nothing here says LIBRA would discover perceptual features.

## 9. Run records (for LOG.jsonl import by the coordinator)

| run id | hypothesis | change | decision | reason |
|---|---|---|---|---|
| curriculum_p0.5_s{0-4}_B50000 (main) | H-I1-1 | libra_c vs frozen / oracle / sim raw memory | keep | L3 0.78 vs 0.00 frozen, 0.20 oracle-eq; 15× less compute than oracle-unbounded |
| curriculum_p1.0_s{0-4}_B50000 (main) | H-I1-3 | always-nuisance | iterate | abstraction stalls (absorption); needs e-graph anti-unification |
| ..._rawsim (rawsim) | H-I1-1 | non-oracle raw-memory baseline | keep | L3 0.12 at 506k median compute |
| flat_p0.5_s{0-2} (adv, guard) | H-I1-2 | no shared structure | keep (libra) / discard (macro) | libra ≈ frozen; macro −0.59 |
| nocurr_p0.5_s{0-2} (adv) | — | no curriculum | discard claim | nothing bootstraps |
| shuffled_p0.5_s{0-2} (adv) | H-I1-1 | order robustness | iterate | partial (L3 0.38) |
| curriculum_p*_s*, flat (guard) | H-I1-2 | program-level mixture guard | iterate | restores L1, costs L3 (0.62 vs 0.78) |
| dev runs in scratch/ (seed 0) | — | first libra_c with storage-proportional cache weight | discard | L1 0.62; see FAILED.md #2 |
