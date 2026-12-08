# R2-CAP on X2 (LACE) — capacity, persistent memory, active compute

Reviewer: R2-CAP (session 2; authored no proposal). Lens: capacity, persistent-memory and active-compute complexity,
storage walls, growth with experiences vs mechanisms. All numbers below tagged [EMP-ours] come from scripts in
`reviews/R2/checks/R2-CAP_on_X2_*.py` with their saved `.out`/`.json` (CPU 46 then 49, 1 thread). Status: complete (all checks
finished; per-seed data in the JSON files).

## 0. Version reviewed

`proposals/X2/PROPOSAL.md` (720 lines), `claims_X2.md`, `proto/` and `proto/results/` as committed in `3fcd2bf02`
(unchanged at HEAD `024c1cfd3`). X2's own code is imported read-only by every check (no copy, no edit).

## Verdict (capacity lens)

**Sound core, overstated growth law.** On its own world LACE is what X2 says: bitwise-exact additive statistics, an
active model proportional to mechanisms, and — at equal persistent budget — better than MLP + replay, RF ridge, kNN
and a hash map at every checkpoint (check 7, supports X2); stationary and recurring streams do not inflate contexts
(check 5, supports X2). But the headline "grows with mechanisms × cells, not with experience or tasks" is a property
of an 11-variable ternary toy whose 4,984-cell dictionary is fully visited in 30 tasks. The persistent object is the
candidate statistic plus the ledger plus the contexts, and (1) the candidate statistic is Θ(V^{k+1}) and grows with
experience on continuous / identifier schemas, at 20–70× the raw data after 3·10^5 samples and up to ≈ 1,000× early on
(checks 1–2); (2) exact promotion needs an
unbounded ledger and super-quadratic sleep compute, exceeding the bigger-dictionary alternative after 381 tasks
(check 3); (3) on never-recurring regimes the fork rule bounds contexts only by ceasing to learn new regimes (check 5);
(4) the additive hashed memory stores facts several times less efficiently than plain hash stores (check 4).

## 1. Central claims and guarantees, restated with their exact assumptions

| id | X2 statement | exact assumptions under which it holds | tag in X2 |
|---|---|---|---|
| T1 | additive state ⇒ order invariance, joint-training equivalence, shard merge; group ⇒ exact retraction | persistent state is a fold Σ_t s(z_t) over the data multiset; exact arithmetic (integer counts; predictions additionally need the same float library build because the predictor evaluates `gammaln`/`logsumexp`); fixed schema; **no history-dependent decision inside the fold** (this excludes the fork variant and the timing of promotions, §3 check 6) | THM-ours |
| T3 | lazy instantiation is exact | dictionary fixed and data-independent; a feature added later vanished on every past input (else backfill from a raw ledger is needed) | THM-ours |
| C-growth (§0, §2.4, C-X2-7) | LACE "grows with the number of mechanisms × cells, not with experience or tasks"; statistics "bounded by the dictionary, saturating once the reachable cells are visited" | (a) a low-cardinality schema with Σ_{S:\|S\|≤k} Π_{i∈S} card_i ≪ n (so the visited-cell set saturates); (b) the ledger is not counted or not kept (no promotion); (c) no forks except for genuine regimes; (d) "mechanisms × cells" refers to the *active* model only — the persistent candidate statistic is Θ(d_out·K·Σ_{r≤k} C(V,r)c^r) (X2 says O(V^k) in §2.4/F3) | EMP-ours on a ternary 11-variable toy |
| C-promo (H2, C-X2-9) | promotion with ledger backfill recovers order > k mechanisms exactly "at 1/6 of lace4's statistics" | ledger of all raw experience kept forever (O(n) persistent), sleeps re-read it (cumulative O(n²)); the "1/6" excludes the ledger | EMP-ours |
| P5 / C-X2-10 | contradiction forks after ≈ log(n_κ/α)/KL samples; novelty alone does not fork | expectation argument (not a high-probability bound); W = 10, α = 1; per-sample LLR ≈ KL | THM-ours heuristic + EMP-ours |
| E7 / C-X2-11 | hashed additive count memory loses information uniformly in time (order-invariant aliasing) and stores 1.6–2.6× more facts than an equal-size MLP | equal number of stored numbers; distinct random facts | EMP-ours |
| T6 | Fano: incompressible content needs ≥ n(1−h(ε)) bits | standard | THM-ours (standard) |

## 2. Strongest objections (capacity lens)

**O1 — "grows with mechanisms × cells, not with experience" is a property of the toy schema, not of LACE.**
The persistent object is the *candidate* statistic: counts for every visited cell of every group S with |S| ≤ k, for
every output and value (X2's own accounting, `lace.py:state_size`). It saturates only when every reachable cell has
been visited, i.e. when n ≫ Σ_S Π card. X2's world (11 ternary variables, 4,984 cells) saturates after 3,000 samples
(30 tasks) [EMP-ours, check 1]. Change only the schema and the claim fails [EMP-ours, check 1, n = 300k samples]:

| schema (order 3) | dictionary cells | stored numbers at n = 10k / 100k / 300k | ÷ raw data (n·(V+d_out)) at 300k | still growing at 300k? |
|---|---|---|---|---|
| X2 world (11 ternary) | 4,984 | 149,520 / 149,520 / 149,520 | 0.02 | no (saturated at 3k samples) |
| 11 vars of cardinality 10, K = 10 | 170,611 | 17.06 M / 17.06 M / 17.06 M | 2.7 (> raw data until ≈ 8,100 tasks) | no (saturated at ≈ 10k) |
| 8 continuous vars × 3 resolutions (4/16/64 bins), real outputs | 39.8 M | 168 M / 491 M / 667 M | 69 | yes (log-log slope 0.28) |
| same, groups never mixing resolutions of one variable | 33.4 M | 153 M / 475 M / 651 M | 68 | yes (slope 0.29) |
| X2 world + one Zipf entity-id variable (10^5 ids) | 52.9 M | 9.2 M / 57.9 M / 133 M | 20 | yes (slope ≈ 0.8) |

With continuous variables (which X2 §2.1 handles by multi-resolution quantisation) or any identifier-like variable, the
candidate statistic grows with experience and is 20–70× (at n = 3·10^5; 42–1,094× at n = 10^3) larger than simply
storing every raw sample (what a kNN or replay learner stores). The "active model ∝ mechanisms" statement remains true, but the active model is not the
persistent memory.

**O2 — the O(V^k) candidate cost is really Θ(V^{k+1}) in memory and per-sample compute, and the prototype's query
cost scales with all statistics.** Stored counts = d_out·K·Σ_{r≤3} C(V,r)·3^r; with d_out ∝ V this is Θ(V^4) for k = 3.
X2's own growth table (20,808 / 149,520 / 557,592 for d = 6 / 10 / 14) has log-log slope 3.88, not "~d³" (C-X2-7).
Measured on X2's LACE class (check 2): counts ∝ V^4.1 (V = 21–41); per-task update CPU ∝ V^4.8, `scores()` ∝ V^4.5
and the first single-sample query after an update ∝ V^4.9 (3.7 s at V = 41, because `scores()` recomputes the
evidence over all statistics; X2's rule 2 says the evidence is updated incrementally, which the prototype does not
do). Closed-form projection: V = 100 → 1.31·10^9 counts = 10.5 GB int64 (5.2 GB int32) with 1.65·10^7 counter
increments per sample, while the active model is 8,019 numbers; V = 300 → 866 GB; V = 1,000 → 108 TB. LACE has its own
storage wall, analogous to DIRECTIVE §19's 8d²: the same 10.5 GB would hold a dense float64 covariance of d ≈ 36k.
Every sample touches every candidate group, so "active compute" is O(G·d_out), not O(mechanisms).

**O3 — ledger-backfilled promotion is history-proportional in memory and super-linear in compute; bounded growth and
exact promotion are mutually exclusive as specified.** X2's PromotingLACE on X2's A2 world, run to 3,000 tasks (check 3):

| tasks | statistics (ints) | ledger (ints) | total ÷ lace4 (951,420, constant) | backfill sample-reads | sleep CPU | fast-path CPU | held-out |
|---|---|---|---|---|---|---|---|
| 100 | 151,950 | 210,000 | 0.38 | 7.4 M | 0.4 s | 0.6 s | 1.000 |
| 500 | 151,950 | 1,050,000 | 1.26 | 177 M | 5.4 s | 2.3 s | 1.000 |
| 1,000 | 151,950 | 2,100,000 | 2.37 | 704 M | 22.5 s | 4.6 s | 1.000 |
| 2,000 | 151,950 | 4,200,000 | 4.57 | 2.81 G | 123 s | 8.6 s | 1.000 |
| 3,000 | 151,950 | 6,300,000 | 6.78 | 6.31 G | 357 s | 13.7 s | 1.000 |

The "1/6 of lace4's statistics" (§6.2) excludes the ledger; with it, lace_p is larger than the order-4 dictionary after
381 tasks and 6.8× larger at 3,000. Sleep CPU grows faster than quadratically (exponent ≈ 2.5 between 1k and 3k tasks:
the per-sleep pass re-reads the full ledger for ≈ 70 candidate groups — 7 per output — every 5 tasks forever, even when
nothing is promoted). Extrapolated to 10,000 tasks: ledger 21 M ints (22× lace4), ≥ 70 G sample-reads and ≥ 6,400 s of
sleep CPU vs ≈ 46 s of fast path (≥ 140×) [EMP-ours extrapolation, lower bound because growth is super-quadratic].
The correctness side holds (honestly reported): held-out stays 1.000, 10 promotions, no spurious promotion over
3,000 tasks. Dropping the ledger (X2 §2.4) restores bounded growth but forfeits the exactness of every later
promotion. In DIRECTIVE §20 terms LACE with promotion is mode B (transactional consolidation with a historical
archive), not mode A or C; it must not be described as bounded.

**O4 — the additive hashed memory of Exp C stores facts less efficiently than plain hash maps (DIRECTIVE §19), and
order invariance is not specific to additive counts.** Check 4, budget 40,960 stored numbers, 3 seeds (X2's HashMem
reproduces its 0.476 exactly):

| facts | hashmem (X2) | dict (key, label) | bottom-m exact store | 1-label-per-slot min-hash table |
|---|---|---|---|---|
| 2,500 | 0.774 | 1.000 | 1.000 | 0.973 |
| 10,000 | 0.476 | 1.000 | 1.000 | 0.900 |
| 20,000 | 0.353 | 1.000 | 1.000 | 0.812 |
| 40,000 | 0.275 | 0.560 (order-dependent) | 0.561 | 0.674 |
| 80,000 | 0.222 | 0.331 (order-dependent) | 0.331 | 0.495 |

Bits of label information recalled per stored number: hashmem 0.11–0.18 at every load, dict/bottom-m up to 1.62,
min-hash table up to 1.41. The bottom-m store (keep the m facts with smallest key hash) and the min-hash label table
are order-invariant, mergeable (min/union-truncate are commutative, associative and idempotent) and time-symmetric,
exactly like hashmem — so "symmetric aliasing" is obtainable at 2–5× the recall per stored number. Fair caveat: count
vectors aggregate repeated noisy observations of the same key (majority vote), which a min-hash label table does not;
Exp C has no repeats, so this advantage is not exercised.

**O5 — contexts: bounded where regimes recur, but in a stream of new regimes the fork rule stops forking and
plasticity collapses; each context is a full copy of the output's candidate statistic.** X2's ForkLACE, d = 6,
1,000 tasks × 100 samples, observe-only, seed 0 (check 5):

| stream (1,000 tasks) | shifts | contexts per output at end | blocks in non-dominant contexts | current-regime accuracy at end (affected / unaffected) |
|---|---|---|---|---|
| stationary (no change) | 0 | [1, 2, 1, 1, 1, 1] | 2 of 10,000 on one output | 1.000 / 1.000 |
| recurring A/B every 10 tasks | 99 | [3, 2, 1, 1, 1, 1] (stable from task ≤ 50) | ≈ 5,000 (= regime B, correct) | 1.000 / 1.000 |
| fresh regime every 10 tasks, never recurring | 99 | **[7, 7, 1, 1, 1, 1], reached by task 100, never grows again** | 5,424 / 7,391 | **0.437** / 1.000 |

The first two rows **support** X2: novelty without contradiction did not fork (1 spurious context in 10,000 blocks), and
99 alternations between two regimes cost one extra context (+1 spurious), not 99. The third row is a counterexample to
the intended behaviour: after ≈ 6 regimes the existing contexts hold mixtures of several regimes, predict every new
regime about as well as an empty model, and the CRP prior (n_κ/α) then always prefers an existing context; every later
regime is averaged into old contexts, and after 1,000 samples of the current regime the affected outputs are at 0.437
(chance 0.33). The context count is bounded, but by losing plasticity, not by recognising mechanisms.
Follow-up (`R2-CAP_on_X2_fork_fresh_eval.py`, seeds 1 and 2, accuracy on 300 fresh samples of the current regime at the
end of regime r) [EMP-ours]:

| learner | r = 1 | 2 | 3 | 5 | 8 | 10 | 20 | 50 | 100 | contexts (affected outputs) at r = 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| fork, seed 1 | 0.937 | 0.940 | 0.850 | 0.762 | 0.753 | 0.570 | 0.530 | 0.587 | 0.625 | 7, 4 (frozen from r = 8) |
| fork, seed 2 | 0.868 | 1.000 | 0.938 | 0.820 | 0.590 | 0.538 | 0.708 | 0.612 | 0.367 | 7, 8 (frozen from r = 20) |
| decay (X2's own baseline, γ = 0.95/block), seed 1 | 0.937 | 0.940 | 0.832 | 1.000 | 1.000 | 0.948 | 1.000 | 1.000 | 1.000 | 1, 1 |

The fork learner's plasticity on new regimes decays as contexts accumulate (0.94 → 0.37–0.63 at regime 100, seeds 0–2) while the plain
decaying learner stays at 0.95–1.00; unaffected outputs stay at 1.000 throughout (locality holds).
Memory and compute per context: each context is a dense N_features × K float64 table over **all** candidate groups
of that output (27.7 kB at d = 6; at V = 100, k = 3, ternary: 4.4 M features × 3 × 8 B = 106 MB per context per
output), never merged or pruned (merging is listed as a model-selection problem, F5c); every block decision evaluates
every context of every output (commit cost 5 ms/block with 1–2 contexts vs 9–15 ms/block with 7, wall time on a shared
core). R2-CAUSAL's §3.1–3.3 give the change-detection side (partial changes averaged, noise bursts fork).

**O6 — Exp A baselines had unequal persistent budgets; equalising them does not change X2's ranking (supports X2).**
X2 compared LACE (149,520 ints) with RF ridge (17.0 M), dictionary ridge (25.0 M), joint MLP (292 k with data), replay
(103 k), kNN (210 k). Check 7 gives every baseline LACE's own budget (≈ 150 k numbers) on X2's Exp A data
(same generator and seeds), mean of 3 seeds [EMP-ours]:

| learner (≈ 150 k numbers) | held-out @5 / @10 / @100 tasks | final seen | worst seen | forgetting mean / max (pp) |
|---|---|---|---|---|
| LACE (rerun) | 0.889 / 0.981 / 1.000 | 1.000 | 1.000 | 0.00 / 0.00 |
| MLP + reservoir replay, buffer 3,205 (vs X2's 1,000) | 0.707 / 0.834 / 0.965 | 0.968 | 0.953 | 0.32 / 2.20 |
| exact RF ridge, D = 357 | 0.671 / 0.742 / 0.877 | 0.891 | 0.833 | 0.06 / 2.02 |
| kNN (k = 7) over a 7,120-sample reservoir | 0.624 / 0.683 / 0.857 | 0.874 | 0.831 | 0.06 / 1.53 |
| plain hash map on the full input (memoriser; 389 k numbers, budget not binding) | 0.308 / 0.333 / 0.386 | 0.418 | 0.312 | 0.05 / 2.17 |

LACE beats every equal-budget baseline at every checkpoint on this world; the memoriser's 0.39 confirms Exp A measures
generalisation, not recall (94.7% unseen joints). The objection therefore reduces to O7 (the world is LACE's own
family) — the equal-budget comparison has to be repeated on worlds X2 did not design (§4).

**O7 — the toy is maximally favourable to count tables and to saturation.** Ternary inputs, V = 11, uniform sampling
inside 2-of-3 value subsets, independent variables, 10% symmetric label noise, mechanisms exactly order ≤ 3 (A) or one
order above (A2): every cell of every group is visited within 30 tasks, so the candidate statistic is constant from then
on and "no growth with tasks" is automatic. None of the schemas in O1 (continuous, high cardinality, identifiers) or a
V ≥ 30 world was run; X2 acknowledges this (§6.5) but the thesis paragraph (§0) states the growth law unconditionally.

**O8 — exactness scope.** Integer counts make the fold bitwise exact; the prediction path (log-gamma, logsumexp,
softmax over groups) is float and reproducible only on the same build. The fork variant accumulates float evidence
increments (`S[j][c] += d`) and assigns blocks by a sequential MAP decision, so T1 does not apply to it (check 6).

## 3. Counterexamples and executable checks

| # | guarantee / claim attacked | script (`reviews/R2/checks/`) | outcome |
|---|---|---|---|
| 1 | growth with mechanisms × cells, not experience (§0, §2.4, C-X2-7) | `R2-CAP_on_X2_growth_vs_experience.py` (.out/.json, 230 s) | **counterexample**: grows with n and exceeds the raw data (20–70× at n = 3·10^5, up to ≈ 1,000× early) for continuous / identifier schemas, 2.7× for cardinality 10; **supports** X2 on its own world (saturates at 3k samples) |
| 2 | "~d³" candidate growth, O(#groups) inference | `R2-CAP_on_X2_candidate_scaling.py` (.out/.json) | counts ∝ V^4.1; prototype update/query CPU ∝ V^4.5–4.9; V = 100 → 10.5 GB int64 |
| 3 | promotion "at 1/6 of lace4's statistics", cost | `R2-CAP_on_X2_ledger_promotion_scaling.py` T = 1,000 and 3,000 (.out/.json) | ledger exceeds lace4 after 381 tasks; 6.8× at 3k; sleep CPU 26× fast path at 3k, super-quadratic; correctness **supported** (held-out 1.000, no spurious promotion) |
| 4 | hashed additive memory as a fact store (E7, C-X2-11) | `R2-CAP_on_X2_hashmap_budget.py` (.out/.json) | time-symmetry **reproduced**; efficiency **counterexample**: dominated at every load by plain / order-invariant hash stores |
| 5 | forks only for genuine regimes; contexts ∝ regimes; novelty does not fork (P5, F5, E6) | `R2-CAP_on_X2_fork_growth.py` stationary / recurring / fresh, T = 1,000 (.out/.json); follow-up `R2-CAP_on_X2_fork_fresh_eval.py` | **supports** X2 for stationary (1 spurious context / 10^4 blocks) and recurring streams (99 alternations → 1 extra context); **counterexample** for never-recurring regimes: contexts freeze at 4–8, current-regime accuracy at regime 100 0.37–0.63 (3 seeds) vs 1.00 for X2's decay baseline (seed 1) (plasticity loss) |
| 6 | T1 (order invariance) extends to the fork variant | `R2-CAP_on_X2_fork_order.py` (.log/.json) | **counterexample** in 3/3 seeds: forward vs reversed block order gives different context partitions (spurious single-block contexts move); plain LACE bitwise identical (control). Independent confirmation of R2-CAUSAL §3.6 |
| 7 | Exp A at LACE's own budget (hash map, kNN, RF ridge, MLP + replay) | `R2-CAP_on_X2_equal_budget_baselines.py` (.out/.json) | **supports** X2: LACE ahead of every equal-budget baseline at every checkpoint on X2's world |

## 4. Decisive experiment (pre-registrable)

**"Schema-scaled, everything-counted" test (E-CAP-X2).** One generator, designed by a non-X2 team (BENCH), with
factored mechanisms over V ∈ {11, 31, 101} input variables of mixed type: ternary, cardinality 10, continuous (LACE
quantises at 3 fixed resolutions; others see the raw value), and one Zipf entity identifier; 80% of mechanisms of
order ≤ 3, 20% of order 4 (out of LACE's dictionary); 1,000 tasks × 100 samples; every 50 tasks 10% of mechanisms
switch, half of the switches recur later; no task ids, no boundaries.
Learners, each at three **total persistent budgets** B ∈ {1 MB, 10 MB, 100 MB} counting *everything* (statistics,
ledger, contexts, replay buffers, parameters + optimiser state, hash tables): LACE with hashed candidate statistics
(count-min) to meet B; lace_p with its ledger counted (ledger truncated to meet B, i.e. promotion with partial
backfill); RF ridge (D chosen to meet B); dictionary ridge; MLP + reservoir replay; kNN reservoir; plain hash map; the
other five proposals' prototypes at the same B.
Primary endpoints (registered): held-out accuracy on unseen combinations at t = 10 / 100 / 1,000; worst-task and
95th-percentile forgetting (DIRECTIVE §11 C); recurring-regime accuracy in the first 50 samples after return;
persistent bytes and CPU per sample at t = 100 and t = 1,000.
**LACE passes** iff at every B and V: held-out accuracy ≥ best baseline − 1 pp at t = 100 and t = 1,000; worst-task
forgetting ≤ 2 pp; persistent bytes(t = 1,000) ≤ 1.1 × bytes(t = 100) *including* ledger and contexts; CPU per sample
at V = 101 ≤ 10 ms on one core. **LACE fails** if any of these is violated at the largest V, or if an equal-budget
baseline matches it within 1 pp at t = 10 (then its advantage is not sample efficiency but the toy). The strongest
simple baselines (analytic RF ridge, MLP + reservoir replay) are required to be tuned on a separate seed with the same
budget of tuning runs as LACE.

## 5. What is genuinely complementary / worth adopting

(I authored no proposal; this is what the lab synthesis should take from X2.)
- **The integer-exact additive substrate** (ledger + commutative fold, exact retraction, shard merge, bitwise restart),
  for every component whose partition and dictionary are fixed [EMP-ours X2 check_exact; reconfirmed by R2-CAUSAL].
- **T3 as the criterion for exact growth**: a feature may be added without backfill iff it vanished on all past inputs;
  every other schema change needs a backfill source (ledger or retained statistics) — this is the precise price of
  representation change and should be a lab-wide accounting rule.
- **The separation "active model vs candidate statistics vs archive"**, reported as three numbers for every learner.
  X2 introduced it; this review shows the three can differ by 10^2–10^5.
- **Promotion as a DIRECTIVE §20 mode-B transaction** (propose from statistics, backfill, verify, commit), with its cost
  measured per transaction, not amortised away.
- **Replace the raw-ledger backfill by targeted sufficient statistics where possible**: for the greedy move
  "MAP group + one variable" it suffices to keep, per output, the order-(|MAP|+1) count tables of the V − |MAP|
  candidates, updated by addition (memory d_out·V·c^{k+1}·K, bounded and history-independent, O(V) work per sample);
  the ledger is then needed only for moves outside that set (derived variables, new encoders).
- **Bounded candidate statistics with an explicit error budget** (count-min sketches on unpromoted groups, as X2 F3
  proposes), with the evidence error propagated into the structure posterior and measured.

## 6. DIRECTIVE Part 5 §10: the 17 questions

1. **What exactly is preserved?** The multiset of evidence: integer counts for every visited (group, cell, output,
   value), bitwise, under any order, sharding, restart or retraction [THM-ours X2 T1; EMP-ours X2 E1]. Not preserved:
   any prediction — every output is re-derived from the joint posterior, which can move (A2: 13.7 pp worst-task
   forgetting under misspecification while the counts are exact).
2. **What is allowed to change?** Counts (by addition only), the structure posterior over groups (retroactively, from
   counts), context assignment of future blocks, the promoted-group set, and (with promotion) the ledger.
3. **Mathematical guarantees.** T1 for the fixed-partition core with integer counts; T3 (lazy instantiation) for a
   fixed dictionary; T4 (evidence = prequential log-loss, any order); Fano bound. All are about *statistics*, not about
   per-task behaviour.
4. **Numerical approximations.** The predictor (log-gamma, logsumexp, top-8 BMA truncation, softmax) is float; the fork
   variant's evidence `S` is a float running sum and its block assignment a greedy sequential MAP (P5 is a heuristic
   expectation argument). Bitwise reproducibility of predictions holds on one build.
5. **Privileged routing?** No task ids or boundaries. But the schema (which variables exist, their cardinalities and
   quantisation, the order k) is supplied by the designer, and Exp A/B worlds are generated in exactly LACE's family.
6. **Unseen examples.** Generalises to joint configurations whose mechanism cells were visited (94.7% unseen joints in
   Exp A); unvisited cells fall back to the prior / lower-order groups (F6); no extrapolation for continuous variables
   beyond visited bins (F4).
7. **Contradictory evidence.** Without forks: averaged into the same counts (static fails on B). With forks: a new
   context; R2-CAUSAL shows partial changes are averaged and noise creates spurious forks.
8. **Mechanism changes and returns.** Fork recalls exact recurrences (X2 E6; reconfirmed here on 99 alternations over
   1,000 tasks: 3/2 contexts, accuracy 1.000); every fork costs a full copy of that output's candidate statistic, and on
   never-recurring changes the fork rule stops opening contexts after ≈ 6–8 regimes and the new regimes are averaged
   (current-regime accuracy at regime 100: 0.37–0.63 over 3 seeds vs 1.00 for decay; O5).
9. **Representations saturate.** The dictionary never "fills" (counts add), but capacity of a *bounded* (hashed)
   version is aliasing, time-symmetric (E7, reproduced) and ≥ 5× less efficient per stored number than plain hash
   stores (O4). Order > k mechanisms are unrepresentable until promoted (A2).
10. **Noisy observations.** Counts average noise correctly (Dirichlet); 10% symmetric noise is handled; R2-CAUSAL
    finds noise bursts create spurious contexts. Stationary noise at 10% produced only 1 spurious context in 1,000
    tasks here (check 5).
11. **1,000–10,000 task shifts.** Core statistics: constant after saturation on low-cardinality schemas, growing as
    n^0.3–0.8 and 20–70× the raw data (at n = 3·10^5) on continuous / identifier schemas (O1). Ledger: 2,100 ints per task (21 M at
    10k). Promotion: cumulative sleep CPU super-quadratic, ≥ 140× the fast path at 10k tasks (O3). Contexts: bounded
    by the number of recurring regimes (good), but on streams of new regimes bounded at ≈ 7 per output by losing
    plasticity (O5).
12. **Shared representations must change.** Only by adding groups / derived variables with ledger backfill (exact,
    history-proportional) or without it (inexact). The dictionary itself never changes; a gradient-trained encoder
    release is a new set of variables plus a full backfill.
13. **Persistent memory complexity.** Θ(d_out·K·Σ_{r≤k} min(C(V,r)c^r, ·visited)) for candidate statistics
    (= Θ(V^{k+1}c^kK) after saturation; ∝ V^4.1 measured) + O(n(V + d_out)) ledger + (#contexts per output) ×
    candidate statistic per output + promoted tables. Not "mechanisms × cells".
14. **Active computation.** Per sample: O(G·d_out) increments, G = C(V, ≤k) (1.65·10^7 at V = 100); per query: O(G)
    cell indices + top-8 look-ups, plus in the prototype a full evidence recomputation after each update (3.7 s per
    query at V = 41); per sleep: O(n × #candidates); per fork decision: O(#contexts × touched cells).
15. **Outperform simple replay?** On X2's toy, yes in sample efficiency of compositional transfer (t = 5: 0.889 vs
    0.707 replay) and in forgetting, also at LACE's own budget (check 7: 0.981 vs 0.834 at t = 10). In A2 (misspecified) no:
    0.669 vs 0.890.
16. **Novel combinations?** Yes, for combinations of seen cells of order-≤k mechanisms; not for synergistic /
    derived-variable mechanisms (R2-CAUSAL parity: 0.335).
17. **Truly learns neural parameters?** No. It learns conjugate count tables over a fixed, data-independent
    conjunctive dictionary and a posterior over parent sets; no gradient-trained weights are in the retention path
    (by design, D-X2-1).

## 7. Proposed KB entries (format kb/SCHEMA.md; also collected in `reviews/R2/R2-CAP_KB_ENTRIES.md`)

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
