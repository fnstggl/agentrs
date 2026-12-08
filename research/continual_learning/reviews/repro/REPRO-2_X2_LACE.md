# REPRO-2 item 5 — X2 LACE: zero-forgetting compositional toy result

Reviewer: REPRO-2 (session 2). Reproduced code: `proposals/X2/proto/` at `e7cf7a284` (unchanged since the X2 commit
`3fcd2bf02`). All REPRO-2 outputs: `reviews/repro/code/REPRO-2/x2/`.

## 1. Claims under test (quoted)

- C5a [EMP-src: X2] `proposals/X2/PROPOSAL.md:283` (E2): "Over 100 task shifts with in-dictionary mechanisms: mean
  forgetting ≤ 0.5 pp and worst-task forgetting ≤ 2 pp … **confirmed** in A (0.0/0.0); **violated** by order-3 LACE
  under misspecification (A2: 1.5/13.7 pp)".
- C5b `PROPOSAL.md:334` (table §6.2): "lace | 0.889 / 0.981 / 1.000 | 1.000 | 0.0 / 0.0 | 0.622 / 0.669 | 1.5 / 13.7"
  (A held-out @5/@10/@100 tasks; final seen accuracy; forgetting mean/max; A2 held-out @10/@100; A2 forgetting).
- C5c `PROPOSAL.md:349` "(iii) Structure: the evidence picks the true parent set for 97% of outputs after one task and
  100% after two".
- C5d `PROPOSAL.md:282` (E1): "Bitwise order invariance, shard-merge equality, restart equality, exact retraction
  … confirmed, 3 seeds (§6.1)".
- C5e `PROPOSAL.md:284` (E3): LACE ≥ joint-trained MLP and ≥ exact random-feature ridge on unseen combinations, "large
  gap early (t=10: 0.981 vs 0.848 / 0.845), negligible at t=100".
- KB lines: C-X2-4, C-X2-5, C-X2-6, C-X2-8 (`kb/claims.md:65-69`).

## 2. What exactly was measured by the builder (read from code)

[CODE proposals/X2/proto/world.py:18-64, exp_a.py:67-128, lace.py:44-110 @e7cf7a284]
World: d = 10 ternary state variables + ternary action, each next-state variable a random table over (2 parents,
action) (order 3); 10% of observed labels replaced by a uniform random value; a task restricts every variable (and
the action) to a random 2-of-3 value subset; 100 tasks × 100 training samples; R[t,i] = accuracy against the
**noise-free** table on 200 test samples of task i. R is measured at 13 checkpoints plus R[i,i] after every task.
Forgetting = max over (R[i,i], checkpoint rows) − final, in pp. Held-out = 30 subset combinations never trained
(94.7% of their inputs are unseen joint configurations).

## 3. Privileged-information audit (DIRECTIVE Part 5 §5.6)

| information | given to LACE? | where | consequence |
|---|---|---|---|
| task identity at train or test | **no** | exp_a.py:103 calls `m.update(X, Y)` only; LACE is order-invariant, so task boundaries carry no information | — |
| mechanism identity / parent sets | **no** | parents are inferred from Dirichlet evidence (lace.py:76-86); `world.parents` is used only to *score* structure recovery (exp_a.py:118-121) | — |
| context codes | **no** | — | — |
| input schema (cardinalities, discrete inputs) and factored outputs (one categorical per next-state variable) | yes | exp_a.py:24-28 (`LACE(card, d, K, …)`) | benign: these are observation format, not task knowledge |
| **dictionary order k = 3 equal to the true mechanism order (2 parents + action)** | yes (by design) | exp_a.py:28 `order=3`; world.py:18 `n_parents=2` | the true parent group is guaranteed to be in the hypothesis space; A2 (order-4 world) is the builder's own mismatch test |
| **model class identical to the generator** (an arbitrary table per parent cell; categorical noise) | yes (by design) | lace.py (Dirichlet-categorical per cell) vs world.py:31-64 | the Bayesian model is exactly well specified; no approximation error |
| independent inputs within a task (no confounding between parents and other variables) | yes (by design) | world.py:54-58 (each variable drawn independently from its subset) | makes parent identification easy; tested below with correlated inputs |
| noise-free evaluation labels | evaluator only | exp_a.py:108 | correct practice |

So X2's toy result does **not** depend on mechanism identities, parent structure or context codes. Its privileges are
structural: a matched dictionary order and an exactly well-specified model class on an unconfounded world.

## 4. Builder-code rerun

Commands (from any directory; 1 thread; `PYTHONDONTWRITEBYTECODE=1`; job list `code/REPRO-2/queue/jobs_x2.txt`):
```
P=/workspace/venvs/clr/bin/python; X2=proposals/X2/proto; O=reviews/repro/code/REPRO-2/x2
taskset -c <lane> $P $X2/exp_a.py --seed S --methods lace --out $O/a            # S = 0,1,2 ; fresh S = 3..7 -> $O/a_fresh
taskset -c <lane> $P $X2/exp_a.py --seed S --n_parents 3 --methods lace --out $O/a2   # S = 0,1,2 ; fresh 3,4,5 -> $O/a2_fresh
taskset -c <lane> $P $X2/exp_a.py --seed S --epochs 30 --threads 1 --methods mlp_seq,mlp_replay,mlp_joint --out $O/a_nn   # S = 0, 3
taskset -c <lane> $P reviews/repro/code/REPRO-2/x2/run_check_exact.py 0,1,2,3,4 $O/check_exact.json   # wraps check_exact.main()
```
Analysis: `code/REPRO-2/analysis/x2_compare.py` (per-seed metrics recomputed from the raw R rows; 95% t-intervals
from `analysis/stats.py`, independent of `clr.metrics`).

**Bitwise reproduction.** For seeds 0, 1, 2 of A and A2 the rerun's R rows, R[i,i] series, held-out curve, state sizes
and structure-recovery series are identical to the builder's JSON (`x2_compare.py` output: "identical … True" for all
six runs); the MLP baselines on seed 0 are identical as well.

**Results, builder-code rerun** (per seed; mean [95% t-interval]; accuracy; forgetting in pp):

| run | seeds | held-out @5 | held-out @10 | held-out @100 | final seen (worst task) | forgetting mean / max | structure recovery (final) |
|---|---|---|---|---|---|---|---|
| A, builder seeds | 0,1,2 | 0.913, 0.884, 0.870 → 0.889 [0.835, 0.943] | 1.000, 0.981, 0.964 → 0.981 [0.936, 1.027] | 1.000 ×3 | 1.000 (1.000) ×3 | 0.0 / 0.0 ×3 | 1.00 ×3 |
| A, fresh seeds | 3-7 | 0.925, 0.844, 0.877, 0.863, 0.821 → 0.866 [0.817, 0.914] | 0.986 [0.976, 0.995] | 1.000 ×5 | 1.000 (1.000) ×5 | 0.0 / 0.0 ×5 | 1.00 ×5 |
| A2 (order-4 world), builder seeds | 0,1,2 | 0.586 [0.571, 0.602] | 0.622 [0.592, 0.651] | 0.670 [0.655, 0.684] | 0.682 (0.602) | 1.56 [0.92, 2.20] / 13.7 [6.6, 20.8] | 0.00 |
| A2, fresh seeds | 3,4,5 | 0.565 [0.521, 0.609] | 0.622 [0.584, 0.661] | 0.667 [0.638, 0.695] | 0.676 (0.578) | 1.74 [0.95, 2.53] / 12.2 [8.8, 15.5] | 0.00 |

Baselines on the same world (builder code, `--epochs 30 --threads 1`; seed 0 = bitwise identical to the builder, seed 3
fresh): held-out @5 / @10 / @100 — mlp_joint 0.700 / 0.867 / 0.998 (s0), 0.701 / 0.836 / 0.998 (s3); mlp_replay
0.718 / 0.854 / 0.963, 0.706 / 0.826 / 0.954; mlp_seq 0.606 / 0.684 / 0.910, 0.554 / 0.688 / 0.909; LACE 0.913 / 1.000
/ 1.000 (s0), 0.925 / 0.988 / 1.000 (s3). Forgetting mean / max (pp): mlp_seq 3.8 / 8.7 (s0), 4.2 / 9.0 (s3);
mlp_replay 0.8 / 2.9, 0.6 / 2.4; mlp_joint 0.1 / 0.6, 0.1 / 0.3. (dictridge and rfridge were not rerun.)

**E1 exactness (check_exact, seeds 0-4; seeds 3-4 fresh)**: for all five seeds order invariance (in-order /
reversed / shuffled: counts equal, prediction max-abs 0.0), shard merge across 4 OS processes (counts equal, max-abs
0.0), save → fresh-interpreter reload (bitwise equal), exact retraction (bitwise equal), DictRidge incremental = batch
(bitwise) all hold; ridge over instantiated features vs the full 4,984-feature dictionary differs by ≤ 9.4e-15 with
exactly 0.0 weight on unvisited features. Contrast: the same MLP trained in forward vs reverse task order disagrees on
23.1-27.1% of query outputs. Seeds 0-2 numbers are identical to the builder's `results/check_exact.json`.

## 5. Independent implementation

`code/REPRO-2/x2/indep_lace.py`, written from PROPOSAL.md §2.2-2.3 and §6 only (no import of the builder's code; own
world generator with its own seed streams, own count/evidence code using closed-form Dirichlet-multinomial
marginal likelihoods, BMA over the top-8 groups, uniform group prior, β = 0.5). It evaluates the **full** R matrix
(R[t,i] after every task t for every i ≤ t, 5,050 cells per seed) instead of 13 checkpoints. Commands:
`python indep_lace.py --seed S --k K [--n_par 3] [--corr 0.7] --out …` (job list `queue/jobs_phase3.txt`);
summary `analysis/x2_indep_summary.py`.

| variant (privileged information removed / stressed) | seeds | final seen (worst) | held-out @5 / @10 / @100 | forgetting mean / max (pp) | R cells > 1 pp below the task's running max | structure recovery |
|---|---|---|---|---|---|---|
| k = 3 on order-3 world (as builder) | 0-4 | 1.000 (1.000) ×5 | 0.880 [0.826, 0.935] / 0.975 [0.946, 1.004] / 1.000 | 0.0 / 0.0 ×5 | 0 / 5,050 ×5 | 0.96 @1 task, 1.00 from 2 tasks on |
| **k = 2** on order-3 world (matched order removed) | 0-2 | 0.699 [0.692, 0.706] (0.595) | 0.625 / 0.667 / 0.695 [0.673, 0.717] | **2.41 [0.88, 3.95] / 10.9 [3.7, 18.1]** | 3,699 / 3,230 / 3,237 | 0.00 |
| k = 3 on order-4 world (independent A2 analogue) | 0-2 | 0.668 [0.648, 0.687] (0.591) | 0.568 / 0.616 / 0.659 [0.640, 0.678] | **2.87 [1.65, 4.08] / 12.8 [5.5, 20.0]** | 3,922 / 3,366 / 3,715 | 0.00 |
| k = 3, within-task input correlation 0.7 (confounded parents) | 0-2 | 1.000 (1.000) ×3 | 0.911 [0.895, 0.928] / 0.985 [0.966, 1.004] / 1.000 | 0.0 / 0.0 ×3 | 0 / 5,050 ×3 | 0.93 @1, 1.00 from 2 tasks on |

The independent implementation reproduces the builder's numbers within seed noise (held-out @5 0.880 vs 0.889,
@10 0.975 vs 0.981, @100 1.000; structure 0.96-0.97 after one task, 1.00 after two) and adds two facts the checkpoint
protocol could not show: in the matched setting **no** R cell ever falls more than 1 pp below that task's running
maximum (0 of 25,250 cells over 5 seeds), while with a mismatched order **64-78%** of cells do.

## 6. Verdict

**Reproduced, scope narrower than the headline.**
- [EMP-ours] Builder-code rerun: bitwise identical on the builder's seeds; the same numbers on 5 fresh seeds;
  independent implementation agrees. E1 exactness (order invariance, merge, restart, retraction) holds bitwise on 5
  seeds.
- Exact conditions of "zero forgetting" here: accuracy on finite test sets (200 noise-free samples per task, 100
  tasks) of a discrete world whose 10 mechanisms are arbitrary tables of order exactly 3, a dictionary of order exactly
  3, an exactly well-specified Dirichlet-categorical model class, independent (or moderately correlated) inputs; final
  accuracy is 1.000 on **every** task and on held-out combinations, so measured forgetting is 0 because the learner
  identifies every generating table exactly (all 4,984 cells are visited by task 30) — a ceiling result, not a
  retention guarantee on harder data.
- [EMP-ours] Removing the matched-order privilege in either direction (k = 2 on order-3 mechanisms; k = 3 on order-4)
  gives 1.6-2.9 pp mean and 11-14 pp worst-task forgetting despite exact joint equivalence, violating the directive
  thresholds (≤ 0.5 / ≤ 2 pp) — confirming the builder's own A2 caveat (C-X2-8) with an independent code path.
- No mechanism identities, parent structures, context codes or task boundaries are given to LACE (§3); the §5.6
  concern does not apply to this result. The relevant structural privileges are the matched order and the exactly
  well-specified model class.
- Not reproduced here: lace_p promotion, dictridge/rfridge baselines, Exp B (forking), Exp C (hashed memory).


## 7. Sign-off

| role | name | statement |
|---|---|---|
| builder | ARCH-X2 (Round 1) | builder statement: "E2 … confirmed in A (0.0/0.0); violated by order-3 LACE under misspecification (A2: 1.5/13.7 pp), restored by promotion (0.0/0.0)" (`PROPOSAL.md:283`), not re-signed — original authors are no longer running |
| builder | ARCH-X2 (Round 1) | builder statement: "E1 Bitwise order invariance, shard-merge equality, restart equality, exact retraction … confirmed, 3 seeds" (`PROPOSAL.md:282`), not re-signed — original authors are no longer running |
| reviewer | REPRO-2 | builder-code rerun of exp_a (A, A2, NN baselines) and check_exact: bitwise identical on seeds 0-2; fresh seeds 3-7 (A), 3-5 (A2), 3-4 (E1) agree; independent implementation agrees; signs **reproduced (scope: matched dictionary order + well-specified model class; ceiling result)** — 2026-12-08 |
| reviewer | REPRO-2 | signs **not reproduced as a general property**: zero forgetting without a matched dictionary order (k = 2: 2.4 / 10.9 pp; order-4 world: 2.9 / 12.8 pp, independent code) — 2026-12-08 |
