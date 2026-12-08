# REPRO-2 item 7 — factored causal-world generalisation, world-model vs model-free, OA reproduction

Reviewer: REPRO-2 (session 2). Reproduced code: `results/worlds/run_worlds.py`, `src/clr/worlds.py`,
`src/clr/planning.py` at `e7cf7a284` (unchanged since the IMPL-W commit `580d25bac`). REPRO-2 outputs:
`reviews/repro/code/REPRO-2/worlds/` (`out/` mirrors the builder's `results/worlds/` layout).

## 1. Claims under test (quoted)

- C7a `results/worlds/REPORT.md:37-39` / C-IMPLW-3: "Held-out variants (new combinations of known mechanisms):
  monolithic models fail (ridge −0.19, Losse −0.96, MLP replay 0.43); a factored per-variable mechanism library routed
  by observed code reaches 0.854 with forgetting 0.000 (caveat: it is told which inputs are each variable's code)."
- C7b `REPORT.md:40` / C-IMPLW-4: "Growth: library modules track distinct (variable, mechanism) pairs (r = 0.998),
  not variants (r = 0.56)."
- C7c `REPORT.md:25-31,35` / C-IMPLW-7, C-IMPLW-8: control streams, final normalised return / mean / max forgetting,
  3 seeds — unified dynamics: OA 0.915 / 0.020 / 0.145, MLP + 2,000 replay 0.942 / 0.015 / 0.156, model-free FQI
  −0.129 / 0.380; "Unseen objectives zero-shot: model-based 0.81-0.90; FQI 0.15-0.17"; `REPORT.md:49` "Small-replay
  MLP world models matched or beat OA on every stream here".
- C7d DIRECTIVE Part 5 §5.6 summary of these results: "Factored mechanism libraries outperforming monolithic models on
  unseen mechanism combinations. Mechanism count correlating with the number of independent mechanisms rather than
  task variants." — with the caveat that "several successful experiments provided mechanism identities, parent
  structure or context codes to the learner."

## 2. What was measured, and the privileged-information audit (DIRECTIVE Part 5 §5.6)

[CODE results/worlds/run_worlds.py:79-90,168-195,249-298,103-148; src/clr/worlds.py:194-216,514-566,649-680;
src/clr/planning.py:254-365,752-800 @e7cf7a284]

**Supervised held-out-variant stream (C7a).** `transition_stream(WorldSpec(n_mech=8), n_tasks=100, n_variants=20,
context="codes", n_heldout_variants=10)`: 6 observed state variables, each with fixed parent slots; a *variant*
assigns one of 8 mechanism functions to every variable; tasks are 100 draws (with recurrence) from 20 variants;
the 10 held-out variants are new assignments. x = [s, a, code_1 … code_6], y = Δs; score = pooled R² floored at −1.

| information | monolithic learners (ridge RFF1000, OA-Losse-FTL, MLP+replay) | MechLib-codeRouted (the 0.854 result) | where |
|---|---|---|---|
| per-variable **mechanism codes** in the input (an observable mechanism identity) | yes (as input features) | yes | worlds.py:208-216 (`context="codes"`) |
| **layout** of the codes (which columns are variable j's code) | no | **yes** (`ctx_layout=(n, m, c)`) | run_worlds.py:88-90 |
| test-time routing | none (one function) | **exact code lookup**: variable j uses the module last trained under the identical code (distance < 1e-6) | planning.py:346-364 |
| task **boundaries** | yes (BOUNDARIES setting; unused by ridge/MLP) | **yes — allocation unit**: at each end_task the whole task block of variable j is merged into a module or founds a new one | planning.py:306-329; run_worlds.py:177 |
| factorisation into per-variable outputs | — | yes (one module family per state variable; modules see all of [s, a], parents are NOT given) | planning.py:273-276 |
| mechanism ids / variant ids / parents | no | no (used only by the evaluator: purity) | planning.py:370-378 |

**Growth experiment (C7b).** `exp_mechlib`: same learner **without codes** (`context="none"`), ORACLE setting —
task ids at train and test, so the reported R² is oracle-routed (the builder labels it so) — boundaries define the
allocation units; modules counted against distinct (variable, mechanism) pairs (evaluator ground truth).

**Control streams (C7c).** Agents receive the objective (reward function) of every task at decision time
(`AgentView`), task boundaries (`end_task`), and, in the variant stream C2, per-variable mechanism codes. C1 (unified
dynamics) has no context. The model-free FQI baseline is fine-tuned per task from rewards. "Zero-shot unseen
objectives" means the model-based agent plans for a held-out objective whose reward function it is given; no
privileged dynamics information is involved.

## 3. Builder-code rerun

Commands (job lists `code/REPRO-2/queue/jobs_phase2.txt`, `jobs_phase3.txt`; `run_worlds_r2.py` = the builder's
`run_worlds.py` with only the output directory and the `src` path changed — `diff` in §8):
```
O=reviews/repro/code/REPRO-2/worlds; P="REPRO2_WORLDS_OUT=$O/out taskset -c <lane> /workspace/venvs/clr/bin/python $O/run_worlds_r2.py"
$P supervised --tasks 100 --variants 20 --context codes --heldout-variants 10 --eval-every 5 --agent A --seed S
     # A in mechlib-code, mlp-replay, rff, oa-exact, linear; S = 0,1,2 (builder) and 3,4 (fresh; first three agents)
$P mechlib --tasks 60 --tau 1.5 --ntrain 100 --seed S                          # S = 0,1,2
$P control --kind objective --tasks 20 --eval-every 5 --pop 80 --horizon 8 --iters 3 --ep-len 25 --eval-eps 2 --agent A --seed S
     # A in random, oa, mlp-replay, fqi; S = 0 (builder calibration file copied) and 3 (fresh, calibrated here)
$P control --kind variant --variants 4 --context {codes|none} ... --agent A --seed 0   # C2 with codes, and the no-code ablation
```
Analysis: `code/REPRO-2/analysis/worlds_compare.py` (control scores renormalised with the builder's own
`analyze.renorm`; 95% t-intervals from `analysis/stats.py`).

**Bitwise reproduction.** Supervised: R matrices and held-out scores identical to the builder's JSON for all five
learners on seeds 0-2. Growth: `mechlib_s{0,1,2}.json` rows identical. Control C1 seed 0: raw return matrices of
random, OA, MLP-replay and FQI identical.

**Held-out variants (C7a), mean pooled R² over the 10 held-out variants:**

| learner | seeds 0-2 (= builder) | fresh seeds 3, 4 | all 5 seeds, mean [95% CI] | final R² trained tasks (all seeds) | forgetting mean / max |
|---|---|---|---|---|---|
| MechLib-codeRouted | 0.845, 0.804, 0.913 → 0.854 [0.716, 0.992] | 0.809, 0.852 | **0.845 [0.790, 0.899]** | 0.930 [0.910, 0.950] | −0.000 / 0.004 |
| MLP-replay1000 (sees codes) | 0.498, 0.386, 0.390 → 0.425 | 0.405, 0.293 | 0.394 [0.304, 0.485] | 0.935 [0.917, 0.952] | 0.007 / 0.047 |
| AnalyticRFF1000 (sees codes) | −0.061, −0.455, −0.038 → −0.185 | −0.260, −0.653 | −0.293 [−0.619, 0.032] | 0.896 [0.873, 0.920] | 0.002 / 0.021 |
| OA-LosseFTL150 exact (sees codes) | −0.913, −0.958, −1.000 → −0.957 | – | −0.957 [−1.065, −0.849] (n = 3) | 0.843 | 0.009 / 0.060 |
| AnalyticLinear | 0.478, 0.355, 0.100 → 0.311 | – | 0.311 [−0.167, 0.789] (n = 3) | 0.469 | 0.033 / 0.411 |

**Growth (C7b), builder seeds 0-2:** Pearson r(modules, distinct (variable, mechanism) pairs) = 0.998, r(modules,
distinct variants seen) = 0.562 (n = 60 configs × seeds); oracle-routed R² 0.940; purity 0.986 — identical to the
builder.

**Control streams (C7c)** — final normalised return over all trained tasks / forgetting mean / max / unseen
objectives (final), renormalised with the builder's `analyze.renorm` (seed 0: raw returns identical to the builder,
so these are the builder's own seed-0 values; seed 3: fresh, calibrated here). Builder 3-seed means in brackets.

| stream | agent | seed 0 (= builder) | fresh seed 3 | builder 3-seed mean |
|---|---|---|---|---|
| C1 objective shifts, unified dynamics | MLP + 2,000 replay | 0.941 / 0.003 / 0.025 / unseen 0.849 | 0.914 / 0.007 / 0.038 / unseen 0.959 | [0.942 / 0.015 / 0.156 / 0.899] |
| C1 | OA (Losse-FTL sparse) | 0.882 / 0.010 / 0.116 / unseen 0.767 | 0.920 / 0.043 / 0.647 / unseen 0.768 | [0.915 / 0.020 / 0.145 / 0.836] |
| C1 | model-free FQI fine-tune | −0.251 / 0.335 / 1.245 / unseen 0.037 | 0.202 / 0.088 / 0.629 / unseen 0.088 | [−0.129 / 0.380 / 1.320 / 0.167] |
| C1 | random | −0.084 / – / – / −0.026 | 0.060 / – / – / 0.001 | [−0.056] |
| C2 variant shifts **with codes** | MLP + replay | 0.916 / 0.016 / 0.114 / unseen 0.825 (identical to builder) | – | [0.906 / 0.020 / 0.117 / 0.833] |
| C2 with codes | OA | 0.780 / 0.068 / 0.681 / unseen 0.763 (identical to builder) | – | [0.841 / 0.029 / 0.299 / 0.815] |
| **C2 without codes** (ablation) | MLP + replay | **0.449** / 0.248 / 1.404 / unseen 0.559 | – | – |
| C2 without codes | OA | **0.448** / 0.184 / 1.013 / unseen 0.430 | – | – |
| C2 without codes | random | 0.024 / – / – / −0.240 | – | – |

Model-based > model-free and "small-replay MLP matches or beats OA" hold on the fresh seed (MLP 0.914 vs OA 0.920
on C1; unseen objectives 0.959 vs 0.768; FQI 0.202). In the variant stream the result needs the mechanism codes:
removing them roughly halves both world models' return (0.916 → 0.449, 0.780 → 0.448) and raises forgetting
(mean 0.016 → 0.248 for MLP+replay), because the dynamics become non-stationary for the agent.

## 4. Privileged information removed (builder's learner, `worlds/mechlib_ablation.py`, seeds 0-4)

The same trained MechLibLearner, routed at test time without codes; and a second learner trained without task
boundaries. Mean pooled R² over the 10 held-out variants:

| routing / training variant | information used | per seed (0-4) | mean [95% CI] |
|---|---|---|---|
| code lookup (builder) | codes + layout + boundaries | 0.845, 0.804, 0.913, 0.809, 0.852 | 0.845 [0.790, 0.899] |
| identification window, 5 labelled transitions | boundaries + 5 labelled samples of the target variant; **no codes** | 0.827, 0.807, 0.932, 0.829, 0.864 | 0.852 [0.790, 0.913] |
| identification window, 10 | as above, 10 samples | 0.872, 0.805, 0.931, 0.858, 0.893 | 0.872 [0.815, 0.929] |
| identification window, 20 | as above, 20 samples | 0.902, 0.830, 0.932, 0.858, 0.899 | 0.884 [0.834, 0.934] |
| **no routing information** (each variable's largest module) | boundaries only | 0.176, −0.162, 0.210, −0.122, 0.055 | **0.031 [−0.178, 0.241]** |
| **no boundaries** (end_task every 64 samples, chunks straddle tasks) + window 20 | 20 labelled samples | 0.865, 0.830, 0.879, 0.841, 0.865 | 0.856 [0.831, 0.881] |
| no boundaries + code lookup | codes + layout | 0.808, 0.793, 0.868, 0.787, 0.808 | 0.813 [0.773, 0.853] |

Module counts: with boundaries 47, 42, 46, 41, 45 = 44.2 [41.0, 47.4] against 44.4 true (variable, mechanism) pairs
(matches the growth claim); **without boundaries 73, 93, 92, 83, 75 = 83.2 [71.7, 94.7], i.e. 1.9× the true count.**
On trained variants code routing and window-20 routing give identical scores (0.930).

## 5. Independent implementation (`worlds/indep_factored.py`)

Written from REPORT.md only (no import of `clr.planning`, `clr.analytic` or `run_stream`): exact ridge on our own
random Fourier features; monolithic model on the full input incl. codes vs a per-variable library with
function-novelty allocation at task boundaries; routing by code, by 20 labelled transitions (no codes), or by the
evaluator's ground truth (diagnostic upper bound); plus a fairness check that gives the monolithic model the same 20
labelled transitions (ridge residual correction on a copy). Two RFF lengthscales (ours = 1; √d = the builder's
convention). Mean pooled R² on the 10 held-out variants, seeds 0-4:

| learner | lengthscale 1 | lengthscale √d |
|---|---|---|
| monolithic (sees codes) | −0.363 [−0.490, −0.236] | −0.163 [−0.366, 0.041] |
| monolithic + the same 20 labelled transitions | −0.144 [−0.237, −0.051] | **0.486 [0.389, 0.582]** |
| factored, code routing | 0.594 [0.484, 0.704] | 0.849 [0.762, 0.937] |
| factored, 20-transition window routing (no codes) | 0.647 [0.581, 0.713] | **0.883 [0.833, 0.934]** |
| factored, ground-truth routing (diagnostic) | 0.594 [0.535, 0.653] | 0.823 [0.750, 0.897] |
| modules (true (variable, mechanism) pairs 44.4) | 50.2 [47.1, 53.3] | 45.0 [42.0, 48.0] |

3-20% of the held-out variants' (variable, mechanism) pairs never occur in training (6.0 of 60 per seed), so no
factored learner can be perfect. With the builder's feature scaling our code reproduces the builder's numbers
(0.849 vs 0.845 code-routed) and the factored-vs-monolithic gap survives the fairness check (0.883 vs 0.486 with the
same 20 labelled samples); with our rougher features both drop but the ordering is unchanged.

## 6. Verdict

- **Factored libraries beat monolithic models on unseen mechanism combinations — reproduced** [EMP-ours]: bitwise on
  the builder's seeds, 0.845 [0.790, 0.899] over 5 seeds, and by an independent implementation (0.849 / 0.883 vs
  monolithic −0.16, or 0.49 when the monolithic model gets the same labelled window).
- **Privileged information.** The code-routed number uses mechanism codes, their layout and task boundaries. Codes are
  *not* necessary — 5 labelled transitions of the new combination route as well (0.852) — but some per-variable
  identification signal is: with none the library scores 0.031 [−0.178, 0.241], no better than monolithic models.
  The claim is therefore "factored + few-shot (or code-based) identification", not task-agnostic generalisation.
- **Mechanism count tracks independent mechanisms — reproduced only with task boundaries**: r = 0.998 bitwise; with
  boundaries 44.2 modules for 44.4 true pairs; without boundaries (64-sample chunks) 83.2 [71.7, 94.7] (1.9×), while
  held-out accuracy stays 0.856. The growth result is a property of boundary-aligned allocation.
- **World model vs model-free, OA reproduction — reproduced on the builder seed (bitwise) and one fresh seed**:
  model-based 0.91-0.92 vs FQI 0.20 (fresh), unseen objectives 0.77-0.96 vs 0.09; MLP + replay matches OA. In the
  variant stream these numbers require the mechanism codes (without: 0.45 for both world models). The OA paper's own
  numbers were not re-verified (REPORT says they were read from the arXiv HTML; citation not re-checked by REPRO-2).
- Not rerun: T1000 supervised stream, identification (observational vs interventional), revision, stage-9, OA-exact
  and rff control agents, the 100-task control stream, control seeds 1-2.

## 7. Sign-off

| role | name | statement |
|---|---|---|
| builder | IMPL-W (Round 1; REPORT written by the coordinator from IMPL-W's hand-back) | builder statement: "a factored per-variable mechanism library routed by observed code reaches 0.854 with forgetting 0.000 (caveat: it is told which inputs are each variable's code)" (`REPORT.md:38-39`), not re-signed — original authors are no longer running |
| builder | IMPL-W | builder statement: "Growth: library modules track distinct (variable, mechanism) pairs (r = 0.998), not variants (r = 0.56)." (`REPORT.md:40`), not re-signed — original authors are no longer running |
| builder | IMPL-W | builder statement: "Small-replay MLP world models matched or beat OA on every stream here" (`REPORT.md:49`); "Unseen objectives zero-shot: model-based 0.81-0.90; FQI 0.15-0.17" (`REPORT.md:35`), not re-signed — original authors are no longer running |
| reviewer | REPRO-2 | builder-code rerun bitwise identical (supervised 5 learners × 3 seeds, growth 3 seeds, control C1/C2 seed 0); fresh seeds agree; independent implementation agrees: signs **reproduced** for factored > monolithic on held-out variants and for WM > MF / replay-MLP ≈ OA — 2026-12-08 |
| reviewer | REPRO-2 | signs **scope narrower than claimed**: the held-out advantage needs per-variable identification (codes or ≥ 5 labelled samples; none → 0.03); module count tracks mechanisms only with task boundaries (1.9× without); C2 world-model returns need codes (0.92 → 0.45) — 2026-12-08 |

## 8. Deviation record

`run_worlds_r2.py` differs from `results/worlds/run_worlds.py` only in lines 18-19 (`HERE` from the environment
variable `REPRO2_WORLDS_OUT`; `src` path relative to the new location). The first 15 supervised jobs failed at
import because of a wrong relative `src` path; they were rerun after the fix (failure records in
`queue/jobs_phase2.txt.log`). `mechlib_ablation.py` first failed on `MechLibLearner.purity()` (task ids are None
under BOUNDARIES); purity is not reported for that script.

