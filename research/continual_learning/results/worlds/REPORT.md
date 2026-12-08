# IMPL-W report — causal-world benchmark (stages 5-6, 9) and online-world-model CRL reproduction

Written by the coordinator from IMPL-W's hand-back (agent harness blocked report files). All numbers are the team's;
`PYTHONPATH=src python results/worlds/analyze.py` prints every table (mean [95% CI] via clr.metrics.mean_ci).
Status: [EMP-ours, single team]; independent rerun pending. Tests: tests/test_worlds.py 20/20 (coordinator rerun 20/20).

## Environment API (src/clr/worlds.py, src/clr/planning.py)
Factored state, optional hidden AR(1) confounders, actions in [-1,1]^m, optional action delay. Each variable has fixed
known parent slots and one mechanism from a library of 4 recurring types (linear, saturating, gated, threshold), each
with an observable code. `CausalEnv.step(A, do_mask, do_vals)` applies do(s_j=v). A variant = mechanism per variable;
`revision_stream` = silent sparse mechanism shifts. Objectives: pairs of goal/max/band primitives, 20% of combinations
held out. Streams: supervised `transition_stream` (in-distribution, held-out state region, held-out variants; iid /
observational / interventional; contradictory labels; noise; history), `stage9_stream`, `make_control_stream` (100 and
1,000 tasks run). Ground truth is evaluator-only; agents see `AgentView(objective, ctx)` (tested). Evaluation: batched
CEM-MPC (optional uncertainty penalty), scores normalised against an oracle (true model, larger budget) and random,
R[t,i] over all past tasks + unseen objectives.

## OA reproduction (Liu et al., ICML 2025, arXiv 2507.09177, PMLR 267:38397-38423 [PR])
Implemented: Losse features (Gaussian projection, sigmoid, Λ=9 soft bins), FTL statistics with the sparse Eq. 4 update
per environment step, regularisation 0.005, CEM-MPC with the given reward. Deviations (CPU budget): d=100/200 projections
(paper 300); planner N=80, horizon 8, 3 iterations (paper 150/15/3); no colored noise; our causal world instead of
MuJoCo Continual Bench. Paper's code not cloned (no official agent code exists, LIT-C).

## Key numbers [EMP-ours] — final normalised return / mean forgetting / max forgetting, 3 seeds
| agent | unified dynamics, 20 tasks | variant shifts + codes, 20 tasks |
|---|---|---|
| OA (Losse-FTL) | 0.915 / 0.020 / 0.145 | 0.841 / 0.029 / 0.299 |
| ridge, random features | 0.933 / 0.015 / 0.141 | 0.859 / 0.012 / 0.085 |
| MLP + 2,000-sample replay | 0.942 / 0.015 / 0.156 | 0.906 / 0.020 / 0.117 |
| MLP fine-tune | 0.915 / 0.036 / 0.300 | 0.510 / 0.241 / 1.51 |
| model-free FQI | −0.129 / 0.380 | −0.242 / 0.610 |

- 100-task control stream (1 seed): OA 0.927/0.013, MLP fine-tune 0.941/0.025, MLP replay 0.965/0.016, FQI −0.03.
- OA backward transfer: returns on tasks 0-4 rise 0.80 → 0.92 as data accumulates.
- Unseen objectives zero-shot: model-based 0.81-0.90; FQI 0.15-0.17.
- Supervised, 100 variant tasks: exact ridge (1,000 RF) forgets 0.003 (final R² 0.892); MLP fine-tune forgets 0.235
  (0.651); MLP replay 0.930. Held-out variants (new combinations of known mechanisms): monolithic models fail (ridge
  −0.19, Losse −0.96, MLP replay 0.43); a factored per-variable mechanism library routed by observed code reaches 0.854
  with forgetting 0.000 (caveat: it is told which inputs are each variable's code).
- Growth: library modules track distinct (variable, mechanism) pairs (r = 0.998), not variants (r = 0.56).
- Identification (n = 8,000): observational edge AUROC 0.74 (linear) / 0.71 (RF ridge), R² under do() 0.33 / 0.29, no
  gain with more data; interventional AUROC 0.99 / 0.96, R² under do() 0.80 / 0.82.
- Revision under silent shifts: exact FTL (γ=1) cannot revise (R² 0.32; Losse −0.12); discounted FTL (γ=0.995) 0.85
  revised / 0.945 retained; MLP fine-tune 0.93 / 0.96.
- Stage 9: RF ridge R² 0.60 without history input, 0.69 with; MLP fine-tune 0.51 (forgetting 0.116).

## Interpretation (team) and caveats
"FTL never forgets" holds only relative to joint training: old tasks still degrade when later data competes for finite
feature capacity, and FTL never revises changed mechanisms (kb D-IMPLW-1). Small-replay MLP world models matched or beat
OA on every stream here; fine-tuned MLPs forgot badly only when dynamics shifted. Not completed: uncertainty-penalty
ablation (killed, load ~100); OA exact-solve ablation 1 seed (0.890); 100-task control 1 seed; ident control-return
column noise-dominated; paper Table 1 numbers from the arXiv HTML summary, not checked against the PDF.
Use 1 thread per process (2 threads made the MLP ~55× slower under this load).
