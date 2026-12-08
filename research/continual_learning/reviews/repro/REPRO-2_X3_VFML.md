# REPRO-2 item 6 — X3 VFML: mechanism recurrence and novel-objective planning

Reviewer: REPRO-2 (session 2). Reproduced code: `proposals/X3/proto/` at `e7cf7a284` (unchanged since the X3 commit
`2d9815f6c`). All REPRO-2 outputs: `reviews/repro/code/REPRO-2/x3/`.

## 1. Claims under test (quoted)

- C6a [EMP-src: X3] `proposals/X3/PROPOSAL.md:499`: "checkpoint 100: VFML **0.93 ± 0.05 / 0.98**" (planning score A /
  score B on unseen (mechanism combination × objective) tasks), with `:403` "Zero-shot planning with composed
  mechanisms, given 30 unlabelled transitions of the new world, beats a model-free learner given 3000 reward-labelled
  transitions of the very task it is tested on." KB: C-X3-13 (`kb/claims.md:219`).
- C6b `PROPOSAL.md:484-488` / C-X3-10: "Growth (VFML v2 modules at checkpoints 10/25/50/75/100): seed 0: 15 / 17 /
  18 / 18 / 18, exactly the number of true mechanisms … seed 1: 14 / 20 / 22 / 24 / 27; seed 2: 17 / 22 / 22 / 24 /
  25" and 23.3 ± 3.9 modules (true 18).
- C6c `PROPOSAL.md:470` (table §6.6) / C-X3-8, C-X3-9: past-context NMSE median 0.025, worst 0.276, share < 0.05 0.85,
  unseen-combination median 0.028, id-accuracy 0.96 / 0.97, purity 0.944; MLP+replay past median 0.188.
- C6d `PROPOSAL.md:537`: "Checkpoint 100: VFML 0.93 (A) and 0.98 (B). Checkpoint 25: 0.73 / 0.79".

## 2. What exactly was measured by the builder (read from code)

[CODE proposals/X3/proto/run_main.py:40-56, 130-232; mechworld.py; fml.py @e7cf7a284] MechWorld: 6 continuous
variables, 2-D action, 3 recurring versions per variable (18 mechanisms, true mechanisms are tanh networks outside
the learner's random-feature class), 100 segments × 100 steps with 1-2 variables switching at each boundary (no
boundary signal to the learner). Every checkpoint evaluates, for every previously visited context and 20 unseen
combinations, the model NMSE against the true conditional mean on 150 probe transitions **after an identification
window of 30 transitions generated in the target context** (`CtxData`, run_main.py:40-56). Planning (checkpoints 25
and 100): 6 tasks per seed = unseen combination × random goal on 1-2 of variables 2-5; 25-step CEM-MPC through the
learner's model **identified from the same 30-transition window**; score A = Σ(R − R_rand)/Σ(R_oracle − R_rand) per
seed (oracle = CEM-MPC on the true mean model), score B = median of per-task ratios. "± 0.05" in the claim is the
population (ddof = 0) standard deviation over 3 seeds.

## 3. Privileged-information audit (DIRECTIVE Part 5 §5.6)

| information | given to VFML? | where | consequence / test |
|---|---|---|---|
| ground-truth context `truth=` passed to `observe()` | passed, **not used for learning** | run_main.py:150; fml.py:189-194 (only fills `counts`, used for purity / id-accuracy reporting) | verified: FML with `truth` vs `truth=None`, 30 segments (3,000 transitions): identical version ids, statistics (max abs diff 0.0), event log and active versions (`x3/truth_audit_s0.json`) [EMP-ours] |
| task / segment boundaries during training | **no** | run_main.py:140-151 (only transitions) | — |
| mechanism identities, version counts | **no** | — | — |
| parent sets | **no**, but the hypothesis space (all \|P\| ≤ 2 of 6 variables + action) contains the truth by construction (every true parent set is {j} ∪ {q}) | fml.py:37-40; mechworld.py:19 | structural prior matched to the world |
| factored state variables (one group per variable) | yes | fml.py:77 | observation format; no representation discovery |
| **clean identification window at evaluation: 30 transitions generated in the target context** | **yes (every NMSE and every planning score)** | run_main.py:40-56, 164-166, 187-195 | oracle segmentation at test time; removed below |
| objective (reward function) at decision time; true environment for the 25-step episode | yes (by design of "novel objective") | run_main.py:185-197 | legitimate for zero-shot objective transfer |
| hyper-parameters (strong NIG noise prior a0 = 20) tuned on dev seed 100 of the same world family | yes | PROPOSAL App. B | the builder calls it a "misspecification patch" |

## 4. Builder-code rerun

Commands (1 thread; job lists `code/REPRO-2/queue/jobs_x3.txt`, `jobs_all.txt`):
```
taskset -c <lane> /workspace/venvs/clr/bin/python proposals/X3/proto/run_main.py --rule v2 --seed S --nseg 100 --seglen 100 \
  --ckpts 10,25,50,75,100 --plan_ckpts 25,100 --n_plan 6 --methods FML,MLP+replay \
  --out reviews/repro/code/REPRO-2/x3/runs/main_sS_v2.json --save_fml reviews/repro/code/REPRO-2/x3/libs/fml_sS
# S = 0,1,2 (builder seeds), 3,4 (fresh).  TML/JointRidge/ForgetRidge not rerun (they do not affect FML: separate objects).
```
Analysis `code/REPRO-2/analysis/x3_compare.py`.

**Bitwise reproduction.** Seeds 0-2: FML and MLP+replay per-segment modules / NMSE, every checkpoint evaluation and
every planning return, and the oracle, random and FQI returns, are identical to the builder's `main_s*_v2.json`.

| quantity (checkpoint 100) | seeds 0, 1, 2 (= builder) | fresh seeds 3, 4 | all 5: mean [95% CI] |
|---|---|---|---|
| modules (true 18) | 18, 27, 25 | 20, 25 | 23.0 [18.3, 27.7] |
| module curve at 10/25/50/75/100 | 15/17/18/18/18; 14/20/22/24/27; 17/22/22/24/25 | 15/18/20/20/20; 13/21/23/24/25 | — |
| past-context NMSE median | 0.017, 0.032, 0.027 | 0.024, 0.017 | 0.023 [0.015, 0.031] |
| past-context NMSE worst | 0.263, 0.445, 0.121 | 0.139, **1.374** | 0.468 [−0.180, 1.117] |
| share of past contexts with NMSE < 0.05 | 0.978, 0.648, 0.924 | 0.944, 0.941 | 0.887 [0.720, 1.055] |
| unseen-combination NMSE median | 0.018, 0.035, 0.032 | 0.014, 0.022 | 0.024 [0.013, 0.035] |
| identification accuracy past / unseen | 0.94/0.94, 0.95/0.98, 0.99/0.99 | 0.86/0.88, 1.00/0.98 | 0.948 / 0.953 |
| purity | 0.942, 0.906, 0.983 | 0.888, 0.985 | 0.941 [0.886, 0.995] |
| MLP+replay past NMSE median | 0.180, 0.160, 0.224 | 0.148, 0.124 | 0.167 [0.121, 0.214] |
| **planning score A, ckpt 100 (6 tasks / seed)** | 0.971, 0.862, 0.969 → 0.934 [0.779, 1.089] | 0.952, 0.847 | **0.920 [0.845, 0.995]** |
| planning score B, ckpt 100 | 0.969, 0.975, 0.981 | 0.988, 0.736 | 0.930 [0.795, 1.065] |
| planning score A, ckpt 25 | 0.827, 0.452, 0.899 | 0.981, 0.417 | 0.715 [0.390, 1.041] |
| MLP+replay score A, ckpt 100 | 0.421, 0.318, 0.603 | 0.560, 0.323 | 0.445 [0.281, 0.609] |
| FQI-per-task (3000 labelled), score A, ckpt 100 | 0.669, 0.326, 0.853 | 0.902, 0.539 | 0.658 [0.365, 0.950] |

The claimed "0.93 ± 0.05" is mean ± population standard deviation of 0.971 / 0.862 / 0.969; its 95% t-interval
over 3 seeds is [0.78, 1.09]. Per-task normalised scores are heavy-tailed because some tasks have an oracle-random
gap near 0 (seed 1: one task scores 16.1, another 0.0; seed 4: 1.657 … 0.092).

## 5. Privileged information removed: identification without the evaluator's clean window

`code/REPRO-2/x3/x3_posthoc.py` loads each seed's final library (saved by the builder's own `--save_fml`) and
re-evaluates it at checkpoint 100 on the builder's 6 planning tasks (same RNG streams; the `oracle30` row reproduces
the builder's score A exactly on all 5 seeds) plus 14 fresh unseen-combination × unseen-objective tasks per seed
(20 per seed, 100 in total), and on all ~90 visited contexts and 20 unseen combinations for NMSE.
`x3_posthoc_slide.py` adds a boundary-free variant. Summary `analysis/x3_posthoc_summary.py`; all 5 seeds,
mean [95% CI]:

| identification protocol | information given at test time | past NMSE median | unseen NMSE median | share past < 0.05 | score A, builder's 6 tasks | score A, 20 tasks | score B, 20 tasks |
|---|---|---|---|---|---|---|---|
| oracle30 (builder) | 30 clean transitions of the target context | 0.023 [0.015, 0.031] | 0.024 [0.013, 0.035] | 0.887 | 0.920 [0.845, 0.995] | 0.883 [0.825, 0.942] | 0.952 [0.910, 0.995] |
| oracle10 | 10 clean transitions | 0.026 | 0.031 | 0.842 | 0.912 [0.823, 1.001] | 0.833 [0.695, 0.971] | 0.921 |
| oracle5 | 5 clean transitions | 0.030 | 0.032 | 0.752 | 0.829 [0.531, 1.128] | 0.785 [0.582, 0.987] | 0.910 |
| **online** | none before the episode; re-identify after every real step from the episode's own transitions (history reset at episode start) | – | – | – | **0.853 [0.715, 0.991]** | **0.814 [0.694, 0.935]** | 0.843 [0.724, 0.962] |
| **slide10, boundary-free** (`x3_posthoc_slide.py`) | none: history starts with 15 transitions of a different visited context, no reset at the episode start; re-identify after every step from the last 10 transitions | – | – | – | **0.596 [0.315, 0.878]** | **0.616 [0.441, 0.792]** | 0.560 [0.332, 0.788] |
| contam15 | 15 transitions of a different visited context followed by 15 of the target, identified as one window | 1.015 [0.481, 1.549] | 0.901 [0.492, 1.311] | 0.044 | −0.061 [−0.809, 0.688] | 0.149 [−0.036, 0.335] | 0.110 |
| stale | no identification: versions active at the end of training | 1.846 [1.135, 2.558] | 1.740 [0.967, 2.514] | 0.009 | 0.211 [−0.316, 0.738] | 0.145 [−0.126, 0.415] | 0.062 |

Per seed, score A (20 tasks): oracle30 0.905, 0.835, 0.954, 0.866, 0.856; online 0.877, 0.660, 0.896, 0.860, 0.778;
slide10 0.739, 0.399, 0.711, 0.682, 0.549; contam15 −0.081, 0.271, 0.239, 0.078, 0.238. For comparison on the builder's
6 tasks, MLP+replay (which also receives the clean window for fine-tuning) scores 0.445 and per-task FQI 0.658.

## 6. Independent implementation of the planning evaluation

`x3_posthoc.py` also scores the same library (oracle30 identification) with an independently written planner:
random-shooting MPC (600 uniform action sequences, horizon 8, re-plan every step), our own random-policy baseline
and normalisation, on the same 20 tasks per seed. Score A: 0.854, 0.750, 0.940, 0.913, 0.858 → **0.863 [0.772,
0.953]**; score B 0.860 [0.721, 1.000]. Our planner on the true model reaches 0.974 [0.939, 1.009] of the builder's
CEM oracle, so the result does not hinge on the builder's planner. (The learner itself was not re-implemented: VFML's
change-point/merge machinery is ~500 lines; an independent re-implementation was out of the compute/time budget.)

## 7. Verdict

**Reproduced, with a narrower scope than the headline.**
- [EMP-ours] Builder-code rerun bitwise identical on seeds 0-2; 2 fresh seeds agree: zero-shot planning on unseen
  objective × unseen combination reaches score A 0.920 [0.845, 0.995] over 5 seeds (0.883 [0.825, 0.942] on 20
  tasks / seed), above MLP+replay (0.445) and per-task FQI with 3000 labelled transitions (0.658); retention (past
  NMSE median 0.023) and composition (unseen 0.024) reproduce. Independent planner: 0.863 [0.772, 0.953].
- **Recurrence / growth claim: partially reproduced.** Modules end at 23.0 [18.3, 27.7] for 18 true mechanisms;
  exactly 18 only on seed 0; seeds 1, 2, 4 keep growing after all mechanisms were seen (the builder attributes this
  to misspecification). Worst-case past-context NMSE is not protected (1.374 on fresh seed 4).
- **Privileged information.** The learner itself receives no mechanism identities, boundaries or context codes
  (ground-truth `truth=` is verified unused). But every reported score uses an evaluator-provided, clean
  30-transition window from the target context. Removing it: online self-identification from the episode
  (still told where the episode starts) keeps most of the planning result (0.814 [0.694, 0.935] on 20 tasks/seed,
  0.853 on the builder's tasks); a window that straddles a context change collapses it (0.149; past-context NMSE median 1.02 vs 0.023), and
  no identification gives 0.145. Fully boundary-free (sliding 10-transition window over a history that starts in
  another context) gives **0.616 [0.441, 0.792]** — still above MLP+replay with its clean window (0.445) but below
  per-task FQI (0.658) and far from 0.93. The 0.93 is therefore an upper bound that assumes the
  agent knows which transitions belong to the current mechanism combination; the oracle-assisted number is a
  diagnostic, the online number is the closer-to-deployable one.
- Not rerun: TML, JointRidge, ForgetRidge rows, stress tests (S1-S3), check_T4, persistence test.

## 8. Sign-off

| role | name | statement |
|---|---|---|
| builder | ARCH-X3 (Round 1) | builder statement: "checkpoint 100: VFML **0.93 ± 0.05 / 0.98**" (`PROPOSAL.md:499`), not re-signed — original authors are no longer running |
| builder | ARCH-X3 (Round 1) | builder statement: "seed 0: 15 / 17 / **18 / 18 / 18**, exactly the number of true mechanisms … seed 1: 14 / 20 / 22 / 24 / 27; seed 2: 17 / 22 / 22 / 24 / 25" (`PROPOSAL.md:484-487`), not re-signed — original authors are no longer running |
| reviewer | REPRO-2 | builder-code rerun bitwise identical (seeds 0-2), fresh seeds 3-4 agree, independent planner agrees: signs **reproduced** for planning 0.92 [0.85, 1.00] *with the evaluator's clean identification window* — 2026-12-08 |
| reviewer | REPRO-2 | signs **partially reproduced** for mechanism recurrence/growth (23.0 [18.3, 27.7] modules vs 18 true; exact on 1 of 5 seeds) — 2026-12-08 |
| reviewer | REPRO-2 | signs **scope narrower than claimed**: without the clean window, online self-identification (episode start known) gives 0.81 [0.69, 0.94], boundary-free sliding-window identification 0.62 [0.44, 0.79], a window straddling a context change 0.15 — 2026-12-08 |

