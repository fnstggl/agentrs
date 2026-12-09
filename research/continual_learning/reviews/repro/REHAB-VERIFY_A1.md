# REHAB-VERIFY A1: reproduction of the audit's failure modes in REHAB-A's CAM research copy

Claims checked (cam_rehab/A/RESULTS.md):
- RESULTS.md:52 "per-decision LCL share of summed experiential step length | 81 % (core) | **86.6 %** [86.4, 86.8]
  (core 87.5 %)".
- RESULTS.md:58 "decisions with authority alpha = 0 | 218 / 218 | **100 %** (all seeds)" (sparse arm).
- RESULTS.md:62 "mean stable rank of core block matrices, end / start | 48 / 163 = 0.29 | **0.31** [0.26, 0.37]".
- RESULTS.md:61 "warm-start first promotions GRANTED that CAM's own gate would refuse with a carried baseline | ... |
  **5 of 5 granted** (every seed) | **7 of 7 granted** (every seed)"; RESULTS.md:79-82 finding 4.

## 1. Builder-code rerun on fresh seeds [EMP-ours, builder code]

Command (CPU 53; learner child process pinned to 53 by the builder harness; outputs redirected with the builder's own
`CAMREHAB_RESULTS` switch; no builder file edited):
```
CAMREHAB_CPU=53 CAMREHAB_RESULTS=reviews/repro/code/REHAB-VERIFY/out/A taskset -c 53 python cam_rehab/A/scripts/a1_lifetime.py --seeds 3,4,5 --arms sparse
CAMREHAB_RESULTS=... python cam_rehab/A/scripts/analyze_a1.py        # builder analysis on the fresh cells
CAMREHAB_RESULTS=... python cam_rehab/A/scripts/a1_lifetime.py --seeds 3,4 --arms informative
```
Seeds 3-5 were never run by REHAB-A (its seeds: 0-2); evaluator streams 7_003_000-7_005_000 (+17 for the independent
evaluation). Wall time 391-415 s per sparse cell.

Sparse (live-like) arm, per seed and mean [95 % t-interval, n = 3]:

| metric | builder seeds 0 / 1 / 2 | fresh seeds 3 / 4 / 5 | fresh mean [95 % CI] | builder reported |
|---|---|---|---|---|
| LCL share of summed experiential step length | 0.8665 / 0.8648 / 0.8666 | 0.8649 / 0.8644 / 0.8629 | **0.864 [0.861, 0.867]** | 0.866 [0.864, 0.868] |
| LCL share of core step length | 0.876 / 0.875 / 0.875 | 0.875 / 0.874 / 0.874 | 0.874 [0.874, 0.875] | 0.875 |
| LCL share of probe drift of b | — | 0.874 / 0.873 / 0.873 | 0.873 [0.873, 0.874] | 0.874 |
| learning decisions with alpha = 0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 (1,152 each; max alpha 0.0) | **1.0** | 1.0 |
| LCL target mean; batches with a verified positive | 5e-4; 0 | 5-6e-4; 0 | | 5.0e-4; 0 |
| core stable rank end / start (builder convention: mean over the 16 2-D core-block matrices) | 0.312 / 0.340 / 0.293 | 0.291 / 0.323 / 0.337 | **0.317 [0.259, 0.375]** | 0.31 [0.26, 0.37] |
| warm-start first promotions granted; of these refused with carried baseline | 5; 5 (each seed) | 5; 5 (each seed) | **5/5 every seed** | 5/5 |
| median U_max per decision | 5.4e-7 / 1.0e-7 / 3.2e-7 | 2.3e-9 / 3.2e-9 / 2.6e-9 | 2.7e-9 | 3e-7 |
| median ‖Δθ‖ / ‖g‖, LCL vs matured | 2.5e3-6.0e3 vs 5.8e-3 | 1.6e5-2.5e5 vs 5.4e-3 | | 4.5e3 vs 5.8e-3 |
| dormant SwiGLU units, start -> end | 0 -> 3.9-5.9 % | 0 -> 1.2-2.3 % | | 0 -> 3.9-5.9 % |
| runs with independent degradation; missed by the gate | 3-7; 3-6 | 4-6; 4-5 | | |

Informative arm (fresh seeds 3 / 4; builder seeds 0-2 in brackets): LCL share 0.928 / 0.928 (builder 0.928
[0.927, 0.929]); learning decisions with alpha = 0: 0.42 / 0.70, max alpha 4.0 / 1.55 (builder 0.84 / 0.35 / 0.69):
authority is granted in this regime, as the builder found; core stable rank end/start 0.39 / 0.35 (builder 0.35
[0.33, 0.38]); 7/7 granted warm-start first promotions refused with a carried baseline on both seeds (builder 7/7),
4 and 5 of them on agreement alone; dormant units 0 -> 0.0 / 1.0 %; median Δ/‖g‖ LCL 6.4e-3 / 7.0e-3 vs matured
3.7e-3 (builder 5.5e-3 vs 3.4e-3). 531-553 s per cell.

## 2. Independent re-analysis [EMP-ours, own code `code/REHAB-VERIFY/indep_a1.py`]

Own parsing of the raw logs (`logs/updates|decisions|promotions.jsonl`), own stable rank from the saved final weights
(`agent_final.pt`) against initial weights re-instantiated from the seed (own SVD), own implementation of CAM's gate
(checkpoint.py:919-999@c8db8c48a: max retention drop 0.1, max validation drop 0.5) under two rules: the builder's
(compare only metrics present in both rows) and CAM's literal one (a baseline metric that is not measured is itself a
refusal). Output `out/indep_a1.json`.

- LCL share, alpha = 0 fraction, LCL target mean, verified positives: identical to the builder-analysis values on all
  9 cells (builder seeds 0-2 sparse + informative, fresh 3-5 sparse).
- Stable rank: the re-instantiated initial weights give exactly the builder's logged initial value (17.0285 / 17.0879 /
  17.0936), i.e. the reconstruction is exact. Two of the 16 core matrices (`core.blocks.{0,1}.attn.time_bias.weight`)
  are zero at initialisation; the builder counts them as stable rank 0. Excluding them: fresh 0.309 [0.246, 0.371],
  builder 0.307 [0.249, 0.365]; median per-matrix ratio fresh 0.306 [0.246, 0.365]. The decline is not an artefact of
  the zero-initialised matrices or of averaging.
- Promotion counterfactual: both rules refuse every granted warm-start first promotion (sparse 5/5 on all 6 seeds;
  informative 7/7 on builder seeds). **Attribution:** in the sparse arm 2, 2, 3 (builder) and 2, 2, 3 (fresh) of the 5
  refusals per seed rest ONLY on the decision-agreement metric, which in the copy is an argmax over values of order
  1e-9-1e-7 (FAITHFULNESS simplification 9: live uses the meta-trained policy head); the other 2-3 per seed also have a
  held-out world-loss drop > 0.1 on an old family's retention set. In the informative arm (builder seeds) 4-6 of 7 are
  agreement-only.
- The saved final states carry empty AdamW moments in every cell (0 entries), confirming FAITHFULNESS §3.
- The step-length share is arithmetic of the schedule: 3,456 LCL steps vs 260 matured steps per sparse lifetime
  (13.3 : 1) with a median step-length ratio ~0.45, giving 13.3 x 0.45 / (13.3 x 0.45 + 1) ~ 0.86.

## 3. Verdict

**Reproduced (headline numbers), scope narrower on two points.**
- LCL step-length share 86.4 % [86.1, 86.7] (fresh) vs 86.6 % (builder); alpha = 0 in 100 % of learning decisions;
  core stable rank end/start 0.32 [0.26, 0.38]; 5/5 granted warm-start first promotions refused with a carried
  baseline on every fresh seed. All pre-registered refutation criteria fail to refute [EMP-ours].
- Narrower: (i) "would be refused" is about CAM's gate, not evidence of forgetting: about half of those refusals are
  argmax-agreement noise on near-tied values (an artefact of simplification 9 in the sparse arm); the rest are genuine
  held-out world-loss drops on old families. (ii) Secondary magnitudes are seed-dependent: the median Δ/‖g‖ ratio of LCL
  steps is 50x larger on fresh seeds (value head even more saturated, U ~ 3e-9), and the "dormant units only in the
  sparse regime" observation (3.9-5.9 %) is 1.2-2.3 % on fresh sparse seeds vs 0-1.0 % on fresh informative seeds
  (direction kept, size much smaller).
- Informative arm (fresh seeds 3, 4): LCL share 92.8 %, alpha > 0 in 30-58 % of decisions, stable rank 0.35-0.39,
  7/7 promotions refused with a carried baseline — reproduced.

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-A | builder statement: "per-decision LCL steps carry 87 % of step length ... authority alpha = 0 in 100 % of decisions, core stable rank falls to 0.31 of its initial value, and every granted first promotion after a warm start would have been refused with a carried baseline" (cam_rehab/A/RESULTS.md:6-9), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | reproduced on fresh seeds 3-5 (builder code) and by independent re-analysis; scope: refusals are CAM-gate behaviour, about half agreement noise; Δ/‖g‖ and dormant-unit magnitudes seed-dependent |
