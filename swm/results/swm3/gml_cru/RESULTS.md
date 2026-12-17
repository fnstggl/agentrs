# GML-CRU results (swm3 GML experiment 2/3): mechanism schemas on Crucible hidden-mechanism worlds

**Bottom line: null result on the pre-registered primary test, and no support for the mechanism hypothesis on any
secondary metric.** An LLM agent (claude-haiku-5-5) with a library of 5 verified, role-based, re-fittable mechanism
schemas from 12 training worlds did **not** learn unfamiliar validation worlds faster than the identical agent with no
library: adaptation-cost gain +0.006 [−0.056, +0.079] (48 paired worlds, 25 wins / 23 losses). It also did not beat a
length-matched control library built from data with the lever→gauge link destroyed (−0.019 [−0.071, +0.023]). On the
secondary metric (ticks to the probe threshold), the experienced library did **worse** than that control (−8.6 ticks
[−14.0, −3.0], 9/33). There was no K-curve: K = 0, 2, 6, 12 all sit at adaptation cost ≈ 1.0, i.e. no arm's models
beat simply predicting the last value, on average. Total paid spend: **$3.4199** (1,249 Haiku calls).

Everything was pre-registered in [PREREG.md](PREREG.md) (3 dated amendments, all before any evaluation episode).
Numbers: [summary.json](summary.json) (count-only), per-episode records `eval/records.jsonl`; exploratory
[exploratory_schema_only.json](exploratory_schema_only.json).

## 1. What was run

* **Worlds.** Experience: 12 training worlds from the six one-seat `train` families (seeded order; K=2 →
  `abm_wom, abm_utility`; K=6 → all six; K=12 → two each), each with an unseen sibling world for admission; the
  control pipeline used 22 (pre-registered top-up). Evaluation: the four one-seat `val` families × 12 seeds
  (1,007,000..1,007,011): `scm_delay_gate` (compositional), `scm_invu` and `abm_trust_gate` (structural),
  `tech_pipeline` (cross_impl). **No `test` family was touched** (refused in code; tested).
* **Episode** (identical in every arm): 36 ticks under a fixed exploration design (ticks 0–1 at defaults, then blocks
  of 1–4 ticks, each lever re-drawn with p = 0.5), so all arms of a world see **bit-identical data** (verified: the
  persistence curves agree in all 48 worlds). The agent's predictive model is a Python program `fit`/`predict`,
  refitted before every tick and predicting it before it is observed. Exactly 4 Haiku calls per episode (after ticks
  6, 12, 20, 28). Programs run only in the namespace sandbox, `import math` only.
* **Schemas.** After each training world, Haiku abstracts ONE schema (NAME, ROLES, `fit` binding roles and
  parameters from data, `predict`) from its latest prospectively verified model; admitted only if it beats persistence
  prospectively on the last 40% of the origin world AND of an unseen sibling world. Before every call on a new world,
  every schema is grounded on the data so far and the top 3 are shown (roles, evidence, grounding ratio, code); all
  are callable as `<ID>_fit` / `<ID>_predict`.
* **Arms** (paired on the same 48 worlds): `fresh` (K=0), `exp2` (1 schema), `exp6` (3), `exp12` (5), `ctrl12`
  (5 schemas from the identical pipeline run on decoupled data: readings shown with the settings of an independent
  design; same framing, format, admission; library text 19.2k vs 18.4k characters per call).
* **Primary metric, adaptation cost AC:** the model's prequential normalised error over ticks 6–35 divided by
  persistence's on the same ticks (1.0 = no better than predicting the last value; lower = cheaper adaptation).
  Secondary: TTT (first checkpoint whose model, fitted on the agent's first c ticks, predicts a held-out probe
  trajectory of the same world with ratio ≤ θ = 0.99; 48 if never), the probe learning curve, absolute error, and a
  control score from crucible's private evaluator (experimenter side only).

### Deviations from the original plan (all in PREREG amendments, before any evaluation episode)

1. θ = 0.99 from the pilot rule (Amendment 1).
2. **The first training run admitted no schema** (all 8 proposals failed the original admission test: fitted once on
   60%, frozen, ratio ≤ 0.95 required). It was aborted (kept in `aborted_v1/`, $0.12) and the consolidation stage was
   changed: prospective scoring with refits (how a schema is used inside a model), the literal "better than
   persistence" bar (< 1.0), consolidation from the latest verified model version, up to 3 attempts, one generic
   sentence in the consolidation prompt (Amendment 2). Training restarted from scratch on the same worlds.
3. Control fill rule (unused in the end: the top-up reached 5 admitted control schemas at world 22) and n = 12 seeds
   per family instead of 8, because calls cost 5× less than planned (Amendment 3).

## 2. Primary and secondary results (48 worlds, 5 arms, 240 episodes)

Arm means [95% bootstrap CI] (lower is better except `control`):

| metric | fresh | exp2 | exp6 | exp12 | ctrl12 |
|---|---|---|---|---|---|
| **AC** (primary) | 1.040 [0.997, 1.106] | 1.005 [0.985, 1.024] | 1.021 [0.999, 1.048] | 1.034 [0.998, 1.081] | 1.015 [0.994, 1.037] |
| TTT (ticks) | 25.9 [21.6, 30.3] | 23.7 [19.5, 28.1] | 27.2 [23.5, 31.0] | 30.0 [25.8, 34.3] | 21.4 [18.0, 25.1] |
| probe ratio, mean of 5 checkpoints | 1.116 [1.036, 1.223] | 1.086 [1.043, 1.136] | 1.063 [1.035, 1.098] | 1.077 [1.052, 1.103] | 1.047 [1.017, 1.081] |
| probe ratio at c = 36 | 1.048 [0.976, 1.128] | 1.062 [0.983, 1.169] | 0.998 [0.977, 1.020] | 1.018 [0.991, 1.050] | 0.979 [0.950, 1.010] |
| prequential abs. error | 0.377 [0.351, 0.401] | 0.367 [0.343, 0.390] | 0.373 [0.347, 0.399] | 0.377 [0.350, 0.406] | 0.372 [0.345, 0.398] |
| control score (0 = defaults, 1 = reference) | −0.272 [−0.540, −0.046] | −0.224 [−0.544, −0.008] | −0.115 [−0.240, −0.002] | −0.129 [−0.304, +0.006] | −0.169 [−0.284, −0.064] |

Paired gains (positive = the second arm is better), mean [95% CI], wins/losses, exact sign-test p:

| metric | **C1 fresh→exp12** | **C2 ctrl12→exp12** | fresh→exp2 | fresh→exp6 | fresh→ctrl12 | exp6→exp12 |
|---|---|---|---|---|---|---|
| **AC** | **+0.006 [−0.056, +0.079]** 25/23 p=0.89 | **−0.019 [−0.071, +0.023]** 28/20 p=0.31 | +0.035 [−0.009, +0.100] 25/23 | +0.019 [−0.018, +0.067] 22/26 | +0.025 [−0.027, +0.098] 21/27 | −0.013 [−0.068, +0.033] 22/26 |
| TTT | −4.1 [−9.8, +1.5] 15/24 p=0.20 | **−8.6 [−14.0, −3.0] 9/33 p=0.0003** | +2.2 [−2.4, +6.7] 17/11 | −1.3 [−6.5, +4.1] 14/20 | +4.5 [+0.1, +8.9] 20/12 p=0.22 | −2.8 [−8.8, +3.0] 18/20 |
| probe mean | +0.039 [−0.043, +0.149] 18/30 | −0.030 [−0.067, +0.008] 15/33 p=0.013 | +0.030 [−0.052, +0.133] | +0.053 [−0.014, +0.148] | +0.069 [−0.008, +0.167] | −0.014 [−0.047, +0.024] |
| probe at 36 | +0.030 [−0.052, +0.117] 21/27 | −0.039 [−0.083, +0.003] 19/29 | −0.014 [−0.141, +0.093] | +0.051 [−0.016, +0.126] | +0.070 [−0.008, +0.155] | −0.020 [−0.057, +0.010] |
| abs. error | −0.001 [−0.018, +0.018] | −0.005 [−0.022, +0.008] | +0.010 [−0.002, +0.026] | +0.003 [−0.009, +0.017] | +0.005 [−0.011, +0.023] | −0.004 [−0.022, +0.011] |
| control score | +0.143 [−0.054, +0.383] 16/15 | +0.040 [−0.149, +0.201] 17/6 | +0.047 [−0.183, +0.298] | +0.157 [−0.051, +0.402] | +0.102 [−0.092, +0.334] | −0.014 [−0.204, +0.147] |

**Verdict (pre-registered criteria):** H1 ("experience helps": C1 > 0 with CI excluding 0) — **not supported**.
H2 ("relevant mechanisms, not more context": C2 > 0 with CI excluding 0) — **not supported**; on the secondary
probe metrics C2 points the other way (the control library was better). → **Null result.**

### K-curve and transfer relations (AC, arm means)

| set (worlds) | K=0 | K=2 | K=6 | K=12 | ctrl12 | C1 fresh→exp12 | C2 ctrl12→exp12 |
|---|---|---|---|---|---|---|---|
| all (48) | 1.040 | 1.005 | 1.021 | 1.034 | 1.015 | +0.006 [−0.056, +0.079] | −0.019 [−0.071, +0.023] |
| compositional: `scm_delay_gate` (12) | 1.027 | 0.991 | 0.981 | 1.088 | 1.012 | −0.060 [−0.196, +0.040] | −0.076 [−0.215, +0.021] |
| structural: `scm_invu`, `abm_trust_gate` (24) | 1.064 | 1.016 | 1.038 | 1.017 | 1.007 | +0.047 [−0.052, +0.175] | −0.010 [−0.088, +0.046] |
| cross_impl: `tech_pipeline` (12) | 1.004 | 0.996 | 1.025 | 1.015 | 1.034 | −0.011 [−0.034, +0.011] | +0.020 [−0.001, +0.039] |

No monotone improvement with K in any relation; every CI includes 0 (the per-relation subsets are not powered). The
compositional family, the one where the schemas' motif vocabulary should help most (`scm_delay_gate` composes the
`scm_delay` and `scm_gate` blocks seen in training), shows the worst K=12 value.

Probe-ratio learning curve (mean over 48 worlds; checkpoint = ticks of experience):

| arm | c=6 | 12 | 20 | 28 | 36 |
|---|---|---|---|---|---|
| fresh | 1.144 | 1.234 | 1.101 | 1.055 | 1.048 |
| exp2 | 1.100 | 1.119 | 1.061 | 1.088 | 1.062 |
| exp6 | 1.105 | 1.136 | 1.050 | 1.027 | 0.998 |
| exp12 | 1.062 | 1.123 | 1.133 | 1.050 | 1.018 |
| ctrl12 | 1.063 | 1.102 | 1.070 | 1.024 | 0.979 |

## 3. The schema libraries

Training (revised pipeline): experienced 12 worlds, 11 with a prospectively verified model version, 27 consolidation
calls → **5 admitted**, 14 rejected by the admission test, 8 with no program (reply hit the 8,000-token output limit).
Control 22 worlds, 15 verified, 40 calls → 5 admitted, 27 rejected, 8 no program.

| library | ID (after world) | name | admission ratios origin / sibling | mean grounding ratio on later training worlds | on eval worlds at the last call: mean ratio, share < 1 |
|---|---|---|---|---|---|
| exp | M01 (2) | lagged_lever_response_holdout_selected | 0.965 / 0.848 | 0.98 (10 worlds) | 1.014, 27% |
| exp | M02 (3) | kernel_settings_analogue_with_persistence | 0.980 / 0.950 | 0.95 (9) | 0.993, 42% |
| exp | M03 (4) | shrunk_delta_response_to_persistence | 0.963 / 0.987 | 0.99 (8) | 1.001, 44% |
| exp | M04 (7) | gated_response_holdout_with_persistence | 0.982 / 0.982 | 0.98 (5) | 1.006, 33% |
| exp | M05 (9) | leaky_lever_memory_filter | 0.891 / 0.828 | 0.98 (3) | 0.977, 48% |
| ctrl | M01 (10) | gated_validated_receipts_and_cost | 0.999 / 0.883 | | 0.956, 67% |
| ctrl | M02 (13) | gated_contemporaneous_lever_cost_with_lag | 0.924 / 0.991 | | 0.976, 67% |
| ctrl | M03 (14) | gated_shrunk_link_or_smoother | 0.931 / 0.995 | | 0.977, 58% |
| ctrl | M04 (15) | gated_lagged_link_and_lever_level_schema | 0.962 / 0.976 | | 0.974, 60% |
| ctrl | M05 (22) | gated_threshold_delayed_lever_drive | 0.998 / 0.996 | | 1.057, 17% |

What the schemas are: role-based but **generic** statistical mechanisms (lagged lever response chosen by hold-out,
persistence plus a shrunk lever-delta response, a gated response, a leaky exponentially-smoothed lever "exposure"
stock). None names a specific gate, threshold or delay motif bound to particular roles the way the generator's
`blk_gate` / `blk_delay` do; the margins over persistence at admission are small (0.83–0.99). The control pipeline,
which never saw a lever affect anything, produced schemas of the same form (gating, shrinkage, smoothing), and these
**grounded better on the evaluation worlds** than the experienced ones (they lean on gauge dynamics and shrink lever
effects, which transfers; unsupported lever effects do not).

Use: the LLM agent rarely built on the library: accepted models that call a schema — exp2 38/192, exp6 13/185,
exp12 25/191, ctrl12 3/190. The library made prompts ~3.5× longer (3.0k → 10.5k prompt tokens per call) and
completions ~45% longer (2.8k → 4.1k tokens).

## 4. Exploratory analyses (not pre-registered; $0, sandbox only)

**Schema-only agents** (`experiments/swm3/gml_cru/exploratory_schema_only.py`): on the same 48 worlds and data, the
same prequential protocol applied to programs without any LLM call.

| program | AC mean [95% CI] | gain vs LLM `fresh` |
|---|---|---|
| hand-written generic program (persistence + ridge on lever changes; written for the plumbing test) | **0.972 [0.953, 0.990]** | +0.068 [+0.025, +0.133], 33/15 |
| schema-only agent, exp12 library (top-grounded schema at each call) | 0.991 [0.978, 1.004] | +0.049 [+0.004, +0.114], 30/18 |
| schema-only agent, ctrl12 library | 1.009 [0.988, 1.029] | +0.031 [−0.014, +0.094], 23/25 |
| LLM agents (fresh / exp2 / exp6 / exp12 / ctrl12) | 1.040 / 1.005 / 1.021 / 1.034 / 1.015 | |

Schema-only exp12 vs schema-only ctrl12: +0.018 [−0.001, +0.036], 29/19, p = 0.19. So the experienced library holds a
little standalone predictive value (≈1% better than persistence; marginally more than the control's as a whole
library, although individual control schemas ground better), but the LLM agent with the library did not turn it into
better models, and neither the library nor the LLM reached a simple generic regression.

**Early-block outliers.** In ticks 6–11 the fresh agent's mean ratio is 1.28 vs ≈1.02 with any library (paired
+0.27 [+0.00, +0.78] for exp12, +0.19 [−0.15, +0.75] for ctrl12), but medians are 0.000 and wins/losses balanced:
a few catastrophic first models without a library, avoided equally by the control library. Not a learning-speed
effect, and not mechanism-specific.

## 5. Negative results and what they mean

* The pre-registered hypothesis is not supported, at any K and in any transfer relation.
* On the secondary metrics, relevant-experience schemas were **worse** than irrelevant-source schemas (TTT, probe).
* The regime is near the floor: in 36 ticks with ≤ 4 model calls, Haiku's predictive models do not beat persistence
  on average in any arm (AC ≈ 1.0–1.04; pilot on training families 0.91–1.11). Learning speed cannot differ much
  when almost no learning happens; a positive control (an arm known to learn faster) is missing — the hand-written
  generic program (0.972) is the closest thing and shows the protocol can register a few-percent gain.
* Consolidation was brittle: 2 of 3 pipeline versions' proposals failed admission (version 1: 0 of 8 admitted);
  16 of 67 consolidation replies (24%) hit the 8,000-token output limit and contained no program (model calls
  in evaluation: 11 of 960).
* The control score (secondary) is negative for every arm, including the best observed design setting (−0.058): the
  36-tick models are not good enough to choose settings.

## 6. Limitations

* **Generator vocabulary.** The training and validation families were written by the same people; `scm_delay_gate`
  composes exactly the training generator's delay and gate blocks. A positive transfer result here could have meant
  "the schemas encode the generator's motif vocabulary". The null result makes this moot for these data, but the risk
  stands for any future positive result. What would rule it out: transfer to worlds written independently (another
  team's simulator, or recorded real systems), schemas whose bindings are checked against `truth()` by the
  experimenter only after the fact (do the bound roles match real delays/gates?), and a library whose gain survives
  removal of the families sharing a motif block with the training set. Only `tech_pipeline` (an independently
  written engine) partially addresses it, and there the experienced arms were no better (AC 1.015 vs 1.004).
* One stochastic Haiku run per arm and world (no temperature control): model-sampling noise is within-pair noise.
* The exploration design is fixed: schemas could only help modelling, not the choice of experiments.
* Scale: 5 schemas, 12 (22) training worlds, 36-tick episodes, 4 calls. A longer horizon or more calls might lift
  the models off the persistence floor; this was not tested.
* The consolidation stage was revised once after seeing training-stage results (Amendment 2). No evaluation episode
  had been run, and the evaluation seeds were never used to tune anything; the val families were run before only with
  scripted programs on two plumbing seeds (1,009,001/2).
* The admission bar ("better than persistence" on 14 ticks of two worlds) is weak evidence; the schemas' margins
  were small.

## 7. Cost (session ledger, run ids starting `p3x_gml_cru`)

| stage | calls | USD |
|---|---|---|
| pilot (6 fresh episodes, training families) | 24 | 0.0430 |
| aborted training v1 (exp 5 + ctrl 7 complete worlds, plus the world in progress when stopped) | 62 | 0.1167 |
| training v2: exp (12 worlds) / ctrl (22 worlds) | 75 / 128 | 0.2459 / 0.3436 |
| evaluation: fresh / exp2 / exp6 / exp12 / ctrl12 | 192 each | 0.3260 / 0.4620 / 0.6317 / 0.6275 / 0.6234 |
| **total** | **1,249** | **3.4199** |

All calls claude-haiku-5-5 through the session's `GuardedChat` (group `p3x_gml_cru`, cap $5.00); no
`BudgetExceeded`. Check:
`python -c "import json;print(sum(float(json.loads(l).get('cost_usd') or 0) for l in open('/home/user/carc/session/ledger.jsonl') if json.loads(l).get('run_id','').startswith('p3x_gml_cru')))"`.

## 8. Reproduce

```bash
PY=/home/user/carc/venv/bin/python; cd /home/user/agentrs/swm
uv pip install --python $PY numpy==2.5.4 pyyaml; uv pip install --python $PY --no-deps -e /home/user/agentrs/crucible
PYTHONPATH=src $PY -m pytest -q tests/swm2/gml_cru                         # 12 passed
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py plumbing               # $0, scripted model, every stage
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py pilot --n 6            # paid
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py train --kind exp       # paid, 12 worlds
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py train --kind ctrl      # paid, 12 worlds
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py train --kind ctrl --match   # paid, top-up to |exp12|
PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py eval --n 12 --workers 8     # paid, 240 episodes
PYTHONPATH=src $PY experiments/swm3/gml_cru/analyze.py                    # summary.json + tables above
PYTHONPATH=src $PY experiments/swm3/gml_cru/exploratory_schema_only.py    # $0
```

The analysis and the exploratory script re-derive every number here from `eval/records.jsonl` and the libraries;
re-running the paid stages draws new Haiku samples (no seed control), so their numbers will differ.

## 9. Files

* Package `swm/src/swm2/gml_cru/` (worlds, sandbox, metrics, prompts, schemas, agent, experimenter, runner, stats, llm);
  tests `swm/tests/swm2/gml_cru/test_gml_cru.py`; driver, analysis, exploratory script in
  `swm/experiments/swm3/gml_cru/`.
* `results/swm3/gml_cru/`: PREREG.md, RESULTS.md, summary.json, exploratory_schema_only.json; `pilot/`, `train/{exp,ctrl}/`,
  `eval/` (count-only episode records); `artifacts/` (schema libraries `library_exp.json`, `library_ctrl.json`,
  `library_ctrl_matched.json`, and every agent's model programs and consolidation proposals); `aborted_v1/` (the
  aborted first training run); `plumbing/` ($0 run).
