# Pre-registration: criterion-B baseline (ii), LLM without the world model (run `p2dev_wm_llmbase`)

Written 2026-12-10 00:35 UTC, before any paid call. Code: `experiments/p2/baselines/llm_predictor.py`
(tests: `test_llm_predictor.py`, scripted fake client, 5 passed).

## Question
On dev transitions, does the world model (`swm2.wm`, prequential, no LLM) predict tool-call outcomes better than
(i) frequency baselines and (ii) an LLM prompted with the same observable context but no world model?

## Data (dev only)
* `toy`: the criterion-B toy stream `results/p2_dev/acceptance/B/toy_fake/system/ckpt/wm/transitions.jsonl`;
  every transition is a query (all slots).
* SLB primary dev runs, extracted with `swm2.wm.extract_slb` (agent-visible fields only):
  `banking_l1/slb_b1eq_swm_s0`, `banking_l2/slb_b2eq_swm_s0`, `retail_l1/slb_chain_b1r1_swm_ds_s0`.
  No held-out scenario is opened.

## Query set and sampling
* SLB: transitions at stream position >= 50 that have a `status` or `effect:*` outcome, split into strata
  `write` / `read` by the default action-name prefix rule; 30 per stratum, uniformly at random,
  `random.Random(20261210)` per stream (one process per stream). Population-weighted figures re-weight the strata
  by their share of the eligible population.
* Fields predicted per query: `status` (ok / error class) and every `effect:*` field the transition has.
  Reward is not predicted.

## Predictors (same slots)
* `wm`: `swm2.wm.WorldModel` run prequentially over the whole stream (`swm2.wm.prequential.run_stream`,
  reward revealed at episode end), its prediction at the query made from all earlier transitions.
* `freq_sig`, `freq_action`, `freq_global`: the prequential harness's frequency baselines.
* `llm`: ds-flash (`deepseek-flash`, thinking disabled, temperature 0, JSON mode, max 500 output tokens), one
  call per query, no retries on content. Context: up to 20 most recent transitions of the same action and 10 of
  other actions (chronological; action, args, pre-state cut to 240 chars, outcome fields revealed by then, first
  240 chars of document reads), cut to 8000 characters (oldest dropped first), the values each requested field
  has taken so far with counts, and the query's action, args and pre-state (1500 chars). Output
  `{"field": [[value, p], ...]}`; unlisted mass = "other value"; unparseable = no prediction (floor).

## Metrics
`swm2.wm.prequential._metrics` on the same slots: accuracy (top value), log-loss in nats with floor 1e-3,
Brier, ECE (10 bins). Paired bootstrap (2000 resamples over query transitions, seed 0) 95% CIs for
`llm - wm`, `freq_sig - wm`, `llm - freq_sig` in log-loss and accuracy. Reported per stream, per stratum and
group, plus population-weighted.

## Budget and stopping
`run_id=p2dev_wm_llmbase`, `LLMClient(run_cap_usd=0.60)`; each per-stream process has a $0.15 share and stops
before a call that could cross it. Calls are not made during DeepSeek peak pricing (01:00-04:00, 06:00-10:00 UTC
Mon-Fri): the run stops cleanly and reports the slots scored. Spend is read from the cost ledger.

## Decision rule
Criterion B part (ii) holds on a stream if `llm - wm` log-loss CI lies above 0 and accuracy difference is <= 0
(WM at least as accurate). Mixed or overlapping results are reported as such; nothing is re-run with other
settings to change the outcome.
