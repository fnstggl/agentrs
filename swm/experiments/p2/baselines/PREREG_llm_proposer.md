# Pre-registration: LLM proposer on one SLB dev stream (run `p2dev_wm_llmbase`, optional item)

Written 2026-12-10 00:37 UTC, before any proposer call. Code: `experiments/p2/baselines/llm_proposer_dev.py`.

* Stream: `retail_l1/slb_chain_b1r1_swm_ds_s0` (SLB dev, primary run; extracted with `swm2.wm.extract_slb`).
  Chosen because it is not banking_l1 (no tuning near the gift-card rule) and its effect fields are where the
  enumerative model is weakest.
* Runs: (a) world model with the enumerative proposer only; (b) the same plus `LLMProposer` (ds-flash, thinking
  off, temperature 0, JSON mode, max 1500 output tokens, k=4 hypotheses per call), called only on
  `mispredicted` events of >= 2 bits, in stream order, after the enumerative proposer, at most 40 calls.
  Prequential, reward revealed at episode end. Programs run only in `swm2.sandbox`.
* Reported: calls, hypotheses proposed (rules / programs), invalid at parse, admission-gate pass rate, accepted
  hypotheses alive at the end, slots where an LLM hypothesis was among the top 2, and prequential accuracy /
  log-loss (nats, floor 1e-3) / Brier / ECE overall and per group for (a) and (b). One run, no re-runs.
* Budget: this process's share $0.15 within the run cap $0.60 of `p2dev_wm_llmbase`; no calls in DeepSeek peak
  hours (the proposer then stops and the run completes without it).
