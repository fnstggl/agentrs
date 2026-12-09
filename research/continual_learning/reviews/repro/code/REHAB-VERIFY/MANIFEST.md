# REHAB-VERIFY manifest (registered before any rerun; 2026-12-08T23:45:02Z)

Reviewer REHAB-VERIFY (built nothing in CAM-rehab). Question: do the headline claims of REHAB-A (cam_rehab/A/RESULTS.md)
and REHAB-B (cam_rehab/B/RESULTS.md) reproduce (a) with the builders' unmodified code on FRESH seeds never used by the
builders and (b) under independent re-analysis / re-implementation of the measurement?

git HEAD at registration: 8ec96679787b9f4cdf84384eb5e07d33479ea04a. Builder code is uncommitted on top of it; identified by sha256
(first 16 hex): a1_lifetime 6f399b901877008b, a2_usefulness 43aeb36897690af7,
a4_ablation 0a648e970f4041f9, agents 9c78d4fa6d1cdbb5,
learner a2062fda86155716, envs 606257e570e329f9,
exp_b1 d5d74aebf6acb880, exp_b2 5bf3012bf2db1ccb,
exp_b4 c5d5e8b30d6a4491, exp_b5 9a515be5447414f1,
operator 1d339bdf18661724, camsim af1b40455a56f720.

## Builder-code reruns (fresh seeds; outputs in out/A, out/B; builder files untouched)
| exp | seeds (builder used) | fresh seeds here | refutation criterion (pre-stated) |
|---|---|---|---|
| A1 sparse | 0,1,2 | 3,4,5 | LCL share of exp. step length outside [80, 95] %; any decision with alpha > 0; core stable-rank end/start > 0.5; any warm-start first promotion that a carried baseline would NOT refuse |
| A1 informative | 0,1,2 | 3,4 | same promotion counterfactual; stable rank ratio > 0.5 |
| A2 | 0-4 | 5-9 | parametric-frozen CI includes 0 or has mean < 0.4; parametric-retrieval CI excludes 0 (either sign); combined-parametric CI excludes 0 positive; cam_live learned-ordinary CI includes 0 |
| A4 | 0,1,2 (17 cells) | 3,4,5 (10 cells) | remove:trunk Δ norm. return CI includes 0; any core/tokenizer/feature-map/aux-head intervention with a CI excluding 0 on Δ norm. return |
| B1 | 0,1,2 | 3,4,5 | governed != raw (any entry), bypasses > 0 in governed mode, census detects != 6 ungoverned paths, any rejected tx not restored bitwise |
| B2 sparse (cam, gate_info, gate_gradnorm) | 0-4 | 5,6,7 | gate_info skip fraction outside [0.6, 0.85]; gate_info - cam final KL > +0.005 (a loss of > 10 % of the learning gain); gate_gradnorm not worse than gate_info |
| B4 (cam, frozen, destructive, aggressive) | 0,1,2 | 3,4,5 | lineage gate promotes any degraded attempt; any false block in the frozen control |
| B5 | 0,1,2 | 3,4,5 | any restored prediction or digest not bitwise equal; restart != never-restarted twin |

## Independent re-analysis / re-implementation (own code in this directory, never importing builder analysis code)
- A1: LCL step-length share, alpha = 0 fraction, promotion counterfactual from raw logs (updates/decisions/promotions
  .jsonl) with own code; stable rank recomputed from saved weights (agent_final.pt) with own SVD.
- A2/A4: paired differences, t-intervals, sign/permutation tests from raw result.json with own code; pooled
  builder + fresh seeds.
- B1: own full-state digest (all parameters, ALL buffers incl. non-persistent, optimiser state, torch/python/numpy RNGs)
  independent of the operator's registry; own adversarial write paths against the operator.
- B2: own recomputation of skip fraction / paired differences from raw updates.jsonl + metrics; equivalence margin
  relative to the learning gain.
- B4: own recomputation of gate decisions vs ground truth from raw rows; own implementation of CAM's gate rule on
  AUDIT-1's published table.
- B5: own fresh-process load + digest of restored state.
- Audits: blob SHAs of camlive_c8db8c48a vs git (done: 23/23), FAITHFULNESS spot checks against c8db8c48a, leakage
  (learner-visible payloads, eval/train stream overlap), private-seed formula.

Budget: <= ~4 CPU-hours on CPUs 53, 96 (1 thread). Deviations will be appended below.

## Deviations
1. Process count: REHAB-A's harness runs an evaluator parent and a spawned learner child; both were pinned to the same
   CPU and alternate (never both busy). Short (< 30 s) analysis processes were run on 53 / 96 while the lanes ran, so
   for seconds at a time 3 processes were alive on the 2 CPUs.
2. A4: 10 of the builder's 17 cells (full incl. its 12 resets, remove:trunk, freeze:trunk, freeze/remove:core_blocks,
   freeze:tokenizer, freeze:feature_map, remove:world, remove:transition, remove:fast_prior) to stay in budget.
3. A1 informative arm: 2 fresh seeds (3, 4) instead of 3.
4. Independent B1 deep-digest checks on 1 seed (3) instead of 2, for budget.
5. The first version of the generic deep digest (indep_b1.py `deep_digest`) attributed shared objects to the first
   path reaching them; this produced spurious "differences" in leak_a (2 store leaves) and in the B1 stress check
   (AdamW betas tuple identity after a deep-copy restore). Fixed (every occurrence hashed, `_mnames` id cache skipped);
   both checks rerun; v1 outputs kept as out/leak_a_v1_aliasing_artifact.json and out/indep_b1_v1_seen_set_digest.json.
6. CPU use: lanes 23:45-01:21 UTC on 53 and 96 (~191 CPU-min) + final independent checks (~20 CPU-min): ~3.5 CPU-hours.
