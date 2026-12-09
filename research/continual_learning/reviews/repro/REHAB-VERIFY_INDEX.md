# REHAB-VERIFY index — independent verification of the CAM-rehabilitation headline claims (DIRECTIVE Part 5 §33, Part 6)

Reviewer: REHAB-VERIFY (session 2; built nothing in CAM-rehab). CPUs 53 and 96, 1 BLAS / torch thread per process,
2026-12-08 23:40 – 2026-12-09 ~01:45 UTC. Pre-registration: `code/REHAB-VERIFY/MANIFEST.md` (23:45 UTC, before any run).

Method per claim: (a) **builder-code rerun** — REHAB-A / REHAB-B scripts unmodified, on seeds the builders never ran;
outputs redirected (REHAB-A: the builders' own `CAMREHAB_RESULTS` switch; REHAB-B: `code/REHAB-VERIFY/run_b.py`, which only
re-points `rehab_b.runutil.RESULTS` before executing the script); REHAB-A's evaluator parent and learner child processes
both pinned to one CPU (they alternate). (b) **independent re-analysis / re-implementation** — own code in
`code/REHAB-VERIFY/` that never imports the builders' analysis code: raw-log parsing, own stable rank from saved
weights, own CAM-gate and lineage-gate implementations, own deep state digest independent of the operator registry,
own adversarial write paths, own fresh-process loader, own statistics (t-intervals, exact sign-flip tests, Wilson).
Reusing builder scripts tests reproducibility, not implementation correctness; the distinction is kept in every report.
Environment: Python 3.12.16, numpy 2.5.4, scipy 1.18.1, torch 2.14.1+cpu (env.json in every output cell).

| claim | report | verdict | (a) builder-code rerun | (b) independent | CPU-min |
|---|---|---|---|---|---|
| A1 failure signature | `REHAB-VERIFY_A1.md` | **reproduced; scope narrower** | fresh sparse 3-5: LCL share 86.4 % [86.1, 86.7], alpha 0 in 100 %, stable rank 0.32 [0.26, 0.38], 5/5 warm-start promotions refused; informative 3-4 reproduced | own log parse, own SVD stable rank from saved weights (zero-init matrices handled), own CAM-gate counterfactual (2 rules): ~half of refusals are agreement noise on near-tied values | ~40 |
| A2 decision usefulness | `REHAB-VERIFY_A2.md` | **partially reproduced** | fresh families 5-9: parametric > frozen +0.34 [0.10, 0.57] (builder +0.94); parametric < retrieval -0.30 [-0.56, -0.03]; combined > parametric +0.19 [0.07, 0.31] (= retrieval); withheld +0.08 [-0.06, 0.22] (builder +0.55) | own stats: raw-return effects agree (+0.12 vs +0.13), +0.94 inflated by per-seed normalisation; withholding tracks how often the betting test grants alpha | ~45 |
| A4 ablations | `REHAB-VERIFY_A4.md` | **partially reproduced** | fresh families 23-25, 10 cells: remove:trunk -0.26 [-1.10, 0.58] (builder -0.46 [-0.54, -0.37]); no core / tokenizer / feature-map / aux-head effect | own stats; pooled n = 6 trunk -0.36 [-0.61, -0.11]; trunk ranking -0.32 [-0.40, -0.24]; null CIs bound core > -0.32, tokenizer > -0.13 vs gain 0.55 | ~53 |
| B1 unified operator | `REHAB-VERIFY_B1.md` | **reproduced** | fresh 3-5: bitwise 334 entries, 0 bypasses, 618/618 restored, 6/6 census paths, center_belief caught | own deep digest independent of the registry: 0/3,667 leaves differ; 191/191 own-schedule rollbacks exact; own bypasses 10/12 detected (unsealed RNG, mode flag not covered) | ~20 |
| B2 information gating | `REHAB-VERIFY_B2.md` | **reproduced; scope narrower** | fresh 5-7: skip 0.85 / 0.62 / 0.84; gate_info worse than ungated on 3/3 (+0.0003 / +0.0044 / +0.0075); gradnorm worse than gate_info 3/3 | own recount from updates.jsonl; pooled n = 8: skip 0.75 [0.64, 0.85]; gate_info - cam +0.0019 [-0.0008, 0.0046] (<= 8 % of gain); gradnorm - gate_info +0.0026 [0.0008, 0.0043], 8/8, p 0.008 | ~11 |
| B4 lineage gate | `REHAB-VERIFY_B4.md` | **partially reproduced** | fresh 3-5: lineage admits 0/22 degraded (CAM 16/22) but false-blocks 2/5 in aggressive; ~0.5 false-block rate in default / destructive | own fixed lineage gate 240/240 agreement; Wilson rates; own CAM-gate replay: 9/9 = 6 first-of-run + 2 genuine + 1 injected | ~14 |
| B5 fresh-process persistence | `REHAB-VERIFY_B5.md` | **reproduced** | fresh 3-5: predictions + digest bitwise, ulp refused, restart == twin except global torch RNG | own loader (clr.verify + by-name writes): byte-equal 6/6; KL gain +0.045 [0.021, 0.069] fresh; per-array sha256 catches ulp without sidecar | ~20 |
| faithfulness, leakage, seeds | `REHAB-VERIFY_AUDIT.md` | 23/23 blobs byte-identical; schedule spot checks faithful; no leak (empirical 5/5); all REHAB-A numbers on dev seeds | — | blob SHAs, git-show spot checks, deep-digest leakage + twin tests, stream overlap, payload keys | ~2 |

## Builder-versus-reviewer sign-off (DIRECTIVE Part 5 §33)

| claim | builder (REHAB-A / REHAB-B) | reviewer (REHAB-VERIFY) |
|---|---|---|
| A1 | builder statement: "per-decision LCL steps carry 87 % of step length ... authority alpha = 0 in 100 % of decisions, core stable rank falls to 0.31 ... every granted first promotion after a warm start would have been refused with a carried baseline" (cam_rehab/A/RESULTS.md:6-9), not re-signed — builders are no longer running | signed: reproduced on fresh seeds; refusals are CAM-gate behaviour, ~half agreement noise |
| A2 | builder statement: "+0.94 [0.57, 1.31] ... no better than kNN episodic retrieval (-0.06 [-0.45, 0.33]) ... betting gate withholds +0.55 [0.29, 0.81]" (cam_rehab/A/RESULTS.md:10-12), not re-signed — builders are no longer running | signed only for: parametric > frozen (smaller), parametric not better than retrieval (worse on fresh); NOT signed: "combined adds nothing", "+0.55 withheld" |
| A4 | builder statement: "Measurable contributions come from the decision path only ... removing it costs -0.46 [-0.54, -0.37]" (cam_rehab/A/RESULTS.md:219-225), not re-signed — builders are no longer running | signed for the null results (with stated power) and the trunk's ranking effect; trunk return effect signed as -0.36 [-0.61, -0.11] (pooled n = 6), not -0.46 |
| B1 | builder statement: "Governed CAM schedule == ungoverned schedule bitwise (334 entries, 3/3 seeds), 0 bypasses ... 618/618 rejected transactions restored the full state bitwise" (cam_rehab/B/RESULTS.md:16-22), not re-signed — builders are no longer running | signed (builder code + independent deep digest) |
| B2 | builder statement: "gate_info: skips 73% of updates, final KL unchanged (paired +0.0006 [-0.0024, 0.0036]) ... gate_gradnorm ... is worse" (cam_rehab/B/RESULTS.md:40-42), not re-signed — builders are no longer running | signed with narrower wording: "no detected loss; a cost < ~8 % of the learning gain not excluded" |
| B4 | builder statement: "aggressive learning ... CAM promoted 14, lineage gates 0, 0 false blocks ... the per-run gate replica reproduces 9/9 live decisions" (cam_rehab/B/RESULTS.md:68-72), not re-signed — builders are no longer running | signed: 0 degraded admitted; NOT signed: "0 false blocks" (2/5 fresh; ~0.5 rate outside aggressive) |
| B5 | builder statement: "all predictions and the full state digest bitwise equal; one-ulp corruption refused; world-head held-out KL improvement ... persists" (cam_rehab/B/RESULTS.md:80-83), not re-signed — builders are no longer running | signed (builder code + independent loader) |

## Cross-cutting findings
- Every builder-code rerun ran to completion and every builder analysis script reproduces the builders' own tables
  exactly from their raw files; the independent re-analyses agree with the builder analyses on identical inputs.
- What changed on fresh seeds is the science, not the code: REHAB-A's numbers are all on registered development seeds
  (`"sealed": 0`). On new families the A2 usefulness ordering becomes retrieval >= combined > parametric > frozen,
  the betting gate withholds little where it grants authority, and the trunk's -0.46 shrinks to -0.26 at n = 3.
  REHAB-B's engineering claims (B1, B5) reproduce exactly; its empirical gate claims (B2, B4) reproduce in direction
  with narrower wording.
- n = 3 builder contrasts cannot reach exact significance (min sign-flip p = 0.25); the t-intervals with 2 df that
  exclude 0 did not all survive fresh seeds. Recommendation: >= 6 seeds and sealed salts (clr.evalx.sealed) for any
  claim built upon.
- No evaluator-to-learner leak was found (code reading + empirical state digests + twin tests).

## Not done (budget / scope)
A3 (functional plasticity) and B3 / B6 were not rerun; A4 7 of 17 cells not rerun (lcl_attend, lcl_value, lcl_verified,
encoders, core_state, retention); A1 informative 2 instead of 3 fresh seeds; B2 dense regime and the scale_lr_info /
weight_targets / sgd / verified_only strategies not rerun; no sealed-salt rerun (fresh formula seeds used instead).

KB proposals: `REHAB-VERIFY_KB_ENTRIES.md`. Progress log: `REHAB-VERIFY_PROGRESS.md`.
