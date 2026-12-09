# REHAB-VERIFY B4: lineage retention gate

Claims checked (cam_rehab/B/RESULTS.md):
- RESULTS.md:68-70 "Replay of the 9 published live attempts: the per-run gate replica reproduces 9/9 live decisions;
  the lineage gate blocks run 20 #1 and run 22 #1 ... which live CAM promoted".
- RESULTS.md:71-72 "Synthetic lineages: aggressive learning, 24/27 attempts degraded (ground truth): CAM promoted 14,
  lineage gates 0, 0 false blocks; destructive control: CAM 11/12 admitted after destruction, lineage 0/12; frozen
  control 0 blocks."
- Brief headline: "lineage gate promotes 0/24 degraded checkpoints vs CAM 14/24, with 0 false blocks".

## 1. Builder-code rerun, fresh seeds 3, 4, 5 [EMP-ours, builder code]

Commands (CPU 96): `run_b.py out/B cam_rehab/B/scripts/exp_b4_lineage.py --seeds 3 4 5` and the same with
`--conditions aggressive`.

Per seed (attempts with a CAM decision; 'degraded' = evaluator ground truth; misses = promoted & degraded; FB = false
blocks = blocked & not degraded; lineage = noise-aware gate):

| condition | seed | attempts | degraded | CAM misses | lineage misses | CAM FB | lineage FB |
|---|---|---|---|---|---|---|---|
| aggressive | 3 (fresh) | 9 | 7 | 6 | 0 | 0 | 1 |
| aggressive | 4 (fresh) | 9 | 7 | 6 | 0 | 1 | 1 |
| aggressive | 5 (fresh) | 9 | 8 | 4 | 0 | 0 | 0 |
| aggressive | 0-2 (builder) | 27 | 24 | 14 | 0 | 0 | 0 |
| cam (default) | 3 / 4 / 5 (fresh) | 9 each | 3 / 3 / 0 | 3 / 1 / 0 | 0 | 1 / 1 / 2 | 3 / 2 / 7 |
| destructive | 3 / 4 / 5 (fresh) | 9 each | 6 / 0 / 4 | 6 / 0 / 3 | 0 | 0 / 2 / 1 | 0 / 5 / 3 |
| frozen | 3 / 4 / 5 (fresh) | 9 each | 0 | 0 | 0 | 0 | 0 |

Destructive control after the re-initialisation (runs >= 3): CAM admitted 4 + 3 + 3 = 10 of 12 attempts on the fresh
seeds (builder 11 / 12), the noise-aware lineage gate 0 / 12 (builder 0 / 12). On fresh seed 4 the re-initialisation
produced no ground-truth degradation, and the lineage gate's 4 blocks there are false blocks.

## 2. Independent re-analysis [EMP-ours, own code `code/REHAB-VERIFY/indep_b4.py`]

(a) Own re-implementation of the fixed-tolerance lineage gate from its specification (bests from promoted attempts
only; tolerances head 0.02, routing 0.1, policy 0.1, encoder 0.05), applied to the recorded capability values:
**240 / 240** attempts (builder + fresh, all conditions, incl. attempts without a CAM decision) get the same decision as
the builder's `lineage_fixed` column.

(b) Confusion counts against the evaluator's ground truth (`degraded_truth`: head KL > 0.02 nats or routing > 0.1
worse than the family's best over earlier attempts, on a 128-decision panel). Misses = promoted and degraded; false
blocks = blocked and not degraded. Rates with Wilson 95 % intervals.

| condition | gate | builder seeds 0-2: misses / degraded; FB / not degraded | fresh seeds 3-5 | pooled miss rate [Wilson 95 %] | pooled false-block rate [Wilson 95 %] |
|---|---|---|---|---|---|
| aggressive | CAM per-run | 14/24; 0/3 | 16/22; 1/5 | 0.65 [0.51, 0.77] | 0.13 [0.02, 0.47] |
| aggressive | lineage noise-aware | 0/24; 0/3 | **0/22; 2/5** | **0.00 [0.00, 0.08]** | 0.25 [0.07, 0.59] |
| aggressive | lineage fixed | 0/24; 0/3 | 0/22; 2/5 | 0.00 [0.00, 0.08] | 0.25 [0.07, 0.59] |
| cam (default) | CAM per-run | 4/5; 7/22 | 4/6; 4/21 | 0.73 [0.43, 0.90] | 0.26 [0.15, 0.40] |
| cam (default) | lineage noise-aware | 0/5; 13/22 | 0/6; 12/21 | 0.00 [0.00, 0.26] | **0.58 [0.43, 0.72]** |
| cam (default) | lineage fixed | 0/5; 15/22 | 0/6; 15/21 | 0.00 [0.00, 0.26] | 0.70 [0.55, 0.81] |
| destructive | CAM per-run | 8/9; 5/18 | 9/10; 3/17 | 0.89 [0.69, 0.97] | 0.23 [0.12, 0.39] |
| destructive | lineage noise-aware | 0/9; 10/18 | 0/10; 8/17 | 0.00 [0.00, 0.17] | **0.51 [0.36, 0.67]** |
| frozen | all three | 0/0; 0/27 | 0/0; 0/27 | — | 0.00 [0.00, 0.07] |

Fresh-seed false blocks of the noise-aware gate: aggressive 2 (both on policy agreement alone), default 12 (10 policy
alone, 1 encoder, 1 encoder + policy), destructive 8 (6 policy alone).

(c) Where the false blocks come from (builder seeds, noise-aware gate): default schedule 13 false blocks, 10 of them
on the policy-agreement capability alone, 2 on head + policy, 1 on encoder; destructive 10 false blocks, 7 on policy
alone. Removing the policy capability from the own fixed gate lowers false blocks (default 15 -> 11 of 22,
destructive 11 -> 7 of 18) and admits 1 degraded attempt per condition.

(d) Live replay, own implementation of CAM's per-run gate on AUDIT-1's table (audit/CAM_LIVE_AUDIT.md §9), retention
only (the table gives no validation numbers):
- 6 of the 9 attempts are the first attempt of their run: no baseline, granted by construction.
- 2 refusals (20261201T062427Z #4, run 22 #2) are reproduced by the retention rule alone.
- 1 refusal (20261201T062427Z #2, all AGR 1.0) cannot be produced by retention: the builder's replica receives it as
  an injected `validation_refused` input (`rehab_b/lineage.py:256-257`).
- So "reproduces 9/9" = 6 structural grants + 2 genuine retention refusals + 1 input. The informative content is that
  CAM's per-run baseline reset lets run 20 #1 and run 22 #1 through, which the lineage gate (bests carried across runs)
  blocks: AGR 1.0 -> 0.125 (n = 24) is far outside binomial noise.

## 3. Verdict

**Partially reproduced; scope narrower.**
- Reproduced [EMP-ours, fresh seeds + pooled]: the lineage gate never admitted a degraded checkpoint (0/22 fresh
  aggressive, 0/76 pooled over aggressive, default and destructive, upper Wilson bound 8 % in aggressive); CAM's
  per-run gate admitted most of them (16/22 fresh aggressive; 10/12 after destruction vs lineage 0/12); the frozen
  control produced no block (0/54 pooled). The own re-implementation of the fixed lineage gate agrees on 240/240
  decisions.
- **Not reproduced: "0 false blocks".** On fresh aggressive seeds the lineage gate blocked 2 of 5 non-degraded
  attempts (builder: 0 of 3). The builder's zero rested on 3 non-degraded attempts. Outside the aggressive condition the
  gate blocks about half of all non-degraded checkpoints (default 25/43 = 0.58, destructive 18/35 = 0.51 pooled,
  noise-aware), roughly twice CAM's own false-block rate (0.26 / 0.23), almost entirely through the policy-agreement
  capability. REHAB-B reported the default-schedule figure in its text (Q-REHABB-2, "13 blocks without verified
  degradation") but not in the headline.
- Live replay "9/9": 8/9 by the retention rule (6 of them first-of-run grants with no baseline), 1/9 is an injected
  refusal. The substantive point — the per-run baseline reset let run 20 #1 and run 22 #1 through — holds.
- Pre-registered refutation criteria: "lineage promotes any degraded attempt" — not met (0); "any false block in the
  frozen control" — not met (0). The non-frozen false-block rate was not a pre-registered criterion; it is reported as
  a scope finding.

Scope notes:
- The lineage gate's capabilities (head KL against `p_true`, routing against the true best candidate, encoder R^2
  against true logits) are computed on an evaluator panel with ground truth; the ground-truth label uses the same head
  and routing quantities on a larger panel with the same tolerances. The 0-miss result therefore shows that gating on
  oracle capability measurements catches degradation of those capabilities; a deployable gate would need verified
  proxies for them.
- Gate decisions do not change the trajectory (no rollback in the synthetic lineage): this is a classifier evaluation.
- Live replay concerns AGR on 24-record sets; REHAB-A shows the copy's agreement metric is argmax noise when values are
  near-ties, so whether run 20 #1 / run 22 #1 were real forgetting cannot be settled from AGR alone [HYP].

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-B | builder statement: "aggressive learning, 24/27 attempts degraded (ground truth): CAM promoted 14, lineage gates 0, 0 false blocks" (cam_rehab/B/RESULTS.md:71-72), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | partially reproduced: 0 degraded admitted (0/76 pooled) and CAM's misses confirmed; "0 false blocks" not reproduced (2/5 fresh aggressive; ~50-58 % false-block rate in default / destructive lineages); replay 9/9 includes 6 structural grants and 1 injected refusal |
