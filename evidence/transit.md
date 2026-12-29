# Learning a clock from earlier programs

[Plan and code frozen before evaluation](https://github.com/fnstggl/agentrs/blob/379cce9343c163a2d87a54bdb52ba09975256c7e/evidence/transit_plan.md) · [Program search](transit.cjs) · [Environment](transit_panel.cjs) · [Contrasts](transit_results.json) · [Audit](transit_audit.json)

**Transfer passed. The extra complexity failed its stronger test.** All 96 new computations had a shape unavailable in previous investigations. Of their 384 paths to inputs, 254 had never appeared in that history. Eight estimated programs let the learner recover all four delays on 69 of 96 targets before its first active question versus 1 with no memory. The previous system supplied 29 possible features. Here a small state machine reads a sequence of edges to predict the time of each input. This is program induction in a supplied language.

| Memory | Mean error at 8–10 | 8 | 9 | 10 | 12 | Graph at 12 refit at 32 |
|---|---:|---:|---:|---:|---:|---:|
| None | .18063 | .31241 | .15948 | .07001 | .04117 | .03331 |
| Previous 29 partitions | .13307 | .22533 | .11762 | .05625 | .02947 | .02113 |
| Exact path lookup | .11301 | .18724 | .10112 | .05068 | .02021 | .01791 |
| Additive clock | .11723 | .16968 | .12430 | .05771 | .02566 | .02305 |
| Invertible clock | .06888 | .09023 | .07649 | .03993 | .01882 | .01629 |
| General clock, first two donors | .16307 | .24863 | .14091 | .09967 | .02047 | .01731 |
| General clock, crossed timings | .19646 | .31820 | .18415 | .08705 | .03053 | .02738 |
| General clock, no-memory questions | .04772 | .05840 | .03879 | .04597 | .04677 | .02952 |
| General clock, own questions | **.03993** | .05840 | .03597 | .02543 | .02137 | .01906 |

The early reduction against no memory was .14070 [.11071, .17870] or 77.9%. Versus lookup it was .07308 [.05325, .09432]. At nine rows it beat no memory at ten by .03404 [.01267, .05942]. The 12-row graph retained an advantage over no memory after common 32-row refitting of .01425 [.00312, .02813]. There was no consistent late advantage over the best cheap controls. Intervals are pointwise paired bootstrap by history.

**What caused the gain?** Holding the measured rows fixed still gave .13291 [.10223, .17086] early. The additional benefit of choosing different rows was .00778 [−.00026, .01890]. Scrambling which paths produced which outcomes eliminated the advantage. Much of the benefit is information carried by a learned prior. On unrelated clocks, the effect vs no memory was −.01589 [−.03743, .00456]. Transfer when there is no shared relationship is unsupported.

**Why the larger search failed its rule.** It beat invertible transitions by .07571 on saturating clocks, but lost by .01781 on reversible clocks. Averaging hides the cost of estimating transitions that need never be considered in a simpler world. Compare the evidence for the two explanations before committing to either.

## Cost and checks

Each arm has 256 component observations at the target before 8–12 composition measurements. A history cost 2,144 prior observations, including eight searches over 576 graphs times 81 timing choices after the first purchase. The target has 960 graphs and 81 timing choices. Our general search also scores 1,594,323 transition programs on 32 paths. The invertible model scores 3,888. No-memory inference requires no donors. A saving of one question would need 2,144 such targets to offset donor observations alone, assuming complete reuse at constant quality. The study does not observe that many reuses. All-in efficiency is unproved. Summed worker elapsed times in seconds were 495 for donors, 480 for all memory methods and 249 for both target conditions including all counterfactuals, with caches shared within each task. This excludes pilots, checks and further exploration.

After following the plan, run node transit_check.cjs on the 24 raw files in numeric order with stdout in transit_check.jsonl, then python audit_transit.py. The [checker](transit_check.cjs) replayed one donor per history, verified unseen shapes and fixed offers, recalculated target observations with independent branch evaluation, and recomputed every sequential and common refit via a separate affine solve. 36,864 numerical checks passed with maximum discrepancy below 1.4e−15. [Python](audit_transit.py) checked paired contrasts. Checks share simulation inputs and component estimation.

[Exploratory solver](compress.cjs) branches only on transitions actually encountered and sums over unused states. Running node compress.cjs produced [diagnostics](compressed.jsonl). Across all histories the minimum error and number of optimal programs matched enumeration. Maximum log evidence discrepancy was .000042 or less. This search omits low-likelihood branches and fills unused states by sampling. Agreement on the normalizer does not establish equal deployment quality.
