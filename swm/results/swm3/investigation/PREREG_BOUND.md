# Preregistration: the delayed plan is learned once the network can tie an action to a sign

Written 2026-12-27 23:51 UTC. Known: ledger V30 and V36; development seeds 0 to 6 of the old network and seeds 1 and 2 of the new one (0.018, 0.097). Confirmatory: **seeds 11 to 18**, never used by any arm.

**Problem, rule, length, practice:** as in `PREREG_CREDIT.md` (`decide.Twins`, rule 7, 250 rounds, 600 own problems per seed). Only the network differs.

**Networks.** `full7`: the old one (197796 weights). `bound7`: action features times a summary of the situation, before values and preferences are read off. `summed7`: the same two maps and the same number of weights, added and passed through a nonlinearity instead of multiplied.

| Claim | Comparison (mean loss per seed) | Decision | Expectation |
|---|---|---|---|
| learned plan beats the best one-step plan | better of exact one-step choice and peeking, minus `bound7` | mean at least 0.3, 95% interval above 0 | SUPPORTED |
| products of action and situation are what it took | `full7` minus `bound7` | same | SUPPORTED |
| as many weights with sums do not do it | `summed7` minus `bound7` | same | uncertain: a nonlinear sum can imitate a product |
| needs complete returns | `myopicbound7` minus `bound7` | same | SUPPORTED |
| needs true outcomes | `shuffledbound7` minus `bound7` | same | SUPPORTED |
| does not gamble when the sign is missing | `nocluebound7` minus peeking | whole interval below 0.05 | SUPPORTED; this time by a learner that takes the path when the sign is there |

Unit: training seed (8). UNSUPPORTED if the upper end is below the margin, else INCONCLUSIVE. Code: `evidence.claim_bound`. Refused: other lengths, one set of weights or results under two names, control networks of another size.

**Knowledge given by a person (Claude):** the rule, the network and its repair, the reading practice with partly privileged histories. **Learned:** the plan.

**What a positive result would mean, and what not.** A learner can find an experiment whose value shows only two steps later from complete returns, if its network can represent what the value depends on. The problem is small and made for this question.

## Freeze (2026-12-27 23:51 UTC, before the first confirmatory run)

Code: export `7887796c9d0c`, queue `queue_bound.txt`, worker 14.
