# Preregistration: can a learner find an experiment whose value only shows later, without gambling when it does not know?

Written 2026-12-27 08:37 UTC. Known: development seed 0. Confirmatory: seeds 1 to 6, new code version; no run of rule 7 on these seeds exists. (Runs of the older rules on seed 0 only.)

**Problem (`decide.Twins`).** Three units of budget. Peeking gives a weak reading at once (loss about 0.70). A key, then a lens, then a reading gives nearly everything (0.02 to 0.09), but key and lens alone show nothing. A visible sign says which key fits. Twin problems are equal except for the sign. In the arm `noclue` the sign is missing: then betting on a key wins half the time and loses much on average (about 1.15), and the best safe plan is peeking.

**Rule under test (7).** Two heads with separate jobs. The exploring head is pushed towards what turned out best in each forked problem and only produces practice histories. The deciding head predicts the distribution of returns, and the action with the highest expected return is taken; it also finishes the branches. The rule was found by diagnosis on seed 0 (ledger V10, fourth continuation) after four rules had failed.

| Claim | Comparison (mean loss over 600 own problems per seed) | Decision | Expectation |
|---|---|---|---|
| learned plan beats the best one-step plan | `full7` against the better of exact one-step choice and peeking | 95% interval above 0, mean at least 0.3 | SUPPORTED |
| needs complete returns | `myopic7` (outcomes judged at once) minus `full7` | same | SUPPORTED |
| needs true outcomes | `shuffled7` (returns of other actions) minus `full7` | same | SUPPORTED |
| does not gamble when the sign is missing | `noclue7` minus peeking | whole interval below 0.05 | SUPPORTED |
| one head for exploring and deciding gambles | `noclue` (old rule) minus `noclue7` | interval above 0, mean at least 0.3 | SUPPORTED |

Unit: training seed (6). Code: `evidence.claim_credit`. All runs: 250 rounds, same network size, same practice for reading evidence, same partly led starts in every arm.

**Reported without a test:** 1, 2 and 4 recurrent passes at test time; networks trained with one pass (`once7`), with one pass through twice as many layers (`untied7`, equal computation) and with four passes (`fourfold7`), seed 0 to 2.

**Not claimed.** The problem is small and built for this question; reading practice uses partly privileged histories; the principle of separating exploration from evaluation is known in reinforcement learning and is not a discovery of the learner. No transfer to real purchases of data is implied; that is a separate experiment.

**Continued** in `PREREG_BOUND.md` (new seeds) after the cause of the failure was found (ledger V36). The decisions above stand.
