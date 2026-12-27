# Preregistration: an improver that edits its own search procedure and learns from what its edits bring

Registered 2026-12-27 11:04 UTC, before any of the lineages 1001 to 1008 was started. Known: one development lineage of an earlier design (`procedures_first_0.json`) and one of this design (seed 0, table at the end).

**What is edited (`swm2.investigation.procedure`).** Eight settings: when a hypothesis is believed (three thresholds, or a permutation test), how many steps a search takes, how many own discoveries are at hand, what is stored and after how much support. How far an edit goes is **not** among them: inside one life it has no effect, so selection could not act on it. *The settings and their ranges are written by Claude. The learner only chooses among them. This is selection of settings by own results, not invention of an algorithm.*

**One generation.** The improver makes six edited copies of itself (one to three edits in a row). All seven go through the same small world: two stages of experience, then new tasks. The one whose solutions hold best on rows it had kept back survives. Three generations.

| Lineage | Which copies are tried | Role |
|---|---|---|
| recursive | random edits of the survivor | self-editing without memory of its edits |
| frozen | random edits of I0; the best so far survives | the honest rival: as many trials on the same worlds, no recursion |
| drift | random edits; a random copy survives | change without selection |
| learned | the 6 of 100 random edits that the outcomes of this lineage's earlier edits make most promising | learns from the outcomes of its own changes |
| carried | the same, with the outcomes of four earlier lives in other worlds (72 edits; each earlier life already knew the ones before it) | experience in improving oneself |
| heir | random edits, starting from the procedure the last earlier life ended with | inherits the result without knowing what brought it |
| misled | carried, outcomes of the earlier lives exchanged among the copies of a generation | the experience must be true |

What learns from outcomes is a Gaussian process over differences between copy and parent with Thompson sampling: known Bayesian optimisation, put in by Claude. Every seed has earlier lives of its own (R000008/F25). What the eight units do share are the held-out tables (48 columns from 16 tables, about 13 tables per lineage) and the 24 laws of physics (drawn with replacement): intervals on these targets hold for new lineages, not for new tables or laws.

**Examination, rows nobody used, all procedures on the same problems.** `worlds`: two new ladder worlds, experience made with the procedure itself, then 48 tasks at 48 rows. `few`: the same at 24 rows. Never practised by any lineage: `flat` (a world without reusable parts), `physics` (24 laws of physics, no memory), `tables` (48 columns of held-out real tables, no memory). `swap`: memory made by ancestor or descendant, used by ancestor or descendant.

**Unit.** Lineage (8); mean log independent loss; 95% t interval. Code: `evidence.claim_edits`. It rebuilds the chain of every lineage from what was tried, scored and chosen, and refuses a survivor that nobody chose, a rival whose copies are not edits of the right procedure, and an examination of another procedure. A lineage whose rival looked at less than 80% of the candidates **up to the examined generation** counts at most as 0. Not in this rule: the earlier lives of `carried`, `misled` and `heir` (reported as price), and the 19 scrambled columns of the permutation test (about 2% more time).

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | I0 minus recursive 3 | above 0, mean at least 0.1 | SUPPORTED |
| accumulating edits beats as many edits of the ancestor | frozen 3 minus recursive 3 | same | open: a flat search reached the same place in the first lineage; three times one to three edits can go further than one time |
| choosing by results matters | drift 3 minus recursive 3 | same | open |
| learning from the outcomes of its own edits beats blind edits | recursive 3 minus learned 3 | same | open; 12 outcomes are few |
| outcomes of edits in earlier lives help from the first generation | recursive 1 minus carried 1 | same | SUPPORTED |
| these outcomes must be true | misled 1 minus carried 1 | same | open: in the development lineage both chose the same edit |
| outcomes of earlier lives predict which edits help in a new world | see below | above 0, mean at least 0.1 | SUPPORTED |
| knowing the outcomes beats inheriting the last procedure | heir 1 minus carried 1 | same | open: inheriting is the simple rival |
| the experienced descendant also learns unfamiliar targets better | I0 minus carried 3, mean of `flat`, `physics`, `tables` | same | SUPPORTED |
| it does no harm on any unfamiliar target | carried 3 minus I0, worst target of every lineage | whole interval below 0.1 | open |

**Prediction** (added after the development lineage, because one generation can hardly tell true from false outcomes when both propose the same strong edits). The model learned from the four earlier lives is asked about edits it did not choose: all random edits of `recursive`, `frozen` and `drift` (about 45 per seed, in worlds it never met). Value of a seed: rank correlation between what it predicts and what these edits brought, minus the mean of 20 models whose outcomes were exchanged among the copies of a generation; or the correlation itself where that is smaller. No additional computation.

**What none of this shows:** that a tuned procedure beats an untuned one is ordinary selection of settings, and the second claim is ordinary hill climbing. Nothing here edits how it edits. **What decides about learning to improve** are the claims on `learned`, `carried`, `misled`, `heir` and prediction. **Price:** the four earlier lives cost four times the computation of one lineage; `RSI_RESULTS.md` reports after how many lineages that pays.

**Development lineage 0** (mean log loss, lower is better):

| Procedure | worlds | few | flat | physics | tables |
|---|---|---|---|---|---|
| I0 | -1.10 | -0.64 | -1.04 | -0.21 | +0.21 |
| recursive 1 | -1.25 | -1.01 | -1.16 | -0.26 | 0.00 |
| recursive 3 | -3.19 | -2.91 | -1.94 | -0.26 | 0.00 |
| frozen 3 | -2.76 | -2.46 | -1.04 | -0.21 | +0.21 |
| drift 3 | -1.07 | -0.56 | -0.95 | -0.16 | +0.29 |
| learned 3 | -3.19 | -2.91 | -1.16 | -0.26 | 0.00 |
| carried 1 = misled 1 | -3.08 | -2.54 | -1.31 | -0.38 | -0.10 |
| carried 3 | -3.18 | -2.41 | -1.33 | -0.27 | -0.10 |
| heir 1 | -3.19 | -2.41 | -1.73 | -0.18 | -0.09 |
| heir 3 | -3.19 | -2.91 | -1.94 | -0.26 | 0.00 |

Prediction of 45 random edits: 0.61 with true outcomes, 0.44 with exchanged ones. The exchange keeps the average of every generation, and these averages are informative (survivors live in a good region), so the control is strict on purpose. Memory made and used by the ancestor -1.25, used by the descendant -2.02; made by the descendant -1.13 and -3.13: the two halves of the improvement need each other.

## Amendment 1 (2026-12-27 11:43 UTC, after an independent reader)

At this time lineage 1001 was running and no record of a registered lineage existed. The reader and I used development lineage 0 only. The experiment is unchanged.

1. **Missing match in computation cannot refute a claim.** The 80% rule sets a lineage to at most 0 when the rival looked at fewer candidates. In lineage 0 `recursive 1` looked at 46% and `heir 1` at 55% of the candidates of `carried 1`, although all tried six copies: the edits chosen with experience lead to longer searches. As written, the rule would have returned UNSUPPORTED for reasons of cost. New: the rule stays and still blocks SUPPORTED; where only the rule stands in the way, the result is INCONCLUSIVE, "not matched in computation". Raw differences and shares are printed beside every verdict. I now expect INCONCLUSIVE for the claims on `carried 1` against `recursive 1` and `heir 1`.
2. **New claim: the outcomes tell more than the places where earlier lives ended.** Rank correlation as in "Prediction", minus that of the simplest use of earlier lives: an edit is good if it brings the procedure closer to the nearest end point of an earlier life. Above 0, mean at least 0.1. In lineage 0 the simple rule wins, 0.78 against 0.61. **Expected: UNSUPPORTED.** Without this claim the older one ("predict which edits help") must be read as: earlier lives help, by whatever route.
3. **The exchange inside a generation leaves much of the truth in place** (64% of the variance of the 72 outcomes lies between generations). Reported in addition: outcomes exchanged among all 72 (lineage 0: 0.01), and correlations among edits of one parent. If "these outcomes must be true" fails, it does not show that truth is unnecessary.
4. **Room.** In lineage 0 `recursive 3`, `learned 3` and `heir 3` gave identical answers on new worlds, near the noise floor (-3.19 against -3.39 for a reader that knows the answer). Lineages without a difference are counted and reported.
5. **Every generation on its own** (R000010/F30): a net gain over three generations is called repeated only if each step has an interval above zero.
6. Unfamiliar targets are also compared with harm on tables counted as zero, because part of the gain is that the descendant leaves tables alone.
