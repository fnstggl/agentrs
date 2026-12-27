# Preregistration (DRAFT until procedures.0 has run in full on this design): an improver that edits its own search procedure and learns from what its edits bring

Draft of 2026-12-27 09:45 UTC. Known: one development lineage of an earlier design (seed 0, `procedures_first_0.json`). Confirmatory: lineages 1001 to 1008, none started.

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
| these outcomes must be true | misled 1 minus carried 1 | same | SUPPORTED |
| knowing the outcomes beats inheriting the last procedure | heir 1 minus carried 1 | same | open: inheriting is the simple rival |
| the experienced descendant also learns unfamiliar targets better | I0 minus carried 3, mean of `flat`, `physics`, `tables` | same | SUPPORTED |
| it does no harm on any unfamiliar target | carried 3 minus I0, worst target of every lineage | whole interval below 0.1 | open |

**What none of this shows:** that a tuned procedure beats an untuned one is ordinary selection of settings, and the second claim is ordinary hill climbing. Nothing here edits how it edits. **What decides about learning to improve** are the claims on `learned`, `carried`, `misled` and `heir`. **Price:** the four earlier lives cost four times the computation of one lineage; `RSI_RESULTS.md` reports after how many lineages that pays.
