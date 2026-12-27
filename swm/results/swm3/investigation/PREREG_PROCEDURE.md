# Preregistration (DRAFT until procedures.0 has run in full on this design): an improver that edits its own search procedure and learns from what its edits bring

Draft of 2026-12-27 09:45 UTC. Known: one development lineage of an earlier design (seed 0, `procedures_first_0.json`). Confirmatory: lineages 1001 to 1008, none started.

**What is edited (`swm2.investigation.procedure`).** Ten settings: when a hypothesis is believed (three thresholds, or a permutation test), how many steps a search takes, how many own discoveries are at hand, what is stored and after how much support, and how far an edit goes. *The settings and their ranges are written by Claude. The learner only chooses among them. This is selection of settings by own results, not invention of an algorithm.*

**One generation.** The improver makes six edited copies of itself (one to three edits in a row). All seven go through the same small world: two stages of experience, then new tasks. The one whose solutions hold best on rows it had kept back survives. Three generations.

| Lineage | Which copies are tried | Role |
|---|---|---|
| recursive | random edits of the survivor | self-editing without memory of its edits |
| frozen | random edits of I0; the best so far survives | the honest rival: as many trials on the same worlds, no recursion |
| drift | random edits; a random copy survives | change without selection |
| learned | the 6 of 100 random edits that the outcomes of this lineage's earlier edits make most promising | learns from the outcomes of its own changes |
| carried | the same, with the outcomes of four earlier lives in other worlds (72 edits; each earlier life already knew the ones before it) | experience in improving oneself |
| misled | carried, outcomes of the earlier lives exchanged among the copies of a generation | the experience must be true |

What learns from outcomes is a Gaussian process over differences between copy and parent with Thompson sampling: known Bayesian optimisation, put in by Claude. Every seed has earlier lives of its own, so the eight units share nothing (R000008/F25).

**Examination, rows nobody used, all procedures on the same problems.** `worlds`: two new ladder worlds, experience made with the procedure itself, then 48 tasks at 48 rows. `few`: the same at 24 rows. Never practised by any lineage: `flat` (a world without reusable parts), `physics` (24 laws of physics, no memory), `tables` (48 columns of held-out real tables, no memory). `swap`: memory made by ancestor or descendant, used by ancestor or descendant.

**Unit.** Lineage (8); mean log independent loss; 95% t interval. Code: `evidence.claim_edits`. It rebuilds the chain of every lineage from what was tried, scored and chosen, and refuses a survivor that nobody chose. A lineage whose rival looked at less than 80% of the candidates counts at most as 0.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | I0 minus recursive 3 | above 0, mean at least 0.1 | SUPPORTED |
| editing the edited beats as many edits of the ancestor | frozen 3 minus recursive 3 | same | **not SUPPORTED**: a flat search reaches the same place (it did in the first lineage) |
| choosing by results matters | drift 3 minus recursive 3 | same | open |
| learning from the outcomes of its own edits beats blind edits | recursive 3 minus learned 3 | same | open; 12 outcomes are few |
| outcomes of edits in earlier lives help from the first generation | recursive 1 minus carried 1 | same | SUPPORTED |
| these outcomes must be true | misled 1 minus carried 1 | same | SUPPORTED |
| the experienced descendant also learns unfamiliar targets better | I0 minus carried 3, mean of `flat`, `physics`, `tables` | same | SUPPORTED |
| it does no harm on any unfamiliar target | carried 3 minus I0, worst target of every lineage | whole interval below 0.1 | open |

**What decides about recursion** is the second claim, not the first: that a tuned procedure beats an untuned one is ordinary selection of settings. **What decides about learning to improve** are the fifth and sixth. **Price:** the four earlier lives cost four times the computation of one lineage; `RSI_RESULTS.md` reports after how many lineages that pays.
