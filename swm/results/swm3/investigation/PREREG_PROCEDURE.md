# Preregistration (DRAFT until procedures.0 and procedures.1 have run in full): an improver that edits its own search procedure

Draft of 2026-12-27 09:37 UTC. Known: the first lines of development lineage 0. Confirmatory: lineages 1001 to 1008, none started.

**What is edited (`swm2.investigation.procedure`).** Ten settings: when a hypothesis is believed (three thresholds, or a permutation test), how many steps a search takes, how many own discoveries are at hand, what is stored and after how much support, and **how the procedure edits itself** (how many settings one edit touches, how far it goes). *The settings and their ranges are written by Claude. The learner only chooses among them. This is selection of settings by own results, not invention of an algorithm.*

**One generation.** The improver makes six edited copies of itself. All seven go through the same small world: two stages of experience, then new tasks. The one whose solutions hold best on rows it had kept back survives and makes the next copies. Three generations.

| Lineage | Difference | Role |
|---|---|---|
| recursive | copies are edits of the survivor, made by the survivor's own edit settings | the mechanism under test |
| frozen | copies are edits of I0 made by I0; the best so far survives | the honest rival: as many trials on the same worlds, no recursion |
| drift | a random copy survives | change without selection |

**Examination, rows nobody used, all procedures on the same problems.** `worlds`: two new ladder worlds, experience made with the procedure itself, then 48 tasks at 48 rows. `few`: the same at 24 rows. Never practised by any lineage: `flat` (a world without reusable parts), `physics` (24 laws of physics, no memory), `tables` (48 columns of held-out real tables, no memory). `swap`: memory made by I0 or I3, used by I0 or I3.

**Unit.** Lineage (8); mean log independent loss; 95% t interval. Code: `evidence.claim_edits`. It rebuilds the chain of every lineage from what was tried, scored and chosen, and refuses a survivor that nobody chose.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | I0 minus I3, `worlds` and `few` | above 0, mean at least 0.1 | SUPPORTED |
| editing the edited beats as many edits of the ancestor | frozen minus I3; a lineage whose rival looked at less than 80% of the candidates counts at most as 0 | above 0, mean at least 0.1 | **not SUPPORTED**: with ten settings and 18 trials a flat search reaches the same place |
| choosing by results matters | drift minus I3 | above 0, mean at least 0.1 | open |
| gains go on after the first generation | I1 minus I3 | above 0, mean at least 0.1 | open |
| the descendant also learns unfamiliar targets better | I0 minus I3, mean of `flat`, `physics`, `tables` | above 0, mean at least 0.1 | open |
| it does no harm on any unfamiliar target | I3 minus I0, worst target of every lineage | whole interval below 0.1 | open |

**What decides about recursion** is the second claim, not the first: that a tuned procedure beats an untuned one is ordinary selection of settings.
