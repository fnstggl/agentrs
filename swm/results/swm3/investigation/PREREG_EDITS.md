# Preregistration: does an improver gain from learning what its own edits brought? (24 fresh lineages)

Drafted 2026-12-27 16:28 UTC, final 16:40 UTC, before the first of the lineages 2001 to 2024. Follows `PREREG_PROCEDURE.md`, whose eight lineages left the question open: `learned 3` was better than `recursive 3` in **all eight** lineages, but the 95% t interval (+0.27 [-0.03, 0.58]) touches zero because one difference was very large. That verdict stays INCONCLUSIVE. This registration is **informed by those results**; only lineages nobody has seen decide it.

**The same improver** (`swm2.investigation.procedure`): eight settings of its own search, six edited copies per generation, three generations, one small practice world per generation. The settings, their ranges and the way of learning from outcomes (Gaussian process over paired differences, Thompson sampling) were written by a person (Claude).

| Lineage | Copies | Survivor |
|---|---|---|
| recursive | random edits of the survivor | best |
| learned | the 6 of 100 random edits that the outcomes of this lineage's own earlier edits make most promising | best |
| fooled | the same, but the outcomes are exchanged among the copies of a generation before it remembers them; the survivor is still chosen by the true ones | best |
| frozen | random edits of I0 | best of all so far |
| drift | random edits of the survivor | a random copy |

`frozen` and `drift` try further copies until they have looked at least as many candidates as `recursive` in that generation (new: before, they often had less, and the rule about equal computation left the claims open). No earlier lives. First generation: `learned`, `fooled` and `recursive` are identical by construction, because nothing has been learned yet.

**Examination:** two new worlds, experience made with the procedure itself, 48 new tasks each at 48 and at 24 labelled rows, rows nobody used. **Unit:** lineage, 24 (seeds 2001 to 2024). Mean log independent loss, 95% t interval. Code: `evidence.claim_own`; it rebuilds every chain and refuses wrong survivors, copies that are not edits of the right procedure, exams of another procedure, rivals with less computation.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| learning from their outcomes beats blind edits | recursive 3 minus learned 3 | mean at least 0.1, interval above 0 | SUPPORTED |
| the outcomes must be true | fooled 3 minus learned 3 | same | SUPPORTED, less sure: with 6 and 12 outcomes a wrong model is not much worse than none |
| choosing by results matters | drift 3 minus recursive 3 | same | SUPPORTED |
| accumulating beats as many edits of the ancestor | frozen 3 minus recursive 3 | same | open (+0.33 [0.00, 0.67] before the rule about computation) |
| every generation improves on the one before | I0, learned 1, 2, 3: **each** step | each mean at least 0.05, each interval above 0 | UNSUPPORTED or INCONCLUSIVE: the third step was +0.06 [-0.03, 0.16] for `recursive` |

`recursive` and `fooled` cannot be matched by construction: where they looked at less than 80% of the candidates of `learned`, the lineage counts at most as 0; if only that stands in the way, the result is INCONCLUSIVE.

**What a positive result means:** an improver that remembers what its own changes brought makes better changes, in worlds of the same kind, over eight given settings. That is known (Bayesian optimisation against random search) and says nothing about inventing new kinds of changes. The earlier finding that simply inheriting the last procedure is better than knowing the outcomes stays.

**Development lineage 0** (mean of new worlds at 48 and 24 rows): I0 -0.87, recursive 3 -3.05, learned 3 -3.05, fooled 3 -3.14, frozen 3 -2.61, drift 3 -2.59. Near the ceiling the arms cannot differ; how many lineages end there is part of the result.

## Freeze (2026-12-27 16:40 UTC)

Code: export a492cc3345d0, queue `queue_edits.txt`, worker 9. No setting was changed after development lineage 0.

After the freeze (2026-12-27 17:33 UTC; lineages 2001 and 2002 had run, nobody had read a score): an independent reader of the earlier family found that nearly all of its gain comes from one setting, `support` 2 to 1 (`VERIFICATION.md`, V6). The claims, margins and units above stay. Reported in addition, without a test: the share of lineages of every arm that end with `support` 1, and every difference among the lineages in which both arms have it. If the arms differ only in how soon they find that switch, the text of the result will say so.
