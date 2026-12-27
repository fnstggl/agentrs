# Preregistration: does an evolved editor improve its own successor better than its frozen ancestor?

Written 2026-12-27 before any lineage 0-5 was started. Development lineage 100 (pilot) and 100-102 (tuning of fixed rules) are not part of the test.

**Question.** `Delta = S(edit(I(g-1), I(g-1))) - S(edit(I0, I(g-1)))` for generations 2 and 3. In generation 1 the live editor *is* I0 (asserted).

**Objects.** Improver, researcher and editor are one kind of learned network (`nested.Researcher`, 48 wide). A descendant is frozen and improves identical copies of six fresh R0 (three that construct learning rules, three that write specialists' weights) with 64 gradient steps each on practice problems nobody used before. Editors are then removed and the R0 are scored by `IndependentEvaluator` on unseen problems (held-out tables, held-out mechanisms, larger and deeper networks, longer training).

**S** = mean over both kinds of R0 of the relative loss reduction against the unimproved R0 on unseen targets.

**Held equal between arms:** recipient (digest checked), practice stream, number of gradient steps (96; a learned editor pays for its trials out of them), R0 copies, development problems, evaluator, harness, source.

**Arms:** live, live without memory, frozen I0, frozen I0 with the live editor's memory, I0 under another name, tuned AdamW (ordinary extra practice and best known fixed change), search over three fixed rates, search over three random rules, no edit.

**Test.** Unit = lineage (6). Per lineage the mean over generations 2 and 3. SUPPORTED if the 95% t interval of Delta is above 0 and the mean is at least 0.005; UNSUPPORTED if the upper end is below 0.005; else INCONCLUSIVE. If live is reliably worse than any arm that learned nothing (tuned AdamW, search, random, no edit), a positive Delta is reported as INCONCLUSIVE for "useful recursion". Code: `evidence.claim_recursive`.

**Falsifiers built in.** I0 under another name must give bit-identical descendants and scores; an edit that changes nothing gets no credit; a missing arm, lineage or generation blocks the claim.

**What this cannot show.** The representation (22k-number controller of a 12-number update expression), the practice distribution and the editing procedure are human-made and fixed. A positive result would mean that experience makes this controller a better trainer of its own kind, not open-ended self-improvement.

## Amendments before any confirmatory lineage (2026-12-27)

1. **Editor credit (R000005/F15).** The contrast above mixes the evolved editor with its memory; it is kept and named so. A second claim is registered: evolved against frozen editor *at equal memory*, mean of (live without memory - frozen I0) and (live - frozen I0 with the live memory) over generations 2-3, unit lineage, same margin. Both strata are reported. No credit if the two editors acted alike in any pair or if either stratum points the other way. Code: `evidence.claim_editor`; a memory-only fixture must fail it.
2. **Isolation (R000005/F14).** A trial on a weight-writing recipient leaked into its final training. Repaired; start weights are compared bit by bit.
3. The renamed editor must reproduce the scores of both kinds of recipients, and every recipient's scores are stored separately.
4. Evaluator names have two parts: procedure (equal in all lineages) and targets (different in all lineages).
5. **The first editor.** In the development pilot (lineage 100, generation 1) I0, after 240 practice steps of which about 29 were spent on improving researchers, damaged its own copy (network training 0.854 -> 0.911 on unseen targets) while tuned AdamW did not (0.856). Lineages will not start before a development run shows a preparation of I0 that makes it a competent editor of both young and mature recipients. The preparation is chosen on development lineages 100-102 and written down here before lineage 0 starts.
