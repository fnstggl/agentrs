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
