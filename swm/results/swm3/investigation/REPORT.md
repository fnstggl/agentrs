# Report of the CPU worker (draft; open parts say so)

Draft of 2026-12-27 17:12 UTC. Rules: a claim counts only if it was registered before its data existed and `evidence.py` recomputed it from the raw records (`CLAIMS.md`). "Development" means one or two seeds seen while building; it supports nothing. The A40 worker reports its own work (`swm/results/swm3/fleet/RESULTS.md` on `claude/agentrs-rsi-v2`); where this report uses it, it says so.

## In short

*To be written when the registered runs are complete.*

## By workstream

**0. Continuity.** Owner's directives stored word for word; fifteen supervisor reviews answered, unread reviews stop every job; registered runs only on exported commits; one unplanned interim look disclosed (`PREREG_MEMORY.md`, amendment 4). Independent readers before each registration found faults that would have produced false positive claims, or unfairly weak opponents, four times (ledger V15, V18, V21; `VERIFICATION.md` V4). Reviews of the other worker's code led to the same kind of fault here seven times (V22, V24, V26, bill of repeated jobs, searched opponent).

**1. Experiments with real branches.** Networks, programs and purchases of real information are forked from the same state and every branch is finished and scored (`nested.py`, `twins.py`, `pilots.py`). For purchases, all 42 affordable sets of inputs of about 2000 problems were trained and measured, so every decision has a true outcome.

**2. Recurrent reasoning.** The investigator (3.4M numbers) changes its state with further passes, but 1 to 16 passes give the same result. After equal training (3000 updates, one seed, training loss, development) one pass reaches 1.036, the gated recurrent core 1.031, a core as deep with separate weights 1.045, upstream HRM-Text 1.060, the network that sees no evidence 1.096: **no use of recurrence on this problem**. *Open: held-out comparison of these cores; a positive control in which every further step of thought is needed (`depth.py`); recurrence controls in the registered credit runs.*

**3. Specialists written by a network.** The investigator uses its evidence (exchanged answers cost 0.06 to 0.07) and is clearly worse than a tuned forest at 128 rows (0.894 against about 0.773, development). *Open: the comparison at 8 and 32 rows with tuned opponents.*

**4. Rejecting a prior.** A memory that does not apply does harm because small promised gains are believed too easily; a permutation test or a higher threshold removes the harm in both development worlds, a learned trust adds nothing. *Registered, running (`PREREG_DOUBT.md`).*

**5. Multistep experimentation.** Hindsight credit solves the delayed problem but gambles; risk-neutral rules do not find the plan. Separating who explores (hindsight) from who decides (expected return) solves both in one development seed (*registered, running, `PREREG_CREDIT.md`*). The same rule on real outcomes is the only one that learns to spend on trials that bring nothing by themselves: 5 trials per problem against 0.1 to 0.4, +0.023 over one-step credit; the best plan a person would write is 0.006 better (development, V24; *registered, waiting, `PREREG_BUY.md`*). Choosing the order of tasks by learned prediction is no better than chance (one world, V23).

**6. Structure and updates made by the learner.** Decided: the learned inventor of programs reads its own failures (+0.85 over hidden failure, +0.87 over random programs, 4 seeds) and **loses to greedy screening by 0.70**. All these programs combine eight operations given by a person. A second mechanism makes the operations themselves: it estimates unknown functions from data, recognises them in other tasks, and builds later ones on earlier ones (development, H15; *registration rewritten after an independent reading, `PREREG_FORMS.md`*). The A40 worker's registered result: learned training rules beat the best of 393 fixed rules by 0.0114 with 64 of 64 seeds; about three quarters of that is available without observing anything.

**7. Memory of computations.** **Decided** (12 registered worlds). Computations found in single tasks serve in combinations never met: 2.86 better than memories without them, each stored part is needed (1.88), more experience helps (2.04). Against the strongest search without memory, all pairs of 80 computations, the memory is **not better** (0.11 worse) and needs 14 times fewer candidates. With 24 rows it has no lead: looking two steps ahead picks chance hits (V25). The worlds share a family of 14 mechanisms (V19), so the claim is about new combinations. When a memory grows, plain tabulation keeps it searchable; practice on the memory adds nothing (development, V20).

**8. Transfer.** **Decided** (6 registered seeds, V28). Practice on mathematics and physics speeds up short practice on real tables (+0.13), and only with true lessons (+0.05). The trained judge is **no better than a permutation test** that needs no practice (0.002), and mixed practice is worse than practice on tables alone (0.08). Whether other domains are worth as much as tables after long practice cannot be told: by then first practice of any kind no longer matters. An improver edited in worlds of one kind also learns three kinds of targets it never met better (+0.12 [0.10, 0.15], 8 lineages), mostly by leaving alone what it cannot improve.

**9. Improvement of improvers.** **Decided in part.** *Improvers whose discoveries are the tools of the next generation* (8 worlds): with at least equal computation the lineage finds 3.9 of 4 mechanisms on the fourth level, the frozen ancestor, a lineage stopped after one generation and a foreign memory find none; learners equipped by it beat every opponent there by 2.6; nothing is gained in worlds without reusable parts. What grows is the memory, the procedure stays; the worlds are built so that parts are reused. One claim (every generation makes better tools from the *same* experience) was refused by the audit because of a recording error of mine and is being replayed (V26). *Improvers that edit eight settings of their own search* (8 lineages, V27): the descendant beats its ancestor (0.91), but inheriting the last procedure is better than knowing which edits helped, gains are not repeated, and learning from own outcomes against blind edits stays open (0.27 [-0.03, 0.58]); 24 fresh lineages are running (`PREREG_EDITS.md`). Recursion on real training: A40 worker.

**10. Capacity, cost, confirmation.** Every CPU second is counted (`COST_ACCOUNTING.md`). *Open: efficiency of the memory over all twelve worlds; independent verification of the results.*

## What failed and why

The full list with causes and controlled replacements is `FAILURE_LEDGER.md`. Patterns so far:

1. **The strongest simple opponent was missing at first in almost every comparison** (V8, V11, V15, V18, V20, V21). Each time it removed or shrank the lead of the learned method.
2. **Learned choice has room only where trying everything is impossible.** Where all candidates can be scored in closed form, screening wins (V17).
3. **"New" was less new than believed** (V19): a generator must be measured before the word is used.
