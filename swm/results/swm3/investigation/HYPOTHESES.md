# Hypotheses

One line per idea: what it predicted, what would refute it, what happened. "Development" = one seed or world, chosen with sight of the results; it supports no claim. Only `python -m swm2.investigation.evidence` turns registered records into claims.

| # | Hypothesis | Falsifier written before | State | Where |
|---|---|---|---|---|
| H1 | Choosing an update rule per task leaves much to gain | best rule per task against one tuned rule | **refuted**: 0.02 to 0.05 log units | V1 |
| H2 | A learned researcher that observes its training beats one that does not | blind and `dark` arms equal | **refuted in development** for both versions; a fixed rule with early stopping is as good | V6, V8 |
| H3 | Delayed value of an experiment can be learned from full forked returns | stays at the one-step plan (0.70) | supported in development (0.022, the privileged value; 0.707 without the sign, no gambling); registered seeds 1-6 running | V2, V10, `PREREG_CREDIT.md` |
| H3a | The rule gambles because it aims at the best outcome in hindsight | without the sign, a risk-neutral rule stops gambling | supported: three risk-neutral rules stop it | V10 |
| H3b | Risk-neutral rules lose the plan because early learning needs optimism | optimism first, expectation later solves both halves | **refuted** | V10, 3rd continuation |
| H3c | They lose it because the squared-error critic never learns the values | an accurate critic solves both halves | **refuted as stated**: with an accurate distributional critic the plan is still not found, because practice does not visit it | V10, 3rd continuation |
| H3d | Exploring and deciding need different aims: one head explores with optimism, another decides by expectation | either half fails | supported in development; registered | V10, 4th continuation |
| H4 | A program inventor that sees where the program fails beats blind search | no gain over random programs; no loss when failure is hidden | **supported, registered** (4 seeds): +0.87 over random programs, +0.85 over hidden failure, +0.84 over the failure of another problem | V17 |
| H4a | It also beats the strongest conventional search | greedy screening at equal validations | **refuted, registered**: 0.70 log units worse, and 100 to 1000 times more expensive | V17 |
| H5 | With few rows, experience makes a better judge of candidates than leave-one-out error | tuned greedy search as good; equal with shuffled lessons | lead over one-step searches **worthless**: a two-step search with the ordinary rule is better than all of them; new test on top of that search | V15, `PREREG_BUILDER.md` amendment 1 |
| H5a | That judge transfers from other domains to real tables | first experience elsewhere no better than none, or than equally long practice on tables | in test | `crossing.py` |
| H6 | Computations found in single tasks are reusable in combinations never met | memories without the mechanisms as good; removing a stored part hurts all tasks equally | supported in two development worlds; as good as exhaustive search with about 80 times fewer candidates, **not better**; registered worlds running | V15, `PREREG_MEMORY.md` |
| H6b | Memory makes discoveries possible that are out of reach without it, and repeatedly so | an ancestor with equal or more candidates finds as much | supported in one development world: 4, 4, 4, 4 against 4, 1, 0, 0 of 4 | `ladder.py`, `PREREG_LADDER.md` |
| H6a | Greedy reuse is enough for one mechanism applied to another | one-step search with the memory finds nothing | **refuted**: two stored parts must be tried at once | `memory.py` |
| H6c | A growing memory costs more and more search; practice on the own memory makes it searchable | with 48 and more stored mechanisms no better than screening or alternating search at equal time | first signs positive at 48, useless at 16; development running | V19, V20, `scouting.alone` |
| H7 | The delayed value of an inner computation can be read from few rows by a network with general experience | a trained network no better than cheap screening | **not supported** (development): above chance on unrelated mechanisms, but worse than distance correlation | V13, V20 |
| H7a | A wrong memory does harm because the learner believes too small gains, not because of the memory | permutation test or a higher threshold does not remove the harm | supported in two development worlds; registered | V16, `PREREG_DOUBT.md` |
| H7b | Trust learned from the learner's own rehearsals beats one tuned threshold | equal or worse | development: **equal or worse**; registered with the expectation "unsupported" | V16, `PREREG_DOUBT.md` |
| H8 | More recurrent passes improve the investigator | 1 against 16 passes | **not supported**: the state changes (44%), the result does not (0.0025) | `gates.passes`, GPU_HANDOFF 4 |
| H9 | Generated weights use the evidence | exchanged answers, blind network | supported in development: exchanged answers cost 0.06 to 0.07; the blind network loses nothing | `gates.observations` |
| H10 | Specialists from generated weights beat ordinary training | tuned forest and trained network | **contradicted at 128 rows** (0.894 against about 0.773) | GPU_HANDOFF 4 |
| H11 | A fixed editing rule has room above tuned AdamW | 512 rules on fresh steps | **refuted on these targets**: at most 0.005 on young recipients, none on mature ones | V12 |
| H12 | An evolved editor makes better descendants than its frozen ancestor | swaps, equal cost, six lineages | not tested; A40 worker | `PREREG_RECURSION.md` |
| H12a | An improver that edits its own search settings beats its ancestor, and accumulating edits beats as many edits of the ancestor | flat search over the same number of edits as good | first half yes, second half no in one development lineage of an earlier design; new design running | `PREREG_PROCEDURE.md` |
| H12b | Outcomes of its own earlier edits, also from other lives, make its next edits better | blind edits, exchanged outcomes or simple inheritance of the last procedure as good | one development lineage: they predict unseen edits (0.61 against 0.44 with exchanged outcomes), but the first choice was the same with exchanged outcomes, and inheriting was as good; registered | `PREREG_PROCEDURE.md` |
| H14 | A learner can order its own tasks when nobody sorts them by difficulty | random order as good; or only a privileged order works | in test | `agenda.py` |
| H13 | Programs with state built on short sequences hold on long ones | quality at 8 times the length | supported in development | V9 |
