# v3: rounds of research

The owner's contract of 2026-12-28 (`v3/CONTRACT.md`) sets the priorities. One entry a round, written before its results: the binding limitation, competing explanations, the mechanism, the cheapest experiment that could refute it, and what each outcome will decide. Corrections are added, never silently made.

**What runs beside it.** The registered recursion campaign on fixed dense networks (`PREREG_RECURSION.md`: weak and main lineages) goes on under its own protocol and is not changed. The unregistered optimizer studies G21, G25, G33 test 1, G34, G35, G36 (joint run) and the capacity runs of the old investigator are set aside unread on 2026-12-28 09:06 UTC, not refuted; `ordersrun` was stopped without any score being read.

## What the system before v3 really executed (read in the code, 2026-12-28)

| Capability | Where it existed | Reached by the recursion experiment? |
|---|---|---|
| training of targets | `fleet/engine.py`: dense networks of fixed shape | yes, only these |
| researcher | GRU of width 24 to 48, writes 12 or 47 numbers of an update rule per tensor every 8 steps | yes |
| improver | the same kind of GRU, edits the weights of a researcher | yes |
| recurrent transformer, several hypotheses, generated weights | `investigation/investigator.py`, `core.py`, trained by `fleet/capacity.py` | no |
| evidence in stages, choice of experiments | `decide.py`, `pilots.py` | no |
| invented computations, memory of them | `invent.py`, CPU branch `builder.py`, `memory.py`, `forms.py`, `moves.py` | no |
| learning from own trials | `fleet/trials.py` | no |

So recursion could at best improve a schedule of a fixed learner. Its registered gains are 0.01 to 0.02 in loss.

## Round 1: what limits learning from few examples? (written 2026-12-28 09:10 UTC, before the runs `v3head`, `v3read`; trials with a few families and rules were seen while the programs were made)

**Limitation.** At 32 to 128 examples a trained child is hardly better than chance on most mechanisms.

**Explanations.** (a) *Structure*: the right computation needs far fewer examples than a dense network. (b) *Weights*: even in the right structure, learning from ordinary random weights wastes the evidence; what is missing is knowledge about likely weights. (c) *Choice*: good candidates are there and cannot be told apart by the few held-back rows. (d) The problems simply cannot be solved from so few rows.

**Experiments.** `headroom.py`: dense, eight usual shapes and 128 chance graphs per problem, at 32, 128 and 512 examples; chosen by held-back rows or by independent rows. `train.py read0`: the same recurrent workspace without children only reads the rows and answers. It learns from many problems, so it shows what evidence is worth when knowledge about mechanisms is brought along, on known and on new mechanisms.

**Decisions.** Best shape far ahead of dense, and chosen well: structure is the lever, train the writer of graphs. Best shape not ahead, reading far ahead: weights are the lever, so written starting weights carry the design and structure comes second. Independent choice far ahead of choice by held-back rows: belief and experiments come first. Reading near chance as well: problems are too hard, make them learnable before anything is judged. Reading good on known and useless on new mechanisms: that gap is what invention at the time of the problem has to close.

## The shared path (written 2026-12-28 09:45 UTC)

`src/swm2/v3gpu/episode.py: research_episode(investigator, public_env, budget, rng, intervention, policy=..)`. The investigator starts from eight raw rows, thinks, writes eight graphs with learning rules, then decides round by round: deploy, think, observe (doubles the rows), probe (trains fresh trial children on two thirds of the rows, sees the mistakes on the rest row by row, throws the weights away), revise. Everything is charged in floating point operations from one purse, thinking included. What it expects of a trial or of new rows is on record (`said`, `seal`) before anything is paid. Only a graph and a learning rule leave the episode; `deploy` starts a fresh learner from them and asks a judge the investigator has no reference to.

Engineering supplies: the list of 22 low-level operations and their types, the rule's form (seven numbers per tensor), doubling of rows, trials of all eight hypotheses at once, trial length 24, the held-back third. The investigator supplies: graphs, rule numbers, belief, forecasts, order and number of actions.

Not there yet: retrieval (masked), written starting weights (a separate channel, off), requests for observations of its own making, edits of the investigator.

**Checked** (`tests/swm2/v3gpu`, 21 tests, 32-bit reference): gradients against autograd; the dense network of v2 as one graph of the language gives the same loss and gradient; an exported artifact run by separate plain code gives the judge's loss within 0.002; labels not yet bought change nothing said or decided before; no spending above the purse for learned, chance and scripted policies; other neighbours in the batch change nothing (1e-6); a fork from saved bytes goes on bit for bit; two hypotheses that differ only in which rows they fail on part; the owner's `v3/intervene.py` runs on a frozen real episode, and an investigator made deaf to trials loses the claim; a missing header, a changed rubric, a swapped role or a further file stop the check that dispatcher and reader call.

**Precision.** Training uses 16-bit matrices in the investigator. Against 32 bits about 1% of the drawn graphs differ (ties between draws), states by 0.3% on average, no action.

### Round 1, what came out (development, one seed, 96 problems a cell, `v3_headroom_a`)

Private loss, chance 1.063 on known and 1.115 on new mechanisms. "Chosen": the best of 137 graphs by a third of the problem's own rows. "Best": chosen by 256 other rows, which nobody has.

| mechanisms | rows | dense | usual shapes, chosen | all, chosen | all, mixed by likelihood | best |
|---|---|---|---|---|---|---|
| known | 8 | 1.587 | 1.823 | 1.994 | 1.119 | .987 |
| known | 32 | 1.440 | 1.205 | 1.103 | .897 | .818 |
| known | 128 | 1.073 | .728 | .677 | .660 | .639 |
| new | 32 | 1.883 | 1.603 | 1.276 | 1.057 | .992 |
| new | 128 | 1.696 | .982 | .929 | .905 | .874 |

(a) structure: supported, by far the largest lever (dense to best: .62 at 32 rows, .43 at 128). (c) choice: a second lever, .28 at 32 rows and .04 at 128. (d) refuted for this test bed: something in the language can learn from 32 rows. (b) weights: not tested by this. A mixture by the likelihood of held-back rows is nearly as good as the best single graph: a cheap rival that has to be beaten as well. The reading-only run is dropped, its loss is in every training as `trunk`.

**Decision:** train the writer of graphs first; belief and trials second, at few rows.

## Round 2: why does the writer not learn from its own episodes? (written 2026-12-28 09:58 UTC, before `arch0` and `v3b`)

**Observation.** `v3a` (policy gradient from the first step, each graph credited against the other seven; stopped after 250 steps, 64 problems a step): the mean loss of written graphs fell from 1.06 to .95, the best of eight rose from .87 to .91, the entropy fell from 45 to 18. Deployed .883 on known and .954 on new mechanisms; best of up to 128 chance graphs at the same purse .811 and .903. Its direct answers to unlabelled rows are still at chance (1.070 against 1.068).

**Explanations.** (a) *Aim*: every hypothesis is paid for its own loss, so all eight run to one shape that is good everywhere. Predicts: few different graphs per problem, the same ones over problems. (b) *Signal*: eight draws per problem say too little about which of the many choices mattered. Predicts: credit for the set alone does not repair it, targets found by a wider search do. (c) *Reading*: the state does not carry what kind of problem it is. Predicts: with targets, too, the graphs will not depend on the problem, and foreign graphs will serve as well as own ones.

**Mechanism.** `teach.lesson`: search over the same language on practice problems (chance graphs and chance rewrites of the good ones, all charged) and train the writer at the states of its real episodes to propose what worked. Then episodes with trials, credit by what a graph adds to the set (`credit`, share 1).

**Cheapest falsifier.** 128 candidates of the taught writer against 128 chance graphs in the same search, same purse, and each problem's graphs given to another problem. (c) holds if giving them away costs nothing.

**Decisions.** Taught writer beats chance search and foreign graphs cost: go on to trials and revision. It beats chance but foreign graphs cost nothing: it has learned one good prior; the reading of evidence has to be repaired before anything else. It does not beat chance: the writer itself (its size, its order of choices) is the limit.

**Correction to round 1 (review R000033/F79, 2026-12-28 10:45 UTC).** "Best" and "chosen" above keep the very fit by which a candidate was found, and every candidate had its own starting weights. A pool of 137 equal graphs would also show a gap between best and typical. So the table bounds structure *plus* lucky starts, not structure. Also, proposals must not have read the rows that choose among them.

## Round 2b: structure or lucky starts? (written 2026-12-28 10:45 UTC, before `fixed0` and `pools`)

**Pools of 128 candidates, equal purse, same rule, same 96 problems a cell (known and new mechanisms, 32 and 128 rows):** *starts* (one graph, the strongest found on practice problems for that number of rows, 128 times with other starting weights), *chance* (128 chance graphs), *own* (written by the taught writer from the first 24 or 96 rows), *foreign* (what it wrote for another problem). The last 8 or 32 rows choose. The chosen graph is trained afresh, with starting weights that depend on the problem only (the same key in every pool), on all rows. Also the mixture of every pool.

**Explanations and what they predict for the refitted single graph.** Structure: own < starts and own < foreign by .01 or more. Lucky starts: starts equals own and chance once refitted, while all pools gain by mixing. Averaging: only the mixtures differ from single graphs, by the same amount in every pool.

**Screen** (F79): own better than starts and than foreign by .01 with paired lower bounds above zero over batches. **If it fails and mixing survives:** no larger search; aggregation by residuals and one child that carries the mixture. **If starts match both:** the writer's worth is nil at that number of rows, and revision after failure comes first.

**Strongest single graph** (`v3_pools_fixed0b`: 9 usual shapes and 246 graphs found by search, 96 practice problems, two starts): at 32 rows 1.052, no better than chance level (1.06); at 128 rows .901. The usual shapes: 1.18 to 1.96 and .97 to 1.60. So no single graph of these does well everywhere, and at 32 rows a single graph under this rule is of no use at all.

**Operations.** The first main lineages of the registered recursion (`mainreg0`) took their places and stopped after 8 minutes for lack of card memory (11 GB declared, copied from the narrower weak experiment). Nothing was judged. They go on from their saved start with 20 GB.

### Round 2, what came out (development, one training seed, `v3l` measured at step 500 of 3000, 48000 problems; 96 problems a cell; stopped by me after step 800, before the 1000 steps that the rule for (c) named)

Same search, same purse, 128 candidates: own / foreign (written for the next problem) / chance. Known, 128 rows: .799 / .807 / .831, mixed .777 / .783 / .831. New, 128 rows: .960 / .977 / .965, mixed .911 / .922 / .951. Known, 32 rows: 1.328 / 1.326 / 1.281, mixed 1.008 / 1.018 / 1.028. Loss of its direct answers 1.064, chance level 1.066; 1.070 at step 100, between 1.057 and 1.066 from step 200 to 800, while the lesson loss still fell slowly (45.6 to 44.3). A longer run could still have learned to read; this one did not show it. (`v3a`: 497 of 512 graphs were one shape, 1.2 different graphs a problem.)

(a) *Aim* and (b) *signal* were real: taught by search the writer keeps .96 different graphs and has learned a prior that helps at 128 rows. (c) *Reading* is what binds now: giving the graphs away costs nothing. By the rule written before: the reading of evidence is repaired before anything else. `pools.py` waits until there is something to compare.

**Side test: how should a written graph be fitted?** (scratch script, no registered record; the same 48 problems in every row, 49 graphs each: 9 usual and 40 by chance; loss of the chosen one / of the mixture; time relative to descent)

| | known 32 | known 128 | new 32 | new 128 | time |
|---|---|---|---|---|---|
| descent, 96 updates, a third held back | 1.111 / .922 | .738 / .709 | 1.314 / 1.109 | .989 / .965 | 1 |
| exact solve on random features, leave-one-out | .967 / .925 | .802 / .788 | 1.189 / 1.091 | 1.023 / 1.006 | 1/25 to 1/32 |
| weights trained on leave-one-out failures, 30 steps | 2.142 / .998 | 1.633 / .879 | 2.473 / 1.255 | 2.174 / 1.243 | .4 at 32 rows, 1.0 at 128 |

At 32 rows the exact solve chooses better (.967 against 1.111) and mixes equally well; at 128 rows descent stays better by .04 to .08. So the solve is taken for its speed and its path for gradients, not because it wins everywhere. In a second run (72 problems, the first 48 of them the same, 137 graphs, so not comparable with the table) a linear plus a radial similarity gave .993 / .882, .753 / .730, 1.142 / 1.018, .928 / .904 and the linear one alone 1.046 / .890, .785 / .764, 1.244 / 1.038, .954 / .923. It was picked from six similarities, and the weight of the mixture (half the rows) from three, after seeing these numbers: a development choice, small differences between them mean nothing. Training the weights on the leave-one-out failures destroys their honesty: rejected at this strength. The CPU worker found the exact solve independently (AR31-01, `408ee52f5`): its learner of 10402 numbers reaches .857 / .674 / .983 / .889 on the problems of round 1. That is the number to beat at 32 rows.

## Round 3: a path for the evidence (written 2026-12-28 11:14 UTC, before any run of it)

**Limitation.** The state of the investigator does not depend usefully on the problem.

**Explanations.** (a) *No path*: only the choice of discrete graphs was paid, a signal of a few bits a problem; nothing told the reading what would have helped. Predicts: when the private loss of practice problems flows through an exact solve into written weights, their scale and the states behind them, foreign weights and graphs begin to cost within some hundred steps, also without trials. (b) *Raw reading is too much to ask* for the number of problems that can be paid. Predicts: without trials own and foreign stay equal, also with the new path; what a hypothesis failed at, row by row, carries the information, so own beats foreign only after trials.

**Mechanism** (AR31-01, item 5, accepted). A trial solves every graph exactly on all bought rows from four fresh random starts; no row is held back, the forecast of every row by the others comes with it. The writer gives a graph, and for every parameter tensor a mean and a spread of its starting weights. Practice losses are differentiated through the solve. An artifact is graph, means, spreads and belief; the deployed learner draws its own starts. Written means are a separate factor and can be switched off.

**Cheapest falsifier.** 1000 steps; own against foreign graph, foreign means, ordinary starts; with and without trials; rivals: the same solve on up to thousands of chance graphs at the same purse.

**Decisions.** (a): go on to revision after failure and choice of actions. (b): trials before the first writing, and the raw reading is reduced to what trials cannot say. Neither: the workspace is not the place where this is learned; take the state of AR31-01 as the core.

**How far brute force goes** (scratch, 72 problems a cell; mixture of solved chance graphs, half the rows counted; 8 / 128 / 2048 graphs, and the luckiest of 2048 judged by the private rows themselves): known 32 rows .934 / .883 / .874, luckiest .793; known 128 .773 / .728 / .696, .669; new 32 1.059 / 1.009 / 1.011, .937; new 128 .952 / .899 / .877, .853. At 8 rows more graphs do not help (1.054 / 1.064 / 1.065). At 32 rows the search is exhausted at about 128 graphs: what is missing there is to know which computation this evidence speaks for. "Luckiest" is again a bound that includes luck.

**Setting of the first run, `ev1b`** (written 2026-12-28 11:41 UTC; a first start failed on a wrong option before any step, the run itself started after 11:42): 500 steps of 112 practice problems, two thirds of the episodes with one or two rounds of trial, hearing and revision, the others without; half of the problems with a lesson from the archive solved anew. So one run answers both explanations. Measured on 384 problems a cell at the end: own against foreign (graphs, weights, both, belief along) *before any trial* and after two trials; trials unheard and from another problem; 8, 64, 256 and 1024 chance graphs. **Reading counts as repaired** if foreign costs at least .01 at 32 rows, known mechanisms, with a lower bound (12 groups of problems) above zero. (a) if that holds before any trial, (b) if only after trials. **Hearing counts** only if trials of another problem cost at least .01 likewise. The rival to beat is the mixture of 1024 chance graphs, not that of 8.

**`ev1b` stopped by me at 11:55, after some 125 of 500 steps, none of its measurements read.** It could not have answered the question. (1) The derivative through the solve was 1 to 2% of what moved the trunk (norms on a fresh investigator: .07 against 5 for the draws of graphs, 2 for lessons, 7 for direct answers). (2) *A defect of all earlier trainings with trials or purchases (`v3a`, `ev1b`):* the forecasts of outcomes were taught by a log score that divides by a learned variance, read from states of any size; with slightly disturbed heads their pull on the trunk was 2943 and 403, and the sum is clipped to 1, so everything else was scaled down with it. The norm before clipping in `ev1b` had risen to 39. How much of the failure of `v3a` this explains is not known; `v3l` had no such loss and did not read either. Now the forecasts have a bounded loss (the same two then 2.1 and 1.5) and all heads read normalised states.

**Second setting, `ev2`** (started 11:58 UTC; this was written at 12:00, in its first steps, before any measurement; an error of mine had kept it from being saved before the start): as `ev1b`, with loss weights that give every path about the same pull on the trunk (30 for the solve, .3 for draws and direct answers), and one more source for reading: 48 graphs a problem are asked about at every stage ("what would this one lose here?"), chance graphs and, for half of the problems, those of the archive; the answer is what the solve really loses on private rows. They read the state, nothing reads them. That is 48 numbers a problem instead of a few bits, and it gives the most direct test of reading: the error of these forecasts from the own state against that from the state of a donor with as many classes. Criteria as before; added: *reading exists at all* if a foreign state raises that error with a lower bound above zero. If the forecasts depend on the problem but written graphs do not, the fault is in the writer, not in the reading.

**`ev2` ended at 12:11 by an error of mine in the measurement at step 125** (a name used twice); the weights were saved only after measuring, so they are lost, and nothing was measured. It is not repeated as it was. Its log up to step 100: the forecasts of what candidate graphs would lose were as good as one constant (error 1.007 of the spread).

### Third explanation: too few problems, not a missing path (written 2026-12-28 12:17 UTC, before `read0`)

An episode step costs 5.5 s for 104 problems, nearly all of it for building graphs on one processor core: 20 problems a second. All trainings so far together saw some 200000 problems, `v3l` 77000. Networks that learn to learn from rows usually need hundreds of thousands to millions. Dropping the reading-only run in round 1 was a mistake: its loss was in every training, but at a twentieth of the problems.

**Explanations compared.** (c) *Amount*: the same trunk, states and losses begin to read when they see 1 to 1.5 million problems. (d) *Form*: one token a row, 64 slots and two passes of four blocks cannot do it, whatever the amount.

**Test `read0`** (`read.py`): the states of an episode without writing or trials; 256 problems a step, 190 a second; taught are direct answers after every portion of rows and, every fourth step, what 12 chance graphs would lose. 6000 steps, looks every 1000 on 512 known and 512 new problems. Even odds 1.041 there.

**Decisions.** (c) if on known mechanisms at 32 rows the direct answers fall .05 or more below even odds, and forecasts from a donor's state are worse with a lower bound above zero: this trunk then starts the training of the writer (`evidence.py from=`), and `ev2` is repeated from it. If nothing has moved at step 3000 (768000 problems): (d); then the relational state of AR31-01 becomes the core that reads, as decided above. If answers improve but forecasts about graphs do not depend on the problem: the candidate questions are at fault, not the reading.

**Fixed portfolio, the rival of any claim that evidence is read** (`portfolio.py`, first part, practice problems on which it was also chosen, so flattering): mixtures of the best fixed 8 / 64 graphs .874 / .853 at 32 rows and .664 / .624 at 128. Its judgement on other problems failed for lack of memory and is repeated.

**`port0b`, judged on 256 other problems a cell** (chosen on 192 practice problems of known mechanisms at 8, 32 and 128 rows together, from 9 usual shapes and 631 graphs of the archive; one selection, development):

| mixture, private loss | known 8 | known 32 | known 128 | new 8 | new 32 | new 128 |
|---|---|---|---|---|---|---|
| 8 chance graphs | 1.092 | .970 | .841 | 1.098 | 1.010 | .936 |
| **the same 8 fixed graphs for every problem** | 1.064 | .912 | .750 | 1.082 | .984 | .881 |
| 64 chance graphs | 1.077 | .925 | .760 | 1.084 | .984 | .885 |
| **the same 64 fixed graphs** | 1.056 | .901 | .722 | 1.075 | .965 | .854 |
| the best single one | 1.099 | .967 | .812 | 1.123 | 1.042 | .956 |

Fixed against chance: .009 to .092 better, every lower bound above zero, on mechanisms that were not used for choosing too. A set for one number of rows is no better than the common one. So *a prior alone* is worth .06 to .09 with 8 graphs at 32 and 128 rows of known mechanisms, with nothing read. **From now on 8 written graphs are compared with the 8 fixed ones, and whatever the full purse pays with the 64 fixed ones.** What the investigator writes counts as reading only if it beats them.

**In between (13:00 UTC), not a reading of `read0`.** At step 1000 (256000 problems) nothing had moved: direct answers 1.034 at 32 rows, even odds 1.041, a donor's state as good as the own. Between steps 1000 and 1500 its training loss at 128 rows fell from 1.061 to .844. To see whether form or amount delays it I ran the trunk and a plain in-context transformer (eight of the same blocks once, one token a row, questions reading the rows, no slots, no gates) side by side, 128 rows, one seed each, 128 problems a step:

| below even odds, training problems | after 26000 | 51000 | 128000 | 180000 |
|---|---|---|---|---|
| linear problems only, plain | .16 | .37 | | |
| linear problems only, trunk | .00 | .26 | | |
| all known mechanisms, plain | .01 | .20 | .273 | .295 |
| all known mechanisms, trunk (`read0`, its own schedule of 8 to 128 rows) | 0 | 0 | 0 | 0 |

So there is a path from rows to answers in the trunk, and it is found late: the plain form needs about a fifth of the problems. Both (c) and (d) have a part; the decision rule above stays as written and is applied at the look of step 2000 and later.

**A warning from the zero point.** The writer of `read0` is untrained. Of its ten contrasts at 32 rows (128 problems) one excludes zero all the same (foreign before any trial +.020 [+.002, +.037]). Single cells of 128 problems are not evidence; the final look of 384 problems in six cells is.
