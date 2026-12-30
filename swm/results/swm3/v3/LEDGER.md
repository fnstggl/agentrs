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

**Correction (13:07 UTC): it is the practice, not the form.** The two trainings in the last table but one differed in more than their form: the plain one always saw 128 rows, `read0` mostly 8 to 32. A slim model with every special part of the trunk (64 slots, gate, two passes of four shared blocks, its encoder of rows, questions only in the last pass), always 128 rows, reaches .205 below even odds after 51000 problems and **.298 after 77000**, the plain form .20 and .24 (`parts.py`, same problems, one seed). My sentence "the plain form needs about a fifth of the problems" compared two practices. What delayed `read0` is that most of its steps showed too few rows to find out how answers follow from rows. New trainings of a trunk begin with 128 rows (`early=`).

### Is there anything to choose? (F82, `choice.py`, 13:07 UTC)

The supervisor's review R000035 says rightly that a state which only knows how hard a problem is lowers the error of forecasts and never chooses better. So the measure becomes choice within a problem. 154 graphs (the four fixed sets), solved twice with independent starts; chosen by the first, judged by the second. First values, 256 problems at 32 rows of known mechanisms: best fixed graph .966; **knowing only the mechanism .899 (gain .067 [.052, .081])**; the limit .863 (.103); paying for all 154 and keeping the best leave-one-out score .945 (.021 [.000, .041]); the best 8 of the fixed ranking by that score .967 (none). At 8 rows: mechanism .045, limit .105, choice by score *worse* than the fixed graph. So a state that has read the mechanism off the rows is worth several times the .01 that F82 asks for, and the usual paid way of choosing gets little of it. The full table with 512 problems and new mechanisms follows as `cho1`.

**`cho1`, one graph of 154 for each problem, chosen with one set of starts and judged with another; 512 problems a cell, private loss (gain over the fixed graph with 95% bounds over 12 blocks of problems):**

| known mechanisms | 8 rows | 32 rows | 128 rows |
|---|---|---|---|
| best fixed graph (mean over 1056 practice problems) | 1.044 | .921 | .770 |
| best for its mechanism on practice problems | 1.005 (+.040 [.026, .054]) | .855 (+.066 [.058, .075]) | .707 (+.062 [.056, .069]) |
| best leave-one-out score, all 154 paid | 1.182 (-.138) | .902 (+.020 [.011, .029]) | .702 (+.068 [.056, .080]) |
| the same among the best 8 of the fixed ranking | 1.052 (-.008) | .921 (+.001) | .764 (+.006) |
| the limit: lowest private loss with the first starts | .944 (+.101) | .818 (+.104) | .677 (+.093) |

### Result of `read0` (13:12 UTC): evidence is read; explanation (c), with the practice as the cause of the delay

At step 2000 (512000 problems), 512 judged problems a cell:

| | known 8 | known 32 | known 128 | new 8 | new 32 | new 128 |
|---|---|---|---|---|---|---|
| even odds | 1.041 | 1.041 | 1.041 | 1.041 | 1.041 | 1.041 |
| direct answers | .976 | **.852** | .726 | 1.010 | **.948** | .881 |
| rank correlation of forecast and true loss of 32 chance graphs within a problem, own state | .16 | .39 | .54 | .09 | .26 | .37 |
| the same from a donor's state | .10 | .32 | .48 | .06 | .16 | .24 |

Rule: answers at 32 rows .05 or more below even odds: .190 [.173, .206]; forecasts from a donor's state worse with a lower bound above zero: +.0035 [.0030, .0039]. Both hold. `read0` is stopped here after 2000 of 6000 steps because its question is answered; its state is the start of the next run.

### Round 4: does the state change WHICH graph is worth paying for? (written 13:12 UTC, before `rank0`)

**Limitation.** The investigator now knows something about a problem, but nothing it does depends on that yet. **Explanations.** (e) The state holds what tells graphs apart, and only a loss that asks for differences within a problem was missing. (f) It holds how hard the problem is and what a row's answer is, not which computation fits; then choices from it are no better than the fixed ranking, although answers are good.

**Test `rank0`.** From `read0` at step 2000; practice as before plus, every second step, 24 graphs a problem (12 of the library, 6 of its graphs partly rewritten, 6 by chance) with the error of forecasts after the problem's mean is taken off, weight 5. 5000 steps. Looks every 1000: each state rates all 154 graphs, unpaid; the first of its ranking is judged with starts nobody has seen, against the best fixed graph, and against the choice from the state of a donor (another problem with the same number of classes).

**Decisions**, 512 problems, 32 rows, known mechanisms: (e) if the choice gains .01 or more over the fixed graph with a lower bound above zero and the donor's state loses .01 or more against the own: then this ranking decides what the investigator pays for, and guides what it writes (next: the whole paid episode with failures and late exchange, F80). (f) if the choice gains less than .01 at step 3000: the state of AR31-01 (pairs of rows) is taken as the reader of the cards. If it holds on known but not on new mechanisms, that is reported as such; new mechanisms are what counts for discovery.

### What reading is worth beside graphs that are all paid (`mix0`, 13:22 UTC; the state is `read0` at step 2000, before any practice in ranking)

512 problems a cell, private loss, mixtures weighted by leave-one-out scores; costs at 32 rows in millions of operations:

| | known 8 | known 32 | known 128 | new 8 | new 32 | new 128 | cost |
|---|---|---|---|---|---|---|---|
| fixed set of 8 | 1.022 | .863 | .700 | 1.043 | .926 | .818 | 12 |
| fixed set of 64 | 1.015 | .851 | .673 | 1.034 | .907 | .786 | 98 |
| the whole library, 154 | 1.015 | .851 | .669 | 1.034 | .907 | .781 | 211 |
| 8 chosen by the investigator's forecasts | 1.040 | .897 | .752 | 1.067 | .974 | .886 | 14000 |
| 8 chosen by the forecasts of a donor | 1.034 | .904 | .755 | 1.069 | .978 | .884 | |
| the investigator's direct answers | .977 | .855 | .746 | 1.010 | .947 | .899 | 11600 |
| half (a quarter at 128) direct answers, the rest the library | .974 | **.830** | .661 | 1.004 | .906 | .787 | 11800 |

**This changes what is worth learning.** (1) A solved graph costs 1.4 million operations at 32 rows, one episode of thinking 11600. Whoever can pay for a thought can pay for the whole library fifty times. So "which graph is worth paying for" has an easy answer here: all. The rival of everything that follows is **the whole library with its leave-one-out weights**: .851 / .907 at 32 rows, .669 / .781 at 128. My earlier rivals (chance graphs, .87 to .93) were too weak. (2) Eight graphs with the best forecasts are worse than the eight fixed ones: they resemble each other, and the fixed ones were chosen to complement each other. (3) From 64 to 154 graphs nothing is gained at 32 rows, while the best single graph of the library (known only to the judge) is at .818 / .876. More supply does not help; what is missing is **telling from 32 rows which graphs to trust**. A generator that writes more graphs of the same worth would change nothing. (4) The forecasts as a prior on the weights add nothing (best factor zero). The direct answers do on known mechanisms, .021 [.015, .028], and do not on new ones.

`rank0` keeps its rule, but its first decision ("decides what the investigator pays for") is overtaken: a better choice of one graph has to show up in the weights of the whole mixture to count.

**Round 5, question.** The limitation is the noise of a graph's own score on 32 rows. Explanations: (g) the outcomes of all cheap trials *together* (which graphs fail on which rows) identify the mechanism, and practice can turn that into better weights; (h) the scores already hold all that 32 rows say about these graphs. **Cheapest falsifier** (`panel.py`): 16384 practice problems, all 154 outcomes each, a small transformer that adds to the log weights; against the score alone, one learned number a graph (blind), and stacking by EM on the leave-one-out probabilities (the strong usual way). (g) if it lowers the loss at 32 rows by .01 or more against the best of these three with a lower bound above zero, and loses that when it hears another problem's outcomes. If only on known mechanisms, it has learned the mechanisms and not how to weigh evidence.

### Result of round 5, first test (`pan0`, 13:36 UTC): a panel of outcomes says a little more than scores; below the threshold

512 problems a cell, 32 rows, all 154 graphs paid (211 million operations); gain over the own scores with 95% bounds:

| weights from | known | new |
|---|---|---|
| own leave-one-out scores | .8531 | .9081 |
| the same plus a learned constant a graph (blind) | .8496 (+.004 [.002, .005]) | .9077 (.000) |
| stacking on the leave-one-out probabilities | .8548 (-.002) | .9109 (-.003) |
| **learned from all outcomes together** | **.8402** (+.013 [.010, .016]) | **.9025** (+.006 [.002, .009]) |
| the same, hearing another problem's outcomes | .8765 (-.024) | .9367 (-.029) |
| even weights | .924 | .965 |
| best single graph, known to the judge only | .786 | .848 |

Against the best of the three rivals: known +.0094 [.0057, .0130], new +.0052 [.0015, .0089]. **The rule asked for .01: not met**, though narrowly, and the lead is real, holds on mechanisms never practised, and hangs on the problem's own outcomes. The net was best after 1000 of 3000 steps: 15360 practice problems were too few. More practice will add something; I do not expect the .05 that would matter from it. `joint0`: adding the graphs' kernels in one solve instead of mixing their answers is no better (32 rows, new: .930 against .909), so the rival stays.

### Round 6: is there anything to discover? (written 13:36 UTC, before `dom0`)

**Limitation.** On a single problem with 32 rows the evidence cannot tell graphs apart, so neither better choice nor more graphs help much: an investigator of single problems has little to discover, whatever it is. Discovery needs evidence that adds up. **Explanations.** (i) When many problems share a mechanism (different weights, places, thresholds, classes), their leave-one-out scores add, selection stops being the limit, and *new graphs* become the limit: there invention is worth something. (j) The library already spans what this language can say about these mechanisms; then a prior on its graphs is all that the past can give, and a generator has nothing to do in this world.

**Cheapest falsifier** (`domain.py`): for each mechanism 64 past problems with 32 rows each (only their public rows), then 128 other problems. A plain evolutionary search in the graph language by the pooled score (24 generations of 192, some 4600 graphs), beside as many graphs by chance, and the library with weights fitted to the past.

**Decisions**, mean over the four mechanisms that were never used for choosing the library: (i) if "found and library" beats the library with fitted weights by .02 or more, and by a lower bound above zero in three of the four: then the episode becomes a stream of problems of one origin, with memory; the learned generator is measured by the trials it needs to reach what evolution reaches, and by where it ends. (j) if less than .02: no generator will be trained for this world; either the mechanisms or the language are too poor for discovery, and that is changed first.

### `rank0` at its first look (step 1000 of 5000; 13:45 UTC) and what it is worth (`mix1`)

One graph of 154, picked unpaid by the forecasts of the state, judged with starts nobody has seen; 512 problems a cell, 95% bounds:

| | known 8 | known 32 | known 128 | new 8 | new 32 | new 128 |
|---|---|---|---|---|---|---|
| best fixed graph | 1.044 | .921 | .770 | 1.074 | .992 | .906 |
| picked by the own state | 1.060 | **.890** | .744 | 1.088 | **.959** | .880 |
| gain over the fixed graph | -.016 [-.026, -.005] | +.031 [.022, .040] | +.026 [.021, .031] | -.014 [-.030, .002] | +.032 [.023, .042] | +.026 [.017, .034] |
| what the state of a donor costs | .011 [-.001, .023] | .050 [.040, .060] | .063 [.049, .077] | .006 [-.006, .018] | .034 [.023, .045] | .036 [.027, .046] |

Before this practice (`read0`, step 2000) the gain was -.004 at 32 rows. So explanation (e) holds as far as it was asked: what the investigator has read changes *which* graph it picks, usefully, also on mechanisms that no practice contained, and the use hangs on its own problem. At 8 rows it does not. (One seed; the final look at step 5000 counts.)

**It does not pay on single problems.** Against the whole library, paid and weighted by leave-one-out scores: known 32 / 128 .851 / .669, new .907 / .781. The pick (.890 / .744, .959 / .880) is far worse, and costs 14000 million operations against 211 (2328 at 128 rows). As a prior on the weights the forecasts add .0003 at most. The direct answers do add something beside the library: known 32 .851 to .812 (+.039 [.034, .044] against the 64), new 32 .907 to .900 (+.007 [-.000, .015]), 128 rows .669 to .650 and .781 to .780. A small part of that is an answer by a network that keeps the rows, not a graph that can be deployed alone.

**Consequence for the programme.** With exact solves a trial on one problem of 32 rows costs 1.4 million operations and a thought some thousands. An investigator that thinks can only be worth its cost where a trial is dear, that is where a graph has to be tried on many problems, and where the result is used many times. On 64 problems a trial costs 90 million and the 4600 trials of the search below 400000: there a thought is cheap. This is another reason for the stream of round 6, besides the evidence that adds up.

**Costs, corrected (13:52 UTC).** The supervisor (R000036) is right that `Fit.work` leaves out the answers. In millions of operations: the library of 154 costs 40 / 211 / 2328 to fit at 8 / 32 / 128 rows and **5.0 / 6.1 / 10.6 for every question**; one stage of the investigator 2331 / 3293 / 7281 and 15.8 to 16.5 a question. With 256 questions at 32 rows: library 1780, investigator's direct answers about 15600 (three stages and the questions). The ratio is about nine, not fifty; the earlier sentences about "fifty times" and "costs 211" hold for fitting alone.

### Result of round 6 (`dom0`, 13:52 UTC): (j), nothing worth discovering while inner weights are random

Means over the four mechanisms never used for choosing the library, 64 past problems, 128 judged, 32 rows, private loss:

| | loss | gain over the library with fitted prior |
|---|---|---|
| library, own scores only | .9104 | -.007 |
| library, prior fitted to the past | .9038 | |
| the same and 64 graphs found by evolution (about 3600 tried) | .8983 | +.0055 (twohop +.003, select +.008, order +.005, waves +.007) |
| the same and the best 64 of as many chance graphs | .9018 | +.002 |

The rule asked for .02. So with exact solves on random inner weights no generator is trained: 64 random kernels already span what the language can say this way, and a pooled score of 2048 rows finds little beyond them. I was wrong to expect that evidence that adds up is enough; what a graph *is* hardly matters if its weights are never learned.

### Round 7: weights learned on the past (written 13:52 UTC, before `tau64` and `tau512`)

**Limitation.** The past is used for choosing among random features, not for making features. **Explanations.** (k) A mechanism's problems share a computation up to a few numbers; weights learned on the past make that computation available, a new problem only solves for the rest; then graphs differ much more in worth, and architecture is something to discover. (l) What the problems share is too little for 32 rows each, and learned features overfit the past.

**Test** (`taught.py`, `pooled.py`): 68 graphs (9 usual shapes, the rest from the 64 fixed ones), each with four sets of weights shared by all problems of a mechanism, learned by Adam (300 steps of 16 problems) so that on their features every row of a past problem is forecast by its other rows; stopped by past problems held back. Then 128 new problems are only solved. Past of 64 and of 512 problems.

**Decisions**, mean over the four new mechanisms, against the random-weight library with fitted prior on the same problems: (k) if the taught mixture gains .02 or more and by a lower bound above zero in three of four: teaching across problems is the learning procedure of the stream. Architecture is worth inventing if, among taught graphs, the one that is best on the held past beats the best usual shape by .01 or more *and* the graphs' judged losses spread by .03 or more. (l) if there is no gain even with 512: these mechanisms share nothing learnable in this language, and the world has to change.

**`tau64` (13:59 UTC): with 64 past problems (l).** Taught mixture against the random-weight library with fitted prior: twohop +.003 [-.003, .010], select -.022 [-.032, -.012], order +.006 [-.004, .016], waves +.004 [-.010, .017]; mean -.002. The usual shapes are the worst (-.005 to -.082). The graphs do differ (judged losses spread by .016 to .075, order on held problems against judged ones .79 to .94), but as much with random weights as with taught ones. The rule waits for 512.

**A calibration I should have made earlier.** On known mechanisms at 32 rows, half a million practice problems make the reader .04 better than the library together with it, and that is the most anything has reached. The room at 32 rows is small for *every* method, because the rows say so little. Thresholds of .02 there ask for half of all there is.

### Round 8: from how many rows on is a graph something worth discovering? (written 13:59 UTC, before `reg0`)

**Limitation.** I have looked for the worth of invention where evidence is the limit. **Explanations.** (m) With more rows and weights trained by descent the right structure is worth much more than a library of random kernels, choosing it is reliable, and finding it costs trials: the case for an investigator. (n) The mixture of solved kernels stays as good as any trained graph with 2048 rows too; then neither invention nor choice pays in this world at any size.

**Test** (`regime.py`): 24 known and 24 new problems with 128, 512 and 2048 rows; 96 graphs (9 usual, 55 fixed, 32 by chance), each trained by 600 updates and each solved; chosen by an eighth of the rows, judged on 512 private rows, limit found on 512 others.

**Decision.** The programme moves to the smallest number of rows at which (m) holds on new mechanisms: a graph chosen by held rows beats the best fixed graph by .03 or more, lower bound above zero, *and* the trained graphs (chosen or mixed) beat the solved mixture. Else (n), and the world is changed: mechanisms whose structure cannot be had from random features.

**`tau512` (14:18 UTC): with 512 past problems (l) as well.** Taught mixture against the random-weight library with fitted prior: twohop .000 [-.008, .008], select -.024 [-.030, -.017], order +.024 [.013, .035], waves +.003 [-.010, .016]; mean +.001. The rule asked for .02 on the mean and a lower bound above zero in three of four: one of four. The best taught graph beats the best taught usual shape by .002 to .027. Teaching inner weights across problems of 32 rows is dropped (300 steps, one setting; more steps were not tried, `order` was still improving).

**`lim0`: the limit of one change to the paid library at 32 rows (R000036/F83).** One graph is given a share of 10, 25 or 50% of the mixture, picked with 128 private labels and judged on 128 others: gain .013 / .026 / .041 on known and .010 / .022 / .033 [.029, .038] on new mechanisms; free weights fitted to the 128 private labels .063 / .051. Picked by the problem's own 32 rows the same change gains .001 / -.002 / -.013 and loses .002 / .006 / .022 on new ones. So an investigator that replaces one member would have to know about a third of what 128 further labels tell to reach the .01 asked for, from rows that by themselves point the wrong way. The paid fork is not built at 32 rows.

**Descent through the solve on a problem's own rows** (`feat.py`, 24 problems, 64 graphs, 128 rows): the leave-one-out loss falls from .87 to .41, the private loss of the mixture rises from .656 to .884 after 15 updates and is .708 to .741 at best afterwards; new mechanisms .729 to .885 and worse. Rejected for the second time: closed-form leaving-out is no guard once the features have seen the rows.

**First cells of `reg0`, known mechanisms, 24 problems** (its rule is about new ones, which are still running): 

| | 128 rows | 512 rows |
|---|---|---|
| solved library, mixture | .662 | .538 |
| best fixed graph, trained | .826 | .698 |
| trained, chosen by an eighth of the rows | .673 | **.422** |
| trained, mixture of 96 | .613 | **.399** |
| the same of the 9 usual shapes | .676 | .443 |
| limit | .580 | .401 |
| spread of trained graphs within a problem | .24 | .32 |

**`reg1`, first cell: new mechanisms, 128 rows, 24 problems (14:34 UTC).** (m) fails there: chosen trained graph .758, best fixed .734 (gain -.024 [-.100, .051]), trained mixture .665, solved library .652, limit .648. So 128 rows are not enough; 512 rows are running.

**What a training costs.** 300 updates of 128 rows drawn from all rows (new: `learn.py`, `batch=`), step .01: 749 million operations, whatever the number of rows; on 512 rows mixtures of 32 graphs reach .605 / .739 (known / new) against .580 for 600 updates of all rows at 5244. A solve costs 26000 at 2048 rows (cubic). One stage of the investigator with 128 rows read: 7281, ten trainings.

### Round 8b: is anything left to invent when evidence is plentiful? (written 14:34 UTC, before `gro0`; I have seen a dry run with 2 new problems, 16 further graphs and 40 updates, in which evolution went from .607 to .469 and library and chance stayed)

**Limitation.** Everything so far says that choosing among given graphs is limited by evidence at small sizes. With many rows and cheap minibatches the scarce thing is trainings. **Explanations.** (o) The 64 fixed graphs are far from what a problem needs, and a graph made from those that did well on *this* problem is better: invention from outcomes pays, and an investigator can be measured by the trainings it saves. (p) They are close already; further graphs of any origin add little.

**Test** (`grow.py`): 16 known and 16 new problems, 2048 rows, a quarter held back; the 64 fixed graphs are trained, then 4 times 48 more: children of the best on this problem (evolution), untried graphs of the library, or chance.

**Decision** on new mechanisms, graph chosen by held rows after 192 further trainings: (o) if evolution gains .03 or more over the start and over the library's further graphs, both lower bounds above zero. Then this is the setting of the integrated investigator: read 128 rows, train, see failures, invent, deploy; it has to beat evolution, chance, the library and a blind investigator at the same all-in operations. (p) else.

**`gro0` (14:48 UTC): (o). With plentiful evidence, inventing from the outcomes on the problem itself pays, and other graphs do not.** 2048 rows, 192 further trainings after the 64 fixed graphs, graph chosen by held rows, private loss: new mechanisms start .547, evolution .507 (gain .040 [.018, .063]), untried graphs of the library .539, chance .547; evolution over the library's further graphs .032 [.010, .054]. Known mechanisms: .040 [.023, .058] over the start, .017 [.008, .026] over the library. 16 problems each, one seed. Private limits move with it (.514 against .546), so this is not only better picking. The rule is met; the setting of the integrated investigator is: many rows, trainings scarce, graphs invented from failures. Evolution is now the rival, not the library.

**R000037/F84 answered with a measurement before the switch.** The review is right that `lim0` stayed inside the convex hull of the members. `complement.py` offers 384 generated graphs a problem that are in no library (half children of the members that did best on the problem, half chance), picks one with 128 private labels and judges it on 128 others, next to a member picked the same way. **Decision written before `com0`:** if a new graph picked by private labels beats a member picked by private labels by .01 or more on new mechanisms with a lower bound above zero, a residual-conditioned replacement at 32 rows is trained as F83/F84 ask (stop, reweight, replace; at least .01). If not, or if the problem's own rows cannot find any of it, the paid replacement runs in the regime of `gro0` instead, and this is kept as the negative.

### Round 9: the strongest rival at equal work (written 14:49 UTC, before `fid0`)

**Question.** `gro0` spent 300 updates of 128 rows on every trial. The rival of the investigator must be the best that evolution can do with the same purse, so the purse is split differently: 300x128, 150x128, 150x64 and 75x64 (48 to 384 children a round), and evolution whose children are first screened eight to one by the closed-form solve on 128 rows. Purse 200000 million operations for proposals and trials after the 64 first graphs, then one deployment for all: four graphs with the best held scores, new weights, 1000 updates on all rows. **Decision.** The arm with the lowest mean loss of the four over known and new mechanisms is the rival from here on, by name, for every later comparison at 2048 rows; its fidelity is also the investigator's. If screening wins by .01 it becomes part of both.

**`com0` (14:51 UTC): at 32 rows a generated complementary graph adds nothing a member could not.** 512 problems, 384 graphs each that are in no library. Best new graph against best member, both picked with 128 private labels and judged on others, at a share of 10 / 25 / 50%: known .0008 / .0024 / .0029, new .0008 [.0002, .0014] / .0016 [.0005, .0028] / .0033 [.0011, .0055]. The rule asked for .01. The gain itself (.023 at 25% on new mechanisms) is there for either, but the problem's 32 rows cannot find it: picked by the leave-one-out probability of the mixture -.002 [-.006, .001], by the candidate's own score -.001. All 384 joining the library: .001 [-.003, .005]. So (F84) a residual-conditioned replacement is not trained at 32 rows: what is missing there is evidence, for members and for new graphs alike. The paid replacement (stop, reweight, replace) is built at 2048 rows, where `gro0` shows .040 for invention.

**A fault in the loop, found before any result was used.** The first start of `fid0` ended every problem when the most expensive one ran out of money (87000 of 200000 spent on average). Now every problem spends its own purse, answers to held rows are in the price, and a child's starting weights follow from its own problem (`tests/.../test_lab.py`). Restarted 14:55.

### Round 10: can the investigator tell which child is worth a training? (written 15:02 UTC, before any history was collected)

**Limitation.** At 2048 rows trainings are scarce. Evolution rewrites good graphs blindly; most of its children are useless. **Explanations.** (q) What was tried on this problem, how it scored and which rows it got wrong says which change will help, also for mechanisms never practised. (r) Practice teaches which changes are good in general, and the problem at hand adds nothing to that. (s) Neither: what helps is not predictable from here.

**Mechanism.** The investigator (384 wide, four shared blocks, 64 slots, from `rank0` at step 1000) reads 128 held rows with labels and one token for every trained graph: its computation, its scores, and its errors row by row, bound to the rows. Unpaid children are questions to that state; the answer is a forecast of their loss against the present best, made before they are paid for (`workspace.py: study`, `scout.py`). It learns from histories of evolution on 2048 practice problems (`field.py`: 64 fixed graphs, then two pools of 96 children, 150 updates of 128 rows).

**Cheapest falsifier.** Offline, on 128 known and 128 new problems with pools that are already paid: pick 24 of 96 children. Compared with chance, the closed-form screen, a donor's rows and notes, and a policy trained apart that is told nothing about the problem.

**Decision** on new mechanisms, both pools together, 24 of 96: (q) if the pick recovers half of what training all 96 gives over 24 by chance, lower bound above zero, and beats the blind policy with a lower bound above zero. Then it proposes in the loop at equal all-in operations against the rival of round 9, and the same data teach the writer. (r) if it beats chance but not the blind policy: the blind policy becomes the rival, and what the investigator reads has to change (experiments that tell explanations apart, not only scores). (s) if it does not beat chance: rating is dropped and only the histories are kept.

**Collection paused (15:10 UTC): the rival can only rewrite tails.** Until now a child of evolution kept the first nodes of a parent and got a new tail by chance. Any proposer, learned or not, was limited by that. New (`graph.py: mutate`): one small change a child, at a node that matters: its tail (20%), one operation, input or slot (30%), a node put into an edge (20%), a node taken out (12%), rounds and carried nodes (8%), the tail of a second parent (10%); everything else is kept word by word where it still fits. **Rule for `are0`** (32 known and 32 new problems, 150 updates of 128 rows, 96 children a round, purse 200000): if small edits deploy better than tails on the mean of both parts, they are the rival's operator and the histories are collected with them; otherwise tails stay.

**`fid0` (15:27 UTC): the rival's trials are 150 updates of 128 rows.** Loss after the common deployment, 16 known / 16 new problems, purse 200000: 300x128 .343 / .537; **150x128 .319 / .527**; 150x64 .353 / .557; 75x64 .366 / .555; screened by the solve 300x128 .334 / .541, 150x64 .357 / .545. Best mean of both parts .423, by the rule. Screening by closed form does not win by .01 and is left out (it stays as a comparison).

**`are0`: small edits instead of tails.** 32 known / 32 new problems: evolution with small edits .333 / .612, with tails .349 / .619; gain .0154 [.005, .026] and .007 [-.031, .046]. By the rule small edits are the operator. **The rival from here on: evolution with small edits, 150x128, 96 children a round, parents the best 12.** Histories (`fie1`) are collected with exactly this; the few pieces of `fie0` (tails) were deleted before anything was trained on them.

**`rank0` at step 3000** (its rule is about step 5000): the picked graph beats the best fixed one by .048 [.034, .061] at 32 rows and .062 [.047, .078] at 128 rows on new mechanisms; a donor's state costs .061 and .082.

**Is there anything to forecast? (`luck.py`, 15:35 UTC, 32 known and 32 new problems.)** The first pool of 96 children was trained a second time with other starting weights. Rank agreement of the two trainings within a problem .97 known, .93 new; noise of one training .020 against a spread of .23 / .16 between children. 24 children picked by the *other* training contain the best of all 96 nearly always: .453 against .479 for 24 by chance on known (gain .026 [.016, .036]), .634 against .650 on new mechanisms (.016 [.009, .023]). So the outcome belongs to the graph on this problem, and this is the ceiling for a forecaster at 4 to 1. A child is much worse than the best parent on average (.77 against .49): most small changes do harm.

**The writer** (`workspace.py: Editor`, `invent.py`). Chance editing asks a policy at every decision (which graph, which change, where, every new word). The policy starts as chance exactly (tested: same graphs, distance 0) and is a tilt of it that depends on the state of the investigation. Reward: the investigator's own forecast against the other children of the same problem; price: distance to chance in nats. Order of tests: (1) can it forecast (round 10); (2) do its own children beat chance's under the same forecast and purse.

**Pilot of round 10 (15:48 UTC; 256 practice problems, 400 steps, not the registered look).** Offline: rank agreement of forecast and outcome within a pool .79 known, .68 new (ceiling .97 / .93); 24 of 96 picked over chance +.0091 known, +.0088 [.0055, .0121] new, of .0118 / .0121 possible; over the closed-form screen +.0048 [.0009, .0087] new. A donor's rows and outcomes cost .0043 [.0003, .0084] at 12 picks, .0022 [-.0005, .0049] at 24. No blind policy yet.

**The pilot in the paid loop (`pil1`, 32 new problems): not better at equal all-in operations.** .5824 against .5733 for evolution, difference -.009 [-.023, .005], with 210 trials against 495: thinking took 31400 million operations a round, as much as 96 trainings. Trial for trial it is ahead (best graph by held rows after 210 trials .599; evolution had .610 at 276). **Two consequences, decided now.** (1) The investigator for the paid test is lean: 192 wide, graph embedding 128, questions through two of the four blocks, 7600 a round of 768 children; the 384 wide one is trained beside it and reported (width is not assumed, it is compared at equal all-in operations). (2) The rival gets the same care: `riv0` compares rounds of 96, 48 and 24 children and 4, 12, 32 parents on 32 + 32 problems that are used for nothing else; its best mean over both parts is the rival.

### Round 11: the researcher improves the part of itself that chooses its next experiment (written 15:54 UTC)

**Limitation.** The forecaster of round 10 works but is a large network taught by an algorithm that nobody but me can change. Nothing in it is found by the researcher, and nothing the researcher finds changes how it does research.

**Mechanism** (`mirror.py`, `recur.py`). "Which unpaid child will do well?" is posed as a problem like all others: 8 positions of 16 numbers, four classes, labelled rows. Rows are made from public numbers only (held scores, computations of trained graphs, computation of the child, which operations did well on this problem, how similar graphs did); the label is the rank of the child's held score in its pool. The research loop R works on it with the same language, the same purse accounting and the same deployment as on any problem and returns four small trained graphs: a decider D. D then sits in R and says which of eight times as many children by chance are trained. So the machine that makes D is the machine that D changes. What I supplied: the 128 numbers a decider sees, the four classes, their worth (0, .1, .4, 1), the loop.

**Frozen ancestors.** I_0 is R with chance. In generation g every improver so far (I_0, .., I_(g-1)) gets the SAME new mirror problems (histories nobody has seen), the same purse, first graphs and keys; the line goes on with what the newest one made. Lineages: owners with disjoint histories.

**What was seen before this rule** (`tryr`, 4 owners, 40 research problems each, purse 20000): the decider of generation 1, found by chance evolution in 28 seconds, picks 24 of 96 children with a gain over chance of .0111 [.0083, .0140] known and .0095 [.0044, .0147] new, of .015 / .012 possible. In generation 2 the guided improver could not pay for a single round: no test.

**Decisions.** (A) *Does it help the researcher at all?* In the paid loop on DEVELOP problems nobody has used, R with D of generation 1 (owner 0, no choice among owners) against the rival of round 9/10 at equal all-in operations: helps if the private loss after deployment is lower with a lower bound above zero on 64 new problems. The purse spent on making D is reported apart, and the number of problems after which it has paid for itself. (B) *Does improvement make improvement better?* Offline J (loss after 6, 12 and 24 picks of 96, mean) of deciders made by I_1 against those made by I_0 from the same new histories, owners as units: compounding only if the lower bound is above zero in generation 2 AND the decider made by I_2 is not worse than that made by I_1 in generation 3. A gain in generation 2 alone is one step, not recursion. If D saturates near the limit, that is reported as no headroom, not as success.

### `rank0`, last look at step 5000 by its rule of round 4 (read 16:09 UTC): outcome (e)

512 problems, 32 rows. The first of the ranking against the best fixed graph: known +.0555 [.0446, .0663], new +.0604 [.0434, .0774]; with the state of a donor the choice loses .0857 [.0734, .0981] known and .0701 [.0545, .0858] new. At 128 rows known +.0587 [.0485, .0688]. At 8 rows nothing: known -.005 [-.017, .006], new +.003 [-.010, .016]. So what is read decides which graph is chosen, and it does so on mechanisms never practised. What it does not show was said before the look: one chosen graph (.931 new at 32 rows) is worse than the whole library with leave-one-out weights (.907, `mix0`), which costs a hundredth. The state carries the information; the regime in which choosing pays is the one where trainings are scarce (rounds 9 to 11).

### Two corrections (16:18 UTC)

**Intervals.** `evidence.py: pair` used the t-value of 12 blocks (2.201) for any number of blocks. Where 8 blocks were asked for (`gro0`, `fid0`, `are0`, `pil1`) the right one is 2.365, so those intervals were 7% too narrow. All 68 published intervals of these programs were recomputed: one changes side, the gain of 384 chance graphs in the mixture on known mechanisms (`gro0`: +.0145 [-.0005, .0295] instead of [.0005, .0285]). No decision used it. Evolution on the problem stays +.040 [.016, .064] and over the library +.032 [.008, .055] on new mechanisms. The program is corrected; the stored records keep what they said when they were made.

**Registered main lineages.** `mainreg1` to `5` stood as *blocked* in the queue since the first start of `mainreg0` failed at 10:43 (memory), and my notes wrongly said they were waiting. Nothing of them had run or been read. Released at 16:17, same commands, same bank; `mainreg1` runs. At 5 hours for eight lineages the other 40 need about a day.

**Added to round 11 before its run (16:27 UTC).** *A habit or research?* `rec0b` is `rec0` with rows from which everything that came out of a training is removed (`mirror.py: blind`): improvers and deciders see what a child is, how it differs from its parent and where it was changed. Same histories, owners, purse, keys. What `rec0` finds is credited to reading outcomes only if its deciders beat the blind ones of the same generation (J, owners as units, lower bound above zero). If they do not, what was found is a good general habit of mutation, and it is reported as that. In the paid loop the same decider also gets the scores of the paid graphs exchanged among each other (`@shuffled`): it has to lose its lead over evolution.
`cdev0` failed after 14 minutes in its printing (the library entered twice); nothing had been read but the library's own loss at 8 rows on known mechanisms, 1.0286. Restarted with the same problems.

### The rival's round size and parents (`riv0`, read 16:30 UTC; 32 known + 32 new problems, purse 200000, one seed)

Loss of four deployed graphs, known / new / mean: rounds of 96 from the best 12 .4659 / .5430 / .5045; rounds of 48 .4582 / .5528 / .5055; **rounds of 24 .4531 / .5468 / .5000**; 48 from the best 4 .4651 / .5593 / .5122; 48 from the best 32 .4579 / .5475 / .5027. No difference to rounds of 96 has a bound on one side of zero (24: +.013 [-.004, .030] known, -.004 [-.019, .011] new). By the rule written before (best mean over both parts) the rival is evolution in rounds of 24. Because this is within noise, the paid comparisons carry rounds of 24 and of 96, and whoever claims to be better has to beat the one that does better there. The four best parents alone are the worst choice: too narrow.

### Round 11 (B): improvement does not make improvement better (`rec0`, read 16:45 UTC)

Eight owners with disjoint histories, three generations, frozen ancestors on the same new histories, purse 100000. Private loss after picks of 6, 12 and 24 of 96, mean; chance .4574 known / .6557 new, all 96 trained .4388 / .6404.

| generation | improver | known | new | over I_0, known | over I_0, new | trainings |
|---|---|---|---|---|---|---|
| 1 | I_0 | .4467 | .6466 | | | 334 |
| 2 | I_0 | .4468 | .6467 | | | 268 |
| 2 | I_1 | .4462 | .6462 | +.0006 [.0001, .0010] | +.0005 [-.0000, .0010] | 208 |
| 3 | I_0 | .4463 | .6465 | | | 292 |
| 3 | I_1 | .4467 | .6465 | -.0004 [-.0009, .0001] | +.0000 [-.0005, .0006] | 190 |
| 3 | I_2 | .4468 | .6466 | -.0004 [-.0008, -.0001] | -.0000 [-.0005, .0005] | 196 |

By the rule: the first step has a bound above zero on known mechanisms only, the second is none. **No recursive improvement.** What holds: every improver, the untouched one included, makes a decider that picks better than chance by .011 [.008, .013] known and .009 [.006, .012] new, half of what training everything gives.

**Two explanations.** (s) *No room*: with 12288 rows a mirror problem is solved equally well by any reasonable graph, so the quality of the improver cannot show. (t) *A decider that is no help there*: it learned from research on ordinary problems, picks larger graphs (190 to 208 trainings instead of 268 to 292 for the same purse) and finds nothing better on a problem of another kind. **Cheapest test:** `rec0s`, same histories and keys, nobody searches: the four best of the 64 first graphs are deployed. If they are as good as what I_0 makes (difference below .001), it is (s), and a recursion needs a problem T on which the graph matters; if I_0 gains .002 or more over them, there was room and it is (t), and the price of a child has to enter what the decider is asked.

**Round 11 (A), fixed before the run (16:45 UTC):** `are1`, seed 12, purse 200000, 64 new and 64 known problems nobody has used. Main comparison: the decider of generation 1, owner 0, rounds of 24, on the new problems, against the better of evolution in rounds of 24 and of 96. Next to it the same decider with the scores of the paid graphs exchanged (`@shuffled`). What it says about reading holds only if the exchange costs it its lead.

### Why nothing compounded: there was no room (`rec0s`, `rec0b`, read 16:57 to 17:10 UTC)

**Explanation (s) holds.** Where nobody searches and the four best of the 64 first graphs are deployed, the decider reaches .4465 / .4462 / .4462 known and .6467 / .6460 / .6464 new in generations 1 to 3. Not one improver beats that, owner by owner; I_0 in generation 2 is worse (-.0006 [-.0009, -.0003]). So the gain of .011 and .009 over chance comes from the histories and from the 128 numbers I designed, **nothing of it from the researcher's search**. `recur.py` cannot show recursion on this problem, whatever the improver; it is closed as a test of recursion. My second condition ("not worse than") could also have been met by a tie, as R000039 says; that rule is withdrawn for later rounds.

**What reading outcomes is worth** (`rec0b`: the same without anything that came out of a training): the blind decider gains .0083 known and .0061 new over chance. Seeing over blind, owners as units, generation 1: +.0024 [.0015, .0033] known, +.0030 [.0022, .0038] new, and between .0017 and .0032 in all six comparisons. So three quarters of the gain on known and two thirds on new mechanisms are a general habit of mutation.

**R000039/F86 accepted.** J lets the second pool see children of the first that were never paid; it is a ranking of recorded pools and no value of a paid run. Every further claim about descendants is made in the paid loop only.

### The forecaster (`lean_all`, 192 wide, 3000 steps; read 17:10 UTC, the blind twin is still in training)

24 of 96, both pools: over chance +.0097 [.0070, .0124] known, +.0095 [.0052, .0138] new (all 96 trained: .0116 / .0110); over the closed-form screen +.0090 / +.0055 [.0009, .0100]; with another problem's outcomes it loses .0058 [.0006, .0110] known, .0039 [-.0002, .0081] new. First half of rule (q) is met; the comparison with `lean_nothing` decides.

### How a carried graph is deployed (`cdev0`, 192 + 192 problems, my own worlds)

At 32 rows, structure from a source of the same mechanism against one of another mechanism: alone (solve and descent, four graphs) +.110 [.081, .139] known, +.101 [.062, .141] new; as half of the library +.026 [.018, .035] and +.013 [.002, .023]. Against the library alone: +.021 [.013, .029] known, **+.005 [-.005, .016] new**. At 8 rows (solved, half of the library) +.010 [.005, .015] and +.006 [-.001, .014]. So structure transfers clearly, on mechanisms never practised too, but there the library is hardly beaten. Frozen for T1 before its search: four graphs, half of the weight, at 8 rows solved, at 32 rows solved and trained (decay 2). Replay uses the procedure of 32 rows on the eight distinct rows (copies would leak into leave-one-out scores and make replay look worse than it is).

### Round 12: does what was found make the next research better? (rule written 17:13 UTC, before any of its numbers)

**Limitation.** Every problem starts from the same 64 graphs, chosen this morning at 32 to 128 rows. Research on 2048 practice problems has found thousands of others; nothing of that reaches the next problem. **Explanations.** (u) What is found is particular to its problem; a better start set is only a better selection of anything. (v) What is found contains computations that later problems need, also with new mechanisms. **Test** (`memory.py`, then `arena.py` with a purse that also pays for the first graphs): three memories of 64: *old*; *kept*, chosen greedily by held scores on 96 fresh practice problems from the 64 and graphs tried in the recorded research at random; *found*, chosen by the same rule from the 64 and as many graphs that were the best of their problem. Without search first, then in the loop with the same rival proposer (evolution, rounds of 24).

**Decisions, new mechanisms, in the loop, 64 problems nobody used:** (v) if *found* beats *kept* and *old* with lower bounds above zero: memory made by its own research is what is passed on, and the recursion test is: the same parent memory, the same new practice problems and purse are given to the researcher that starts from *old* and to the one that starts from *found*; whose resulting memory makes a third, fresh researcher better on untouched problems, all paid live. (u) if *found* is not better than *kept*: selection explains it, and the memory has to hold parts of graphs (operations) and not whole ones, as the CPU worker proposes. If only *known* mechanisms gain, it is reported as practice, not as discovery.

### Round 10 is decided: outcome (r), reading adds nothing to picking (`ten`, 17:19 UTC)

Same recorded pools, paired by problem, 128 problems a part. Private loss after 24 of 96, new mechanisms: chance .6514, closed-form screen .6474, best by the parent's score .6462, **investigator that hears everything .6419, its twin trained the same way and told nothing .6419**, small deciders of `rec0` .6422 and blind .6446, all 96 trained .6404, best possible pick .6393. Hearing over blind: .0000 [-.0016, .0016] new, +.0003 [-.0011, .0018] known; with 12 picks +.0012 [-.0048, .0072] and -.0001 [-.0019, .0018]. The first half of rule (q) holds (+.0040 [.0013, .0066] over half of what everything would give), the second does not. **(r):** what was learned is a general sense of which graphs are good. The harm done by another problem's outcomes (.004 to .006) showed sensitivity, not use.

**Consequence.** The blind twin is the rival of anything that claims to read. It and the informed one are within .0026 [.0010, .0042] of the best possible pick, so choosing among chance children has no room left; this is the second round on that proxy, and it is left. `lean_scores`, `lean_rows` and `wide_all` were stopped half-way (17:19): no result of theirs could change this decision. What remains open-ended is what is *written* and what a problem *starts from*: round 12.

### Round 11 (A): the decider does not help live (`are1`, new mechanisms, 64 problems, read 17:36 UTC; the known part still runs)

Loss after deployment, purse 200000: evolution in rounds of 24 **.5102**, of 96 .5222, decider of generation 1 .5348, with exchanged scores .5185. Decider against the rival: -.0246 [-.0529, .0037]. Not better, rather worse, and it does not lose by exchanged scores. The gain on recorded pools vanishes in the loop, as R000039 expected: it was trained on the first two rounds and meets twenty, it buys larger graphs (442 trainings instead of 582) and chooses more of the same. Dropped.

### Round 12, without search: a memory made by its own research carries over to mechanisms never practised (`mem0`)

From 1024 recorded problems of known mechanisms: 320 graphs that were the best of their problem, 320 tried there and picked by chance; all rated on 96 fresh practice problems; 64 chosen by one greedy rule. The found memory keeps 1 of the 64 old graphs, the kept one 21. Private loss of the graph with the best held score, 128 fresh problems a part, no search:

| memory | known | new | training the 64 costs |
|---|---|---|---|
| old | .4168 | .6432 | 32700 |
| kept (same rule, chance picks) | .3806 | .6082 | 37100 |
| **found** | **.3528** | **.5714** | 40300 |
| found over old | +.064 [.046, .082] | **+.072 [.055, .089]** | |
| found over kept | +.028 [.020, .035] | **+.037 [.024, .050]** | |

The unit is the problem, there is one memory of each kind (one lineage), and the found graphs cost a quarter more to train; the loop decides with a purse that pays for that (`are2`: 230000 for everything, 64 new and 64 known problems nobody used, main comparison on the new ones, against *kept* and *old*, evolution in rounds of 24 for all). Making it cost 1024 problems of recorded research and 704 x 96 rating trainings; both are in the record and will be set against the savings.

### Round 12 in the paid loop, new mechanisms (`are2`, 64 problems, purse 230000 for everything including the first graphs; read 17:55 UTC)

| memory | after deployment | before search | trainings |
|---|---|---|---|
| old | .5754 | .6547 | 565 |
| kept | .5549 | .6255 | 487 |
| **found** | **.5378** | .5883 | 477 |

Found over old **+.0375 [.0105, .0646]**; found over kept +.0171 [-.0001, .0343]; kept over old +.0205 [.0009, .0400]. **By the rule (both lower bounds above zero) outcome (v) is NOT reached**: the comparison with *kept* misses by .0001. The found memory reaches at a quarter of the purse what the old one reaches with all of it (.5662 at 57500 against .5861).

**Replication, fixed at 17:56 UTC, decides alone.** `mem1`: a second pair of memories from the other 1024 recorded problems, other rating problems. `are3`: both pairs on 128 new targets (seed 31). Main number: for every target the mean over the two pairs of kept minus found; (v) if its lower bound is above zero. Reported apart: each pair alone.

### Round 13: live descendants on the memory (`dsc0`, rule written 17:56 UTC, before its run)

Six lineages with disjoint practice problems, three generations; in each one the frozen improvers I_0, I_1, I_2 do research on the same new problems with the same purse (100000, first graphs included) and keys; the resulting memories are compared on 64 targets with new mechanisms, all live and paid (`descend.py`). Owners and targets random (`crossed`, covers the truth in 94 to 99% of simulated cases). A test holds that the same improver under two names does the same.

**What it can and cannot show (R000040/F87).** From generation to generation only the memory changes; how children are written and what is kept (U) stays as I wrote it. A gain is *memory that makes research better*, never an improved procedure of improving. The crossed test of M and U comes after there is a U that the system made itself.

**Decisions.** (1) *Research improves the researcher*: line over old. (2) *The improved one improves a fresh parent better*: late over early. (3) *Not by handing down graphs*: late new over early new. (4) *It compounds*: late over mid and mid over early, and line over practice (equal practice without recursion). Each needs a lower bound above zero. (1) alone is learning from practice. (2) without (3) is inheritance. If (2) holds and (4) does not: one step, no compounding. If `blind` (graphs left by chance) does as well as late, outcomes do not matter and none of it counts.

### Round 14: can a few paid trainings tell which KIND of computation a problem needs? (rule written 17:59 UTC, before its data)

**Limitation.** Nothing the investigator reads has yet changed what it does for the better: among small edits of the present best, a blind habit chooses as well (round 10). But those children resemble each other. The graphs of a memory do not. **Explanations.** (y) Outcomes of a few graphs identify what sort of computation a problem needs, and the best next graph depends on it. (z) Good graphs are good everywhere; one fixed order is as good as any choice that listens.

**Mechanism and cheapest test.** `atlas.py`: 768 fixed graphs (64 old, 704 found) trained on 256 practice, 64 known and 128 new problems, each once. Because the graphs are fixed, every strategy can be replayed exactly and sees nothing it has not paid for (this is not the flaw of R000039: there the next pool was made from unpaid children; here nothing is made from anything). Strategies: chance; the best *fixed order* (greedy on practice, that is what a memory of 64 is); *conditional*: a Gaussian over the scores of all graphs, mean and covariance from practice, conditioned on what was paid, next graph by expected improvement; the same with another problem's outcomes (foreign).

**Decisions, new mechanisms, private loss of the best held graph after the operations of 16, 32 and 64 graphs of the fixed order, mean over the three.** (y) if conditional beats the fixed order with a lower bound above zero and .005 or more, and loses with foreign outcomes: the recurrent investigator is trained in replay on practice problems to choose what to pay for, against this Gaussian as the strongest simple rival, and then acts in the paid loop. (z) otherwise: choosing by outcomes is given up in this regime as a whole, also for the investigator, and effort goes into what is written and what is remembered.

### ERRATUM to rounds 12 and 13 (18:16 UTC): places in a memory were filled by the order of a list

An independent reader of the code found this; I checked it on the stored memories. When no further graph raised the best score of the set, `memory.choose` took the first one in the list, not the best one.

- **`mem0`, kept:** 48 places by merit, then 16 old graphs in list order (0, 1, 2, 3, 4, 6, 8 ... 19). *Found* never ran out of merit. The fault weakens *kept* only, so it favours the comparison I wanted to win. **Withdrawn as evidence: found over kept, offline (+.072 is over old and stands; +.037 new is over kept and does not) and in the paid loop (+.0171).** Found over old (+.0375 [.0105, .0646]) does not depend on it.
- **`dsc0`:** 38 of 64 places of the first generation were filled this way, and the order differed between arms: late over mid and late over blind would have come out too high. Stopped at 18:11 in owner 0 after two generations. I had seen the composition of its memories, no judged loss. Its partial file is deleted, its log kept. **`mem1`** (unfinished) and **`are3`** (never started) are stopped too.
- **"New" graphs** could be known computations: an edit returns the parent's computation in 9 to 12% of cases. Now compared by canonical form with the improver's memory and the parent's.
- **"At a quarter of the purse" was wrong:** the axis left out the first graphs. It is about 98000 of 230000, 43%. The axis now includes them.
- **Only four families** are behind "new mechanisms" (gain over kept in `mem0`: waves .063, select .055, order .016, twohop .016), and two of them share parts with practised ones. Intervals speak about new problems of these four.

Repair: equal gains go to the better average; when the problems are covered, a second cover begins. Tests fail with the old rule (`test_memory.py`).

**Round 12, replication, new rule (replaces `are3`; written before `mq0` ended, no loss of it seen).** Four memories from four disjoint quarters of the recorded practice problems (`mq0` to `mq3`, 512 each, own rating problems), all on the same 128 new targets (`are4`, seed 37). Memories and targets are both samples (`evidence.crossed`, `memories.py`). (v) if kept minus found has a lower bound above zero. The first two quarters lie in the half that `mem0` used, so each memory is also shown alone; likewise each family.

**Round 13, corrected (`dsc1`, seed 43, replaces `dsc0`).** Decisions (1), (2), (4) as written. **(3) is reduced:** late new over early new rules out *copying* only. The graphs are still edits of handed-down ones, so it cannot show that a better way of working exists. That stays the question of U x M.

### Round 15: the system writes its own changes (`are5`, rule written 18:18 UTC, before `inv0` ended)

First test of a U the system made: the editor of `inv0` (trained on 2048 recorded histories; reward: the investigator's own forecast, distance to chance penalised) against evolution's edits, same memory (`mem0.found`), same purse 230000, 64 new targets. *writes*: eight times as many are written as are trained, the forecast picks; *blurts*: everything written is trained. What speaks against it beforehand: choosing by that forecast lost live (`are1`). **Decision:** a lower bound above zero for either over evolution: U x M crossed on fresh parents. Otherwise a write rule taught by the forecast is closed, and the next U changes the *size* of the steps (parts found on other problems as single edits), not the odds of small ones.

### Diagnostic `rea0` (privileged, written 18:19 UTC before it ran): is the right graph missing, or does it not learn?

**Limitation.** On new mechanisms the best of 768 graphs is far above what label noise forces (first 32 problems of `atl0`: twohop .80 with even odds 1.05; even private labels find nothing below .78 among the 768). **Explanations.** (A) The fitting graph is not among those found. (B) It is, or could be, but does not learn in 150 updates of 128 rows. **Falsifier.** For the four *development* mechanisms I write solutions in the language by hand and train them, and the best found graph, on the same problems from 16 starts for 150, 600 and 2400 updates (`reach.py`). These graphs never reach a learner, a memory or a claim. Sealed mechanisms stay closed.

**Decisions a family.** Hand-written at 150 updates .05 or more below the best found: (A), search is the limit, and larger steps are worth building. Hand-written no better at 150 but .05 better at 2400: (B), and trials as short as these mislead the search about good graphs; then the learning procedure or the trial length is the thing to change. No better anywhere: the language or the learning rule does not carry this mechanism.

### `are2`, known mechanisms (64 problems, done 18:23 UTC)

After deployment: found .3326, kept .3407, old .3566. Found over old **+.0240 [.0069, .0412]**. Kept over old +.0159 [.0011, .0307]. Found over kept +.0082 [-.0059, .0223], and void in any case because the control was weakened (erratum). So: graphs left by research on other problems make research on a new problem better at equal total cost, on known (+.024) and on new mechanisms (+.038). Whether they must be the *best* ones, or any that research tried, is what `are4` decides.

`inv0` (editor): its children are worth more to the forecast it was taught by (best 12 of 96 on new mechanisms: -.129 against -.225 for chance, in units of .1 nat), so about .01 nat by its own teacher's opinion. Live test: `are5`.

**Read 18:45 UTC (`rea0`, 48 problems, 16 starts).** Private loss of the start with the best held score, hand-written (better of two) against best found, at 150 / 600 / 2400 updates: twohop .870 / .833 / .804 against .778 / .782 / .776; select .653 / .593 / .592 against .369 / .348 / .337; order .579 / .519 / .509 against .532 / .488 / .496; waves .821 / .774 / .719 against .692 / .630 / .618. **No better anywhere: third outcome.** The graph that *has the form of the mechanism* does not learn it; the found graphs are approximations that do learn. What the search finds is therefore bent by what the ordinary learning rule can train, and searching longer for graphs does not touch that. The next question is why (`why0`): the lower bound from label noise, and the same graphs under other rules, one change at a time (decay .5 keeps weights small, while picking one position needs large ones). Outcome that matters: a rule under which the hand-written graph beats the best found one by .05 or more. Then the learning procedure becomes a part that the investigator varies and learns together with the graph. If no rule does it, the language's operations are the limit.

### Round 15, read: a write rule taught by the forecast is closed (`are5`, 64 new targets, 19:00 UTC)

Evolution .5509, *writes* .5625 (-.0116 [-.0238, .0006]), *blurts* .5559 (-.0050 [-.0161, .0060]). Deciding cost 27 to 40% of the purse. No lower bound above zero: closed as fixed beforehand. No U x M cross with this U.

### `why0` (privileged, 32 new problems, 600 updates, 8 starts): the best rule depends on the graph

Label noise alone forces .152; the best start found anywhere is at .52 to .57. **Order:** hand-written graph .553 under the ordinary rule, **.427** with step .03 and decay .02; the found graph under the same change goes from .561 to **.781**. Together with its own rule the right graph beats the best found one by .13. **Select:** decay .02 takes the hand-written graph from .829 to .425 (step .03), the found one from .412 to .336; the found one stays ahead. **Waves:** large single gains of some starts (.787 to .633), found one ahead. **Twohop:** nothing moves (.80, lower bound .12). So the outcome that matters came for one of four mechanisms. In the search every graph was judged under one rule, and so graphs that need another one were thrown away.

### Round 16: search over graph and learning rule together (rule written 19:04 UTC, before `tun0` and `are6`)

**Limitation.** What the search can find is bounded by one learning rule for all. **Explanations.** (p) Graph and rule must fit each other, so they must be searched together. (q) The ordinary rule is just not the best one; one better rule for everybody gives all of it. **Mechanism.** A child inherits its parent's rule (six ladders: step, decay, size of the start, relative steps of maps, marks, reader); its graph changes with chance 2/3, its rule by one step with chance 1/2 (`lab.coupled`). The rule is part of the exported sentence and is used by the fresh deployed learner. **Test** `are6`: 64 new and 64 known targets, memory `mem0.found`, purse 230000. Arms: *coupled*; *evolution* (graph alone); *rules* (rule alone, first graphs kept); *always* (evolution under the one best rule that `tun0` finds on practice problems over trial, choice and deployment).

**Decisions (new mechanisms).** (p) coupled over evolution and over always, both lower bounds above zero: how a graph learns becomes part of what is researched and remembered. (q) always over evolution, coupled not over always: that rule becomes the ordinary one for all arms from then on; it is my tuning, not the system's discovery. Neither: the interplay seen in `why0` is out of reach from these first graphs, and what a graph starts from (carried weights, F88's operations) is next. Against (p) speaks beforehand: the memory was chosen under the ordinary rule, and 24 children a round now cover a larger space.

**19:19 UTC, a weakness of my own that lies under every v3 round.** `tun0`, half done (32 practice problems, trial, choice and deployment under one rule): the ordinary rule (step .01, decay .5) .3674; step .03 without decay **.3090**; every decay of .1 or less is better than .5 at steps up to .03. The rule had been taken from an earlier minibatch test (`grow.py`) and not been questioned since. Comparisons made under it stay what they are, comparisons between arms with the same learner, but their absolute losses are too high and their sizes may change.

**Therefore stopped at that minute: `are4`** (one of eight batches and one arm seen: found .637, kept .638 for `mq0`, which says nothing), **and `dsc1` before its start.** Not because of a result: they would spend about eight hours on questions about a learner that may be replaced today. If round 16 ends in (p) or (q), the four memories are chosen again under the new rule and the same comparison is made with it, on fresh targets (seed 53); if it ends in neither, `are4` is run again as written.

### Round 17: what a graph starts from (`starts.py`, rule written 19:23 UTC, before `sta0`; a toy run on 16 other problems with 16 donors was seen: carried -.02 behind fresh, interval ±.07)

**Question.** A right graph often does not learn from random weights. Would a memory be worth more if it kept, with each graph, the weights it had learned on *some* practice problem? **Arms**, same 64 graphs (`mem0.found`), same rule, same trials (150 updates, twice each), the best four deployed from the same kind of start (1000 updates): *fresh*; *carried* (weights from a donor problem drawn by chance; the reader always fresh); *scrambled* (the same numbers in another order: size without content). 32 donors, 64 new and 64 known targets. **Decision (new mechanisms).** Carried over fresh and over scrambled, both lower bounds above zero: weights go into the memory and round 12 is asked again with them. Otherwise carrying weights from *unmatched* problems is closed in this regime; matching the donor by paid outcomes is a different question and only opened if a privileged look (the donor of the same mechanism, known part) shows room.

### Round 14, read (19:31 UTC, `chg0`): outcome (z), one good order is as good as listening

Private loss of the best held graph, mean over purses of 16, 32 and 64 graphs, 128 new problems: fixed order .6137, conditional .6197 (-.0060 [-.0135, .0015]), foreign outcomes .6415, best mean .6721, chance .6500, the best held of all 768 .5962. Known (64): conditional over fixed +.0039 [-.0005, .0082]. The outcomes do say something (own over foreign +.0218 [.0138, .0297] new), but nothing that the order did not already have, and the whole room above it is .0175. **Choosing what to pay for by outcomes is given up in this regime**, for the investigator too, as fixed beforehand. All of this under the ordinary learning rule.

### `tun0`, read: the best single rule on practice problems

Step .03, no decay, marks (P, C) at a third of the step, else ordinary: **.3081 against .3674** for the ordinary rule (32 practice problems, 16 graphs each, trial, choice and deployment; the best of 40 rules on the same problems, so a little flattering). `are6` started 19:30 with it as *always*, `sta0` uses it too.

### The missing rival (`usu0`, rule written 19:33 UTC before its run and before any result of `are6` but one arm of one batch)

At 2048 rows every comparison so far was among users of my graph language. What an experienced practitioner gets from the same rows was never measured; that is a gap in the evidence, not a detail. **Rival:** ten networks (dense 64 to 512 wide, transformers 32 to 128 wide), forests, extremely random trees, boosting (`conventional.py`); order of the portfolio greedy on 32 practice problems; on a target the first six are trained on three quarters of the rows, the same held quarter chooses the four best (configuration and length), these are trained again on all rows, mixture, same judge, **same 128 targets as `are6`**. Its operations are counted, not capped. **Reading.** If it is better than *evolution* and *coupled* on new mechanisms with a lower bound above zero, then nothing found so far in this regime is an absolute gain, whatever its gains inside the language, and I say so at the top of the results; the first task is then why (capacity of width 16, optimisation, or ensembling). If it is worse, its margin is the absolute gain at these rows.

**Round 16, stricter by request of R000042/F89 (19:43 UTC; seen so far: one batch of 16 targets, coupled .532, evolution .569, rules .527, always .511).** (p) also needs coupled over *rules*, lower bound above zero, before anything is credited to changes of the graph. Six ladders set by hand are my design in any case: a gain of (p) is joint search, not a discovered way of learning and no recursion.

### Round 17, read (19:51 UTC, `sta0`): weights from unmatched problems do not help, closed

New mechanisms (64): fresh .5655, carried .5752 (-.0096 [-.0372, .0180]), scrambled .5672. Known (64): fresh .3287, carried .3425 (**-.0138 [-.0264, -.0012]**, harm), scrambled .3391. A typical start is worse with carried weights than with scrambled ones (-.015 new, -.026 known), so it is what the weights *say* that misleads, not only their size. Closed as fixed beforehand.

**`usu0`'s portfolio, seen 19:51 UTC before any of its targets:** on practice boosting -.503, dense 512 with dropout -.536, forests -.546, my transformers only -.67 to -.74: they overfit. A rival that is badly regularised is no rival. `usu0` ends as registered; **`usu1`** adds 48 networks drawn by chance over size, step, length and regularisation (`wide=48`), ordered on the same 32 practice problems, else identical. **The better of the two on the practice problems counts as the conventional rival**, whichever does better on the targets.

### Round 16, read on new mechanisms (20:03 UTC, `are6`, 64 targets): outcome (q)

| arm | after deployment | trainings |
|---|---|---|
| evolution, ordinary rule | .5006 | 500 |
| rules alone | .4746 | 378 |
| coupled (graph and rule) | .4747 | 437 |
| **always: evolution, one rule tuned on practice** | **.4569** | 536 |

Always over evolution **+.0437 [.0208, .0667]**, over coupled **+.0177 [.0039, .0316]**, over rules +.0176 [.0050, .0302]. Coupled over evolution +.0260 [.0107, .0412]; coupled over rules -.0001 [-.0053, .0051]. So searching graph and rule together gives nothing that changing rules alone does not give, and one better rule for all is better than both. (p) fails, (q) holds: **from now on every arm uses step .03, no decay, marks at a third** (`learn=2.0.1.1.0.1`). This is my tuning on practice problems, not a discovery of the system, and it is the largest single gain at these rows so far, which says how much the earlier rounds were held back by a careless default.

### `hit0` (privileged, rule written before its run): is it luck of the start?

*Select* has about eleven true numbers, 1536 rows are plenty for it, and the graph of its form ends at .42 to .59 (lower bound .25). **Explanations.** (A) Few random starts lie near enough; then the best of 64 or 256 starts by held score gets near the bound. (B) The descent itself fails from everywhere. **Decision.** Hand-written with 256 starts .05 or more below the found graph with 256 starts, in at least two of four mechanisms: starts become something a researcher buys (the number of a random start can be exported, no trained weight), and the purse is shared between graphs and starts by a tested rule. Otherwise (B), and the way of fitting itself has to be another one.

**Round 12 under the tuned rule (`mr0` to `mr3`, `are7`, `mrs7`; fixed 20:04 UTC, replaces `are4`).** As written for `are4`: four memories from four disjoint quarters of the practice records, chosen under the tuned rule, on common new targets (seed 53), memories and targets both random; (v) if kept minus found has a lower bound above zero. 64 targets instead of 128, to keep it near an hour: with four memories the interval is set by the memories, not by the number of targets.

### `hit1`, read (20:37 UTC; privileged, 32 problems, 256 starts of two sizes): not luck, outcome (B)

From 1 to 256 starts, chosen on held rows, hand-written graphs move from .587 to .586 and .417 to .424 (*select*), .483 to .431 and .527 to .457 (*order*), .738 to .742 (*waves*); *twohop* stays above .81. More starts are not what is missing, so the purse is not shared between graphs and starts. **What stands out:** *select* ends at the *same* loss from every start, .587 for the plain graph and .42 with one more layer before the reader. A start-independent plateau far above the lower bound of .247 speaks for something systematic: a part that is reached but converges slowly, or a form that cannot say the answer. (Under the tuned rule the *found* graphs trained alone for 1000 updates on three quarters of the rows also overfit badly in some families, .97 on *order*; the mixture of four hides that.)

### Round 18: the form of the reader was the limit (found 20:50 UTC; rule written before `tun1`, `are8`, `usu2`)

**Why *select* stops at .587 from every start.** Given the TRUE selected vector, the best possible last layer (solved to its optimum) still gives .728, .635, .500, .415, .440 on the five problems, lower bounds .342, .212, .254, .169, .171. No descent, rule, start or graph can repair that: in two thirds of the problems some answers are random (0, 5 or 10%), and a linear softmax that is sharp at the boundary pays without limit for every random answer far from it, so it stays flat. With a reader that sets aside a *trained* share of the answers as random, p = (1 - e) softmax + e / k, the same descent on the same features ends at .404, .379, .285, .215, .208 (5000 updates) and .503, .539, .325, .303, .281 (1000).

**What this means.** Every graph of every v3 round at these rows was judged through a reader that could not say the answer; part of what the search invented was a detour around it. This is a fault of my language, found by a privileged look at development mechanisms, and its repair is mine, not the system's. A share of random answers is an ordinary part of robust statistics, but I also wrote the worlds in which it is true, so **the rival gets the same reader** (`usu2`, share=1: every network with and without it, trees with more even mass, chosen on practice).

**Steps.** (1) `tun1`: the step of the share and the other ladders around the tuned rule, on the same 32 practice problems. (2) `are8`: evolution with the best of `tun1` on the targets of `are6` (seed 61; paired with its arm *always*). (3) `usu2` on the same targets. **Decisions.** Share over no share, lower bound above zero on new mechanisms: it is the common learner of all arms from then on, and rounds 12 and 13 are asked with it. Against the rival: absolute gain only if the lower bound against the better of `usu0`, `usu1`, `usu2` (the one best on practice) is above zero.

### The conventional rival, first reading (21:03 UTC)

`usu0` (as registered, badly regularised networks): new .5203, known .3836, worse than every arm of `are6` on known (always ahead by .102 [.051, .152]); 1.9 million million operations a problem, eight times ours. **`usu1` (networks drawn over regularisation, ordered on practice) is another matter:** best single on practice a transformer 128 wide, 3 deep, .377 (boosting .503); first two of eight batches of targets .505 and .275 where *always* has .511 and .323. It uses about 14 million million operations a problem, 55 to 60 times ours. So at unlimited work the graph searches are probably **not** the best learner at these rows, and I will say so if it holds.

**Both readings are needed.** `usu3` (cap=240000, written now, before its run): the same rival under the purse that the arms of `are6` have all in (239000 to 243000 million operations): 60 small networks, 70% with the share of random answers, the plan (what is tried, how many are trained again) chosen on the 32 practice problems so that it always fits. **Decisions.** At equal operations: ahead or behind by a lower bound above zero, new and known apart. At unlimited work: `usu1`/`usu2` as they are.

### `hit2` (privileged): with the repaired reader finding is the limit again, in part

64 starts, 1000 updates, hand-written against found graph: *order* .392 to .425 against .740; *twohop* .753 against .980 (single learners overfit badly here); *select* .345 against .377; *waves* .698 against .653. Before the repair it was .43 / .93, .81 / 1.05, .42 / .35, .74 / .65. *Select*'s graph moved from .42 to .345 (bound .247). The found graphs were chosen under the old reader.

### Absolute quality at 2048 rows, new mechanisms (64 targets, seed 61; read 21:30 UTC)

| learner | loss | operations a problem (millions) |
|---|---|---|
| `usu1`, tuned transformers, unlimited | **.4336** | 13500000 |
| *always* (graph search, tuned rule) | .4569 | 241000 |
| `usu3`, the first configuration alone, trained once | .4674 | below 209000 |
| *coupled* | .4747 | 239000 |
| `usu3`, conventional under our purse | .4830 | 209000 |
| *evolution*, ordinary rule (all earlier v3 rounds) | .5006 | 243000 |

`usu1` over evolution +.067 [.031, .103], over coupled +.041 [.010, .072], over always +.023 [-.010, .057]. Under our purse the conventional portfolio is behind always by .026 [-.005, .057] and level with coupled and evolution. **So: nothing that was found in this regime (memory, evolution, choice, writing) is an absolute gain. The whole search is about level with one small network at the same price, and behind a tuned one at 56 times the price.** What rounds 5 to 17 measured are gains among users of one weak learner. That is the main result of these rounds and stands at the top of RESULTS.

### Round 18, outcome (21:41 UTC): the repaired reader is not an improvement of the loop

`are8` (share of random answers, rule 1.0.0.1.0.1.2 from `tun1`) against the arms of `are6` on the same 64 + 64 targets: over *always* (rule 2.0.1.1.0.1, no share) new **+.0048 [-.0061, .0157]**, known -.0020 [-.0217, .0177]. The rule of 20:50 asked for a lower bound above zero on new mechanisms: **not met**. The privileged look was right about the form (a linear softmax cannot say these answers) and wrong about what follows from it: mixtures of four searched graphs already went around it. The contrast also mixes two changes (the share, and two other steps of the rule), so it would not have shown which one did it. No further tuning of the common learner.

**Rival under our purse** (`usu3`, 209000 of 240000 million operations used; it chose to train one final network): its planned portfolio minus *always* new +.026 [.001, .051], known +.077 [.041, .113]; minus `are8` new +.031 [.004, .058], known +.075 [.040, .110]. **But its best single network, trained once, is better on new mechanisms than its own portfolio (.4674 against .4830), and against that one we are not ahead: *always* +.011 [-.014, .035], `are8` +.015 [-.011, .041].** So on new mechanisms no gain at equal operations. On known mechanisms (the memory comes from practice on these eleven) +.093 [.057, .130] and +.091 [.056, .127]. Intervals by single problems, one seed, two arms of ours looked at.

**Corrections.** (1) 21:29, "nothing that was found in this regime is an absolute gain" holds for new mechanisms; on known ones the search from a memory is ahead of the rival at equal operations, and level or ahead of `usu1` at 56 times the operations in its first three batches (unfinished). (2) 21:02, "finding is the limit again" was too quick: `hit2` compared hand-written graphs with *atlas* graphs. The paid loop reaches .210 on *select*, .618 on *twohop*, .575 on *waves* with its mixtures, the hand-written graphs alone .345, .753, .698, though on other problems. Only on *order* (.485 against .392) do they look better.

### Round 19: is it finding or fitting? (rule written before `lim0`; privileged diagnosis, 64 new targets of seed 61)

**Limitation.** At equal operations the loop is level with one small network on new mechanisms, far above the bound of .15. **Two explanations.** (A) *Finding*: the right computation is not among the graphs that are tried; then an investigator that reads errors and proposes structure has something to win. (B) *Fitting*: the right computation, even if it were there, is not learned from 2048 rows with this deployment; then no proposer can help, and what remains to be learned is how to divide operations between trying and training.
**Cheapest falsifier** (`limit.py`): the same evolution from the same 64 first graphs, two of them replaced by (*right*) the two hand-written graphs of the problem's true mechanism, (*wrong*) those of another mechanism, (*found*) nothing replaced, a replay of `are8`. Everybody deploys at 1000 updates and, outside the purse, at 4000; for *right* also with the hand-written graphs forced into the four.
**Decisions.** (r) *right* over *wrong* at 1000 updates with lower bound > 0 and at least .02: (A); that number is the room for a proposer, and the next round trains one that proposes from errors. (s) Upper bound of *right* over *wrong* below .02 and 4000 over 1000 updates with lower bound > 0: (B); next round: the investigator's choice between more trials and longer training, by forks. (t) Neither: this regime has no room for an investigator; I leave it and take tasks on which the information of a paid observation is worth something (contract, first row of the table).

*Before `lim0` a trial of the program on its first 16 problems with a quarter of the purse was seen (right over wrong +.006 [-.010, .021]); the rule above was written before it and stays.*

### Rival at unlimited operations, complete (21:51 UTC)

`usu1` known: .3079 at 14.3 million million operations. *always* .2819, ahead by .026 [-.011, .063]: level with a tuned transformer portfolio on known mechanisms at a sixtieth of its operations. On new mechanisms it stays behind or level (.4569 against .4336, -.023 [-.057, .010]).

### Round 20: is it the edited graphs, or the mixture? (R000044/F91; rule written before `edi0`)

**Limitation.** In `are6` the tuned rule gained in the mixture of four and lost for the first member (.5186 against .5125). **Two explanations.** (A) Editing finds structure the inherited pool does not have. (B) Four learners of whatever kind average out their errors; the edits are decoration, or only a way to select. **Falsifier** (`edits.py`): fresh targets of two new seeds (83, 84), 64 new and 64 known each, one inherited pool (64 graphs, `mem0.found`), one locked rule (2.0.1.1.0.1, my tuning, no share), the same path `research_episode -> export -> fresh`, rows, row order and slot keys:
*edited* (evolution, four best) | *repeated* (its first graph in all four slots, own weights each) | *pool* (no edits; the whole purse goes into further trainings of the 64, four best by mean held score) | *pool, repeated* | *pool, once* (four best after one training, nothing more spent).
**Decision (the supervisor's, taken as it is).** Structural search goes on if the edited mixture saves at least .01 over both *repeated* and *pool* on new mechanisms with lower bounds above zero. If one of them matches it, the simpler mixture stays and I turn to where a transferred operation is to be placed. If it passes, true against trained blind feedback at the same budget comes before any credit for investigation. Intervals that decide neither stay open.
**Checked before the run.** The first member of *edited* and of *repeated* is the same learner: equal at the start, within 1e-7 for 50 updates. Later rounding grows: the same call twice differs by up to .02 on a problem after 1000 updates, so no loop here replays bit by bit (*found* of `lim0` is `are8` only up to that noise). It is in the paired differences of all arms. One trial on 16 other problems (seed 3, a quarter of the purse) was seen before this rule: edited .556, repeated .577, pool .568.

### Round 21 (preparation, rule written 21:59 UTC before `qry0`): is a chosen observation worth anything here?

**Why now.** Every paid observation offered to investigators so far was either more rows by chance or another trial of a graph, and nobody could turn the second into a gain (rounds 10, 14, 15). Before an investigator is trained to choose observations there has to be a choice that is worth something, shown by ordinary means. **Two explanations of the flat results.** (A) In this regime no observation is much better than another. (B) The observations on offer were the wrong ones; labels of *chosen* inputs would be worth more than labels by chance. **Falsifier** (`query.py`, `shop.py`): a pool of 16384 unlabelled inputs that everybody may see, answers only for rows that were bought (tested: other answers change nothing). All start with the same 256 rows by chance, then buy up to 2048: *chance*; *split*, drawn in proportion to the disagreement of the four deployed learners (entropy of the mean minus mean entropy, an ordinary method); *half*. *chance* goes on to 8192: what labels are worth at all. 64 new-mechanism problems, seed 91, one rule for all, nothing learned.
**Decisions.** (i) *split* or *half* over *chance* at 2048 rows by at least .02 with a lower bound above zero: this is a regime in which a paid observation is worth something; the next investigator chooses rows, and its rival is this ordinary method, not chance. Two arms are looked at, so the bound counts only at 97.5%. (ii) Neither, but 8192 over 2048 by chance at least .05: labels are scarce but interchangeable; choosing rows is closed here. (iii) Neither: the loss does not depend on evidence at this size, fitting binds (see `lim0`). A trial with 8 problems up to 512 rows was seen before (chance .622, split .624, half .646).

### Erratum after an independent recomputation (22:11 UTC)

An agent that had neither my scripts nor my conclusions recomputed RESULTS.md from the raw records: 58 of 59 numbers agree, several labels were wrong. Checked by me and corrected there:
1. **"At equal operations we are not ahead of one small network" flattered us.** That network (transformer, 24 wide, 2 deep, 400 updates) costs .057 x 10^12 operations with its trial and its training, a quarter of ours; .21 is the bill of the whole plan. It was also called "trained once"; it is trained twice.
2. "Measured in the paid loop" stood over three rows that were not: the comparison with the blind twin (recorded pools), `chg0` (a fixed table), `sta0` (no search). And "choosing among chance children .000" is reading against a blind twin; against chance it is +.010 [.005, .014].
3. `sta0` does harm on known mechanisms (-.014 [-.026, -.001]); only the new part was on the page.
4. Found over old first graphs was seen once, with one memory; I had written "holds".
5. The practice behind the first graphs (138 x 10^12) is larger than that behind the rival (about 53 x 10^12) and was not mentioned. Four learners against one was not mentioned either: alone, our first member (.519) is behind the small transformer (.467).
6. Intervals over single problems and over blocks were mixed. Now blocks everywhere. *always* over the conventional plan on new mechanisms, +.026, is above zero by single problems and not by blocks: **not shown**.

### Round 22: is the lead on known mechanisms the memory or the rule? (asked by the CPU worker 22:12; rule written 22:12 UTC before `are9`)

*always* is ahead of the conventional rivals on known mechanisms, *evolution* from the same memory under the old rule is not (+.029 [-.018, .076] over the small transformer): memory and rule are confounded. **Missing arm** (`are9`): *always* with the same rule on the same 64 + 64 targets, but from the 64 old first graphs (`mem0.old`) instead of the found ones. **Decision** (known, 8 blocks): found over old with a lower bound above zero, and *old* not ahead of the small transformer with a lower bound above zero: the memory from practice carries the lead, my first gain in absolute quality from a part of the system (practice cost named beside it). *old* ahead of it as well: the lead is the rule, that is mine. Anything else stays open. New mechanisms are read the same way and cannot carry a claim (four mechanisms).

**The CPU worker's prediction for `lim0`, on record before its result:** right over wrong at least .05 in *order*, below .02 in *twohop*, *select*, *waves*. `lim0` will be read by mechanism beside its mean; the written rule stays. Its independent recomputation reproduces my means, and with whole mechanisms as units the lead on known ones stands (+.085 [.025, .145], 10 of 11), while on new ones four mechanisms give intervals of ±.10.

### Round 21, outcome: a chosen label is worth no more than one by chance (`qry0`, 64 new targets, read 22:35 UTC)

At 2048 rows *split* over *chance* -.005 [-.016, .006], *half* +.003 [-.004, .011]; at 1024 +.006 [-.001, .013] and +.006 [-.006, .017]. By chance: .732 at 256 rows, .621, .531, .470 at 2048, .454, .439 at 8192. Rule (iii): four times the rows give .031, less than .05. **At this size evidence is not the limit, and choosing rows is closed here.** (Below 1024 rows labels are worth .06 to .11 a doubling, and even there the ordinary method of choosing gains nothing.)

### Fitting the mechanism's own formula, outside my language (`frm1`, privileged, read 22:32)

Formula of the true mechanism, free numbers, soft choice, linear softmax on the score, 2048 rows, best of 64 starts and three step sizes by held rows; 3000 updates:

| | bound | start by chance | start at the truth | the same with a share of random answers: chance / truth |
|---|---|---|---|---|
| select (5) | .223 | .577 | .573 | .411 / .404 |
| order (7) | .146 | .546 | .546 | .474 / .477 |
| waves (11) | .139 | .493 | .310 | .424 / .200 |

For *select* and *order* the start does not matter at all: with the true numbers in place the loss stays far above the bound. It is not the valley. For *select* the reader is what is left (sharp borders between classes need large weights). For *order* it led to this:

### A fault in my worlds (found 22:33 UTC)

A score gets 1e-4 times the first number of the example, "so that discrete scores have no ties at the thresholds". Where a score has few values, a threshold falls INTO a heap of equal scores, and which class the heap gets is decided by that first number, which has nothing to do with the mechanism. Share of labels that turn when the tie breaker is turned round (4 x 64 fresh problems a group): ***order* .285 (87% of its problems), *prototypes* .478 (all)**, lookup .046, bigram .039, extreme .033, the others below .01. Who knows the mechanism *order* perfectly and does not notice that number cannot go below .441 (bound .136). The sealed mechanisms were not looked at; some of them have few values and will have the same fault.
**What it touches.** Comparisons between learners on the same targets stay what they are: comparisons on these targets. What falls is the reading of *order* as a mechanism of its own (a quarter of "new"), "the hand-written right graph does not learn it" (`rea0`, `why0`, `hit1`, `hit2`, `lim0`: it is not the right graph), and part of the distance to the bound. It also explains what the CPU worker saw: the deficit against the large portfolio lies in *order* alone; a flat transformer finds the odd number, our graphs do not.
**After the fact, therefore only a hypothesis:** on the targets of seed 61 with at most 2% such labels (41 new) *always* is ahead of the plan for the same purse by +.042 [.018, .066], of the small transformer by +.039 [.018, .060], and the large portfolio is +.014 [-.002, .029] behind it; on the other 23 it is not ahead of the first two (-.002, -.040) and behind the large one by .089 [.035, .143]. (Single problems as units; I chose the split after seeing that it could help me.)
**Repair** (`worlds.py`, ties=False; old worlds unchanged bit by bit, tested): thresholds lie between different scores; fewer values, fewer classes. All new rounds use it, and so will the final examination of the sealed mechanisms; that is decided now, unopened.

### Round 23: confirmation on repaired worlds (rule written 22:43 UTC before `cnf0`, `cnu0`)

Fresh targets (seed 101), 96 new and 96 known, 2048 rows, repaired worlds. Ours: *always* 2.0.1.1.0.1, purse 230000, four graphs, from the found first graphs and from the old ones (this answers the CPU worker's question of round 22 on repaired worlds; `are9` failed on a slip of mine and is not repeated). Rivals, tuned on 64 practice problems of the repaired worlds, purse 240000: (1) the plan of `usu3`; (2) **copies**, new, because our mixture of four had an advantage the small network was denied: one configuration, chosen on practice, trained on all rows as often as the purse allows (at most 12) and averaged.
**Decisions** (8 blocks of 12, new and known apart). C1, absolute gain on new mechanisms at equal operations: found first graphs ahead of BOTH rivals with lower bounds above zero. C2, the same on known ones. C3, the memory: found over old with a lower bound above zero. If C1 fails, the hypothesis above is dropped. A claim on "new" is a claim about these four mechanisms, not about new mechanisms at large.
`usu2` stopped by me at 22:37 after 1.8 h without a result on any target: it was to give the rival the reader of `are8`, which is not in use. `edi0` runs on the old worlds; it will be read by its written rule, and beside it without the problems that have more than 2% tie labels (written before any of its totals were seen; its first batches were).

### Round 19, outcome (`lim0`, privileged, read 22:45 UTC): (t), no room for an investigator at 2048 rows

Right over wrong first graphs +.001 [-.014, .015] at 1000 updates (upper bound below .02), +.009 [-.006, .024] at 4000. Longer training for the ordinary loop -.000 [-.013, .012] (with the right graphs +.009 [.001, .017]). Hand-written graphs forced into the four: -.004 [-.022, .013], at 4000 updates +.019 [-.008, .046]. By mechanism, right over wrong: twohop +.002, select -.005, order +.013, waves -.005. The CPU worker had predicted at least .05 in *order*; it is .013, and there the graph is not the right one anyway (ties). Of the four deployed graphs the handed ones and their descendants make up 8% (twohop), 0% (select), 17% (order), 6% (waves): the loop does not take them, because after 150 updates they do not look good.
**Decision as written: neither finding nor longer fitting has room here; I leave this regime for investigators.** What stays open without a claim: in *twohop* (12 problems, seen after the fact) the forced graphs with 4000 updates have .538 against .605; a right graph can be worth something and be invisible to a short trial. `cnf0`/`cnu0` (absolute quality) and `edi0` (F91) are finished as registered in this ledger; nothing new is started at 2048 rows.

*23:27 UTC, after the fact:* without the 16 problems of *order* right over wrong is -.003 [-.009, .002], with long training -.002 [-.005, .001] (48 problems, 8 blocks). The outcome does not hang on the faulty family.

### Round 24: does the investigator read badly because it practised too little, or too few kinds of problems? (rule written 22:55 UTC before `rdA3`, `rdB3`)

**Where it comes from.** At 2048 rows there is no room (round 19); the reviewer asks for the value of the state at 8 and 32 rows (R000045/F92). A trial of the new comparison (`shelf.py`, 64 problems, repaired worlds) shows the reader of `rank0` answering directly, without any trial: known, 32 rows .732 against .823 of the whole solved library (+.092 [.052, .132]), 128 rows .560 against .631; new, 32 rows level (-.002), 128 rows behind by .050 [.024, .076]. Earlier rounds judged an investigator whose loss was still falling steeply when its practice ended (1.8 million problems in all).
**Limitation.** Direct reading does not carry over to new mechanisms once there are many rows. **Explanations.** (A) *Amount*: more practice of the same eleven kinds makes a better reader everywhere. (B) *Variety*: eleven kinds teach eleven answers; what is missing is practice on mechanisms without end. **Mechanism for (B)** (`programs.py`): the hidden mechanism is a random program of the graph language with random numbers in it, its answer a random direction of what it computes; repaired worlds; nobody chose the programs, the open development mechanisms were not consulted.
**Cheapest falsifier.** Two continuations of the same reader (`rank0`), equal in everything (4000 steps of 256 problems, width 384, four shared blocks, 1 to 3 passes drawn anew each step, 64 slots, the same rows and questions): `rdA3` only the eleven kinds, `rdB3` half of them random programs. Then `shelf.py` on 512 known and 512 new problems nobody used (seed 5), beside the library.
**Decisions** (16 blocks of 32 problems). (a) `rdB3` over `rdA3` on new mechanisms at 32 AND 128 rows with lower bounds above zero: variety is the limit; practice moves to programs. (b) `rdA3` over `rank0` on new ones, `rdB3` not over `rdA3`: amount. (c) neither: reading does not transfer, new mechanisms need trials, and the reader is only the known part of the investigator. Absolute: a reader counts as ahead of the library where its lower bound is above zero; other conventional rivals at few rows (trees, small ensembles, a Gaussian process) follow before any claim, and the reader's operations are named (a thought costs far more than the library here).
**After it.** The best kind of practice is given to three cores with equal operations from random starts: shared (recurrent), untied, flat (contract, recurrent representation). Then the forks of F92 on the best reader.

*Round 24, addition (23:01 UTC, before any result of `rdA3`, `rdB3`).* `shelf.py` also reports what the reader is worth beside the library: one weight for all, and a weight of the problem's own (`by evidence`: the reader's forecasts of rows 9 to n, made before their labels were bought, against the library's leave-one-out scores; two numbers fitted on practice problems, half of them programs), with the evidence of another problem as control. **Rule:** own evidence counts as useful if it is ahead of foreign evidence and of the one weight for all with lower bounds above zero. This is an ordinary combination; a learned one has to beat it.

### Round 25: packet S1 of the CPU worker, bodies as tables in one slot (F88 to F92; written 23:14 UTC before the packet's tables were used)

**What runs.** `bodies.py` (sha256 `5d1fbe3eb29d68c3..`), a fixed search procedure without any learned part, not the trained investigator: graphs of one to three nodes (the body on an ordered pair of columns, or a raw pair), the exact solver, beliefs about nodes from the evidence of the graphs tried, 96 trials before the fork and 96 after it (restart 192). The seven arms share keys, rows, draws and work; only the table differs. The packet has no names of the arms and I cannot judge it; the rule is the CPU worker's (PROPOSALS.md, 22:50).
**Choices of mine that the packet left open.** `replay`: a row seen before counts once, so replay adds trials, not evidence. `all`: search on the first 512 rows, the best eight graphs solved on all 2048. Arm without a table: the body node is a raw pair.
**Built on recipients of my own** (six operations, four rules, seed 1; 12 histories x 4; standard errors over histories), twice changed there: evidence was first compared between 8 and 32 rows as raw sums (old graphs looked better than new ones), and drawing by untempered evidence stopped exploring at 512 rows (the true operation did not beat no operation). After the repair, true over none: 8 rows +.015 (.007), new +.081 (.025), restart +.142 (.041), all +.098 (.035). State, reset minus new: -.036 (.024) with the true table, between -.002 and +.004 in the other arms: on my recipients the state of eight rows is worth nothing in this procedure. That is what I expect of the packet too.

*23:16 UTC:* the first start stopped at the first solve without any answer: the packet has up to five classes, my solver was set to four. That number is the only change (now `16320ebc27ce893a..`).

*23:24 UTC:* **packet S1 answered**, one run, 485 s on the shared card. Answers: shape [16, 4, 7, 6, 256, 5], sha256 `a4eb14d24f1c363f75cce72b5eaa00dcfdf6b079b015634f1aad07456272626e`, code `16320ebc27ce..`; public digest of the packet recomputed (`0025d0b6..`), tables read exactly as given (difference 0), probabilities sum to one within .0006 (half precision). This hash is recorded before the file is published. Not judged by me.

### Round 26: is there room for a better graph at few rows? (privileged diagnosis `few0`; rule written 23:26 UTC after a trial with 8 problems, seed 7 problem set new)

**Limitation.** At 128 rows on new mechanisms nobody is much better than the solved library. **Explanations.** (S) *Structure*: the library lacks the right graph; a learned proposer could supply it. (W) *Weights*: the exact solver answers with random features; what is missing is knowledge about the numbers inside a mechanism, which a graph alone does not carry. **Cheapest falsifier.** Hand over the two hand-written graphs of the problem's true mechanism, solved like everything else, beside the 154 of the library (192 problems, repaired worlds, 32, 128, 512 rows); controls: the graphs of another mechanism, 616 chance graphs, the best graph of the library in hindsight.
**Decision.** If right graphs add at least .01 at 32 or 128 rows with a lower bound above zero, and more than wrong ones: (S), a proposer at few rows has room and is trained next. If not: (W): no graph search is started at few rows with this solver; the work goes to knowledge about weights (the reader and its practice, round 24), and to trials that inform about weights. (In the trial: +.000 at every size; the right graph alone was worse than the library by .08 to .14.)

### Round 20, outcome (`edi0`, F91, read 23:36 UTC): structural edits are not continued at 2048 rows

128 new and 128 known problems (seeds 83, 84, old worlds), same purse in every arm, four learners deployed, t over 8 blocks; positive = *edited* is better.

| *edited* (four best graphs of the edited search) over | new | known | new, at most 2% tie labels (90) | known, same (113) |
|---|---|---|---|---|
| *repeated*: same search, its best graph trained four times | **+.001 [-.003, .005]** | +.002 [-.001, .006] | +.001 [-.007, .008] | +.003 [-.001, .006] |
| *pool*: no edits, the purse spent on repeated trials of the first graphs | **+.011 [-.0005, .023]** | +.014 [.007, .021] | +.012 [-.006, .031] | +.014 [.005, .022] |
| *pool, repeated*: the same, best graph four times | +.006 [-.011, .022] | +.014 [.005, .024] | +.002 [-.017, .020] | +.011 [.005, .018] |
| *pool, once*: no edits, a sixth of the search | +.019 [.007, .030] | +.019 [.013, .026] | +.022 [.007, .037] | +.018 [.012, .025] |

**The rule** (at least .01 over both *repeated* and *pool* on new, lower bounds above zero) **is not met.** Different structures in the mixture add nothing over four trainings of one graph. Edits gain over the pool on known mechanisms (+.014), not shown on new ones. With round 19 (right graph worth nothing) this closes structural search at 2048 rows.

### Round 25, outcome (packet S1, judged by the CPU worker 23:28 UTC, `RESULT_swap-s1.json`)

True over none at 2048 rows +.186 [.090, .282]: the control holds, the search finds the place. Learned bodies over blind +.020 [-.008, .048], over random +.007 [-.014, .027]: no advantage. New over replay +.189 [.133, .245], over reset +.014 [-.010, .038], over full restart -.006 [-.083, .072]: **the labels did it, not the retained state**, as expected above. S1 stays as the fixed search control (R000047).

### Tried beside round 26: learning from one's own forecasts on one problem (`adapt.py`, development, reader of `rank0`)

A paid step: forecast a quarter of the bought rows from the others and follow the gradient of the error. In the starting slots of the workspace (64 problems each, lr .03): at 128 rows 4 steps +.006 [-.009, .020] new, +.006 [-.002, .014] known, 16 steps +.010 [-.023, .043] and +.003; at 32 rows harm from the first look on (16 steps -.117, -.104). The slots of another problem do nothing, so the change is about the problem, but it learns the few labels by heart. In all weights (24 problems, lr 3e-5, 8 splits a step, 128 rows): new -.025 [-.049, -.000] after 4 steps, -.139 after 12. **Not adopted.** A step of this kind would have to be practised, not added afterwards.

### Round 26, outcome (`few0`, privileged, read 23:40 UTC): (W), the true wiring adds nothing at few rows with this solver

192 problems on new mechanisms, repaired worlds, seed 17, t over 8 blocks; positive = better than the library of 154 solved graphs.

| Added to the library | 32 rows (library .862) | 128 rows (.746) | 512 rows (.665) |
|---|---|---|---|
| the two hand-written graphs of the TRUE mechanism | .000 [-.000, .000] | .000 [-.000, .001] | +.001 [-.000, .003] |
| those of another mechanism | .000 | .000 | .000 |
| 616 chance graphs (four times the work) | +.002 [-.002, .007] | +.005 [-.001, .011] | +.006 [.000, .012] |
| *instead of the mixture:* the best graph of the library in hindsight | +.035 [.028, .042] | +.004 [-.001, .008] | -.011 [-.016, -.006] |

The true graphs alone, solved from random starts, are worse than the library by .063, .102 and .124: with random numbers inside, a graph is a set of features, and the right wiring is not a better set. **Rule met for (W):** no graph search is started at few rows with this solver. *What this does not say:* that no graph would be better (see the verifier below), or that structure is useless for a learner that also knows good numbers for it. The reader's practice (round 24) is the open way to such knowledge.

*Round 24, rivals (23:47 UTC, before their run `riv0`):* on the problems on which the readers will be judged (`shelf.py`, seed 5) also run: forests, extremely random trees, boosting, the exact solver on raw inputs, 20 shapes of dense networks and small transformers (average of eight, with a trained share of random answers), all chosen on 128 practice problems of their own (half programs), and a greedy blend of all with the library. **A reader is called ahead in absolute quality only if it (or its mixture with the library) is ahead of that blend with a lower bound above zero.** In a trial (32 problems) the library was ahead of every other ordinary learner by .05 to .23, the blend ahead of the library by .003 (new) and .015 (known).

### An independent reader traced the new programs (23:50 UTC; a subagent that was given the code and the claims, not my view; its main points were checked by me)

No written rule is reversed. Corrected at once:
1. **Round 26 was called "no room for graph search"; that was too broad.** The hand-written graphs are poor sets of features, not the best ones. The hindsight arm kept its lucky starts. With the best graph of the library chosen by 128 private questions and solved again from new starts: **+.0145 [.0045, .0246]** over the library at 32 rows (192 other problems), against +.038 with the starts it was chosen with. So there is a little room for choosing a graph per problem at 32 rows, seen only with private answers; nothing comparable at 128. Two graphs beside 154 also carry too little weight to show +.01: with half the prior and 24 members the true graphs still add -.002 [-.008, .003] and .000 [-.002, .002]. The decision (weights before wiring) stays.
2. **`shelf.py`** compared "own evidence" (reader by portions) with "one weight" (reader at once): two states. Now also one weight for the same state; portions are the last three doublings, because practice never had more than three stages. *The rule of round 24's addition now reads: own evidence over ONE WEIGHT OF THE SAME STATE, lower bound above zero, on new mechanisms. Foreign evidence does harm of its own and only shows that the evidence is about the problem.* Changed before any result of `rdA3`, `rdB3`.
3. **Replay noise was understated** (round 20: "up to .02 on a problem"). In `edi0` the same first learner, trained twice, differs by up to .60 on one problem; 23% (new) and 17% (known) of the problems differ by more than .02; the median is .007 and .000, the mean difference .004 and -.001. The paired intervals contain this noise.
4. **Rival with copies (`cnu0`)**: at most 12 copies, so it uses 169 000 of its 240 000; 17 would fit (the reader estimates .001 more). Two of its 60 shapes are the same. C1 and C2 of round 23 are to be read as "with at least the rival's operations", and a lead below .003 does not count.
5. **Random programs:** 5.5% have one class only and teach nothing; the effective share in `rdB3` is 47%, not half.
Confirmed by running: `rdA3` and `rdB3` meet bit-equal problems in the shared half, the same rows, questions and depths; later labels change no forecast; questions leave the state unchanged; the seven arms of S1 are paired; no arm trains on held-back rows before it chooses.

### Round 27: does practice teach the recurrent core to revise what it believed? (F93, F94; rule written 2026-12-29 00:06 UTC, before `rv1`, `rv1b`; my practice world, the CPU worker's groups come later as the outside test)

**Limitation.** In no v3 round so far did a paid reply change what a *trained* policy did for the better (rounds 9 to 15, packet S1). **Explanations.** (N) *Nothing to hear*: in those worlds the replies did not decide between beliefs that lead to different deployments. (C) *The core cannot learn it*: even where a reply decides, practice does not teach a use of it. **Mechanism.** `relations.py`, `revise.py`: a donor of 1024 rows, four recipients alike in their first eight rows (holds, reversed, other law outside, contradiction without consequence), lots of four labels at .01 nats under two names, one telling, one placebo. The recurrent core (384, four shared blocks, 64 slots, started from the reader `rank0`) forecasts every lot before it is opened, hears its error, answers at every stage, and learns the worth of stopping and of either lot from the stages of random purchases.
**Room, checked first** (`rooms.py`, 48 groups each; loss with price, mean of the four kinds; practice laws / fresh laws): always retain 1.575 / 1.534; discard .977 / 1.090; residual gate .884 / .992; **best cheap control, donor inside and gate outside, six telling lots: .612 / .684**; exact mixture over renamings and an unrelated law, four lots: **.513 / .571** (16% better, +.099 [.083, .114], +.113 [.094, .131]); the relation told: .504 / .562. With crossed replies the mixture loses 1.0. So (N) does not hold here, and *ordinary inference is close to the limit*: a learner can only be better by stopping earlier and by fitting the unrelated law better.
**Runs.** `rv1` (hears everything) and `rv1b` (the trained twin: same start, practice, purchases, inputs; labels after the first eight and its errors on them never shown): 2000 steps of 128 episodes, copies kept every 500.
**Decisions**, on 192 groups with practice laws and 192 with fresh laws, groups as units, own choice of lots, loss with price: (a) *learned revision*: at least 10% better than the best cheap control locked on practice groups, lower bound above zero, lower loss on *reversed*, at most 2% worse on *holds*, and the lead gone when replies are crossed. (b) *credit*: not better than the exact mixture (lower bound not above zero): what was learned is ordinary inference, and is called that. (c) *growth with evidence and practice* (F94): `rv1b` minus `rv1` at 32 rows with identical purchases, each mixed with the exact mixture on the same labels by one weight fitted on practice groups; larger at step 2000 than at step 500 with a paired lower bound above zero. (d) neither (a) nor (c): explanation (C); the core is not extended further in this direction, the exact mixture is taken as the component.

*00:14 UTC:* `revised.py` (decisions, and the forks of F92 on the live policy: new, reset, replay, restart from the state after eight rows) and its tests were written before any trained policy. It was tried with a policy of 60 steps on 24 groups of seed 11; the decision is therefore taken on seeds 21 and 22, which nobody has looked at.

### Round 23, outcome (`cnf0`, `cnu0`, read 2026-12-29 00:27 UTC by `confirm.py`): no absolute gain on new mechanisms, a clear one on known ones

96 new and 96 known targets nobody had used (seed 101), repaired worlds, 2048 rows, about 240 000 million operations each (the copies: 169 000), t over 8 blocks; positive = ours is better.

| | new | known |
|---|---|---|
| *always* from found / from old first graphs | .413 / .429 | **.288** / .304 |
| plan for our purse / averaged copies of one small transformer (width 24, depth 2) | .419 / .413 | .375 / .383 |
| found over the plan | +.005 [-.014, .024] | **+.087 [.033, .141]** |
| found over the copies | **-.000 [-.026, .026]** | **+.096 [.053, .138]** |
| old over the plan / the copies | -.010 [-.027, .006] / -.016 [-.034, .003] | +.071 [.026, .115] / +.080 [.040, .119] |
| found over old first graphs | +.016 [-.002, .033] | +.016 [-.000, .033] |

**C1 fails:** the hypothesis of 22:40 (ahead on new mechanisms once the faulty problems are gone) is **dropped**. Three of four mechanisms lean our way, *order* leans strongly the other (.379 against .316); that is an observation afterwards, not a result. **C2 holds.** It needs only first graphs that were chosen on practice problems of the same eleven kinds: the old ones do it too. **C3 is not met** on either part by its rule, though both means are the same (+.016).
**What this ends.** At 2048 rows the system's knowledge pays where practice covered the mechanism, and nowhere else. The memory runs held back (`mr0` to `mr3`, `are7`, `mrs7`) are given up: their condition (an absolute lead carried by the memory) is not met. This is the same limit as at few rows (round 24): what was learned does not carry over to other mechanisms.

*00:34 UTC, packet V1 (the CPU worker's 96 groups for F93/F94):* `packet.py` plays it. Labels leave its `Seller` one lot at a time; answers, purchases and controls agree with the normal path on my own groups (`test_packet.py`). Everything that could be chosen (cheap control, plan of the mixture, all weights) comes from `revised.py`, locked on my practice groups. So far only the open part was loaded, to check that the rows are read correctly; no reply has been bought. The answers' digest will stand here before the file is sent. I do not ask for the key.
*Rivals at few rows (`riv0`):* the first run stopped for lack of memory at 128 rows (four times the rows, the same number of networks at once); the tuning for 8 and 32 rows was finished and is kept, the program goes on with 128. Tuned on 64 problems, not 96 as its text said.

### Round 28: is there anything for an improver of the researcher to find? (rule written 2026-12-29 00:40 UTC before the run; needed before any recursion, AR31-02)

**Limitation.** Recursion needs an improver whose changes to the researcher differ in worth by more than the luck of one practice. That was assumed until now, not shown for this researcher.
**The improver I have in mind.** The researcher predicts unseen rows of an unknown mechanism from few labelled ones. An improver has the same problem one level up: rows are recipes for practice, labels are how much the researcher gained, and the untried recipe with the best forecast is carried out. The SAME network can do both; whoever reads better then also improves better, and its next version improves the next improver. No menu of complete fixes, ten numbers of a recipe.
**Two explanations if recipes look different.** (L) Luck of the practice stream and of the panel. (H) Real differences, repeatable with other practice and other problems.
**Cheapest falsifier** (`recipes.py`, `rcp0`): 20 recipes (the one in use and 19 by chance: share of programs, which kinds, rows, portions, passes, noise, rate, decay) each change the same reader (`rank0`) twice, in two separate streams, 80 steps of 64 problems. A recipe picked by practice 1 on the panel "choose" is scored by practice 2 on the panel "judge", and the other way round.
**Decisions.** Go: the two practices agree on the panel of new mechanisms (correlation over recipes at least .5) AND the picked recipe is ahead of the one in use there by at least .005 with a lower bound above zero in both directions. Then the improver is built with trials of this size, and its gain has to hold for longer practice (80 steps can flatter fast recipes: checked with the picked, the usual and two chance recipes at ten times the length). No go: at this size nothing can be learned from trials of recipes; the change must be larger (architecture, more practice a trial) or recursion on this researcher is reported as without headroom.
What is mine here: the ten axes and their ranges. Not touched: the four open kinds are only judged on, the sealed ones not opened.

*00:52 UTC, R000048/F95, before any result of round 27.* The room in round 27 is almost all the reversal (the CPU worker's screen: 89% of it), and a renaming of the answers solves a reversal. **A pass of round 27 is therefore credited as revision of OUTPUTS at most.** Whether paid replies change what is computed from the INPUTS needs recipients whose law has two columns exchanged, judged alone (packet V2 of the CPU worker). Two additions to `revised.py` follow before it is run: the output-only control over all k^k maps of the classes, and the growth of hearing with practice without any mixture. The written decisions stay as they are.

### Round 27, amended 2026-12-29 01:11 UTC, before any look of either twin (`rv1`, `rv1b` stopped at step 300 of 2000; nothing of them is used)

An independent audit of the code before the results found faults; I checked the first one myself and accept all of them.
1. *Crash:* a random draw could round to exactly one, a lot name that does not exist; both twins would have stopped at step 467. Repaired in `keyed.py`.
2. *Practice did not contain what is examined* (six lots one after the other, a stage without a lot, a state read anew). Practice is wider now: a third of the episodes have seven stages, some recipients lean to one name, a tenth of the stages bring no lot, sometimes the state is emptied and everything read again. Both twins alike.
3. *The ordinary rivals were handicapped:* they bought a fixed plan even where nothing is asked outside, which the inputs show, and fitted rows from both sides together. Now every ordinary learner also has a way of buying (at most m lots, none if nothing is asked outside, stop when one hypothesis weighs enough) and a fit on the outside rows alone. On the trial groups that lowers the best cheap control from .68 to about .62 with six lots and the exact mixture to .54; being TOLD the change gives .53.
4. *The state forks were confounded* (stage counter, noted errors, situations never practised). Now `reset` empties the state and keeps everything else, and all four forks occur in practice.
5. *Growth with practice* compared a copy from the middle of a run, still at a high learning rate. Now the early point is a pair of runs of its own with 500 steps and a full schedule (`rv0c`, `rv0d`). One training seed: a positive (c) is provisional until a second seed.
6. `revised.py` states the verdict itself.
**New names:** `rv1c` (hears), `rv1d` (blind), 2000 steps, stream `round27b`. **Decisions, otherwise as written:** taken on 192 groups with fresh laws (seed 22), practice laws (seed 21) beside them. (a) a tenth better than the locked cheap control with a lower bound above zero, less loss on reversed, at most 2% worse on holds, no lead when crossed. (b) lower bound above zero over the locked ordinary inference, otherwise "not shown to be more than ordinary inference". (c) growth of hearing at six telling lots, both twins mixed with the ordinary inference, late minus early, lower bound above zero; unmixed growth is reported too. (d) neither (a) nor (c).
**What I expect now, said in advance:** (b) will fail. Being told the change is worth only .01 more than the inference has, so in this world nothing can be much better than it. The round can show that practice teaches the core to use replies (information over replay, crossed replies harmful), which the contract asks before any recursion; it cannot show an advantage over ordinary inference, and a pass is revision of outputs only (F95).

### Round 29: what of an exchanged input is worth handing over? (`wires.py`, `wir0`; written 2026-12-29 01:14 UTC, after a trial on 24 groups of seed 30, before the run on 192 groups of seed 31)

**Question** (R000048/F95, "first question before a network is trained for it"): recipients whose law, outside, reads another column in the place of one it needs. Does the right wiring help if it is simply handed over, and with which body? (W) *Wiring* is what carries over: then fresh weights on the right columns are enough. (F) The *function* carries over: then the donor's own learner has to be kept and only asked at exchanged inputs (S1 and round 26 point here).
**Decision.** Room for revision of inputs: the exchange, weighed among all single exchanges from the bought rows without being told, is ahead of the strongest learner without exchanges by at least .05 with a lower bound above zero at 4 lots. If only the kept function passes, revision keeps the body and edits its wiring; refitting an export from fresh weights, as F95 asks, is then run as the control and not as the deployment.
**In the trial:** kept function .38 against .81 for all output maps at four lots; fresh weights on the right columns .75. (The row "handed over" was wrong there: pairs stored in the other order were missed; repaired.)
**What it would not show.** Weighing all single exchanges is ordinary inference and here nearly as good as being told. A learner earns something only where the changes cannot be listed: several edits at once (exchanges, output maps, another region), where listing explodes and one has to search from the residuals. That would be the next world, with random, greedy and full enumeration at equal operations as rivals.

### Round 29, outcome (`wir0`, 192 groups with fresh laws, read 2026-12-29 01:21 UTC): revision of inputs has much room, but only if the function is kept

Loss on the questions outside after 2 / 4 / 6 lots (8 / 16 / 24 rows outside); the law reads another column in the place of one it needs:

| | 2 lots | 4 lots | 6 lots |
|---|---|---|---|
| few-row learner, fresh weights, all columns | 1.096 | 1.018 | .970 |
| strongest without exchanges: all output maps of the donor | .957 | .883 | .859 |
| fresh weights, right columns handed over | .978 | .833 | .762 |
| fresh weights, all exchanges weighed by the rows | 1.039 | .897 | .801 |
| **donor's function kept, all exchanges weighed by the rows** | **.531** | **.433** | **.420** |
| donor's function kept, right exchange handed over | .404 | .404 | .404 |

At four lots, over the strongest without exchanges: kept function, weighed **+.450 [.416, .484]**; fresh weights, weighed -.014 [-.054, .026]; fresh weights with the wiring handed over +.049 [.012, .087]. Where the law holds, the wider set of hypotheses costs next to nothing (.407 against .404 at four lots).
**(F) holds, (W) does not carry the effect at four lots.** The rule is met by the kept function only. *(Corrected 02:00 UTC after R000049/F96: this is no evidence that wiring has no value. At six lots the exchanges weighed with fresh weights beat the best maps by +.057 [.028, .087], exploratory; the wiring handed over wins at four lots already. And the solver reads a set of columns, so an exchange of two ACTIVE columns is invisible to it: nothing here speaks about an ordered edit.)* So a revision of inputs keeps the body and edits what it reads; refitting the export from fresh weights (F95) is the control, not the deployment. This agrees with packet S1 (a function handed over is worth much, its wiring nothing) and with round 26 (true wiring +.000).
**Credit:** none for a learner. Weighing all single exchanges is ordinary inference, and 13% short of being told at two lots, 4% at six. A learned editor has to be tried where the changes cannot be listed.

*01:28 UTC, after round 29: no learned editor for exchanged inputs.* Listing EVERY wiring of a kept function costs 0.04 to 5.3 GFLOP on 32 rows (56 to 5040 wirings), one stage of thought of the core 2.3 to 3.3 GFLOP. With the evidence exact and the list cheaper than a thought or two, a learned editor can win neither on quality nor on operations in this family, with one edit or with several at once. I withdraw the proposal of "several edits" as a place for a learner (item 4 of my note); kept functions with exchanged inputs are used as an ordinary tool.

### Round 30: the core reads the forecasts of its own tools (rule written 2026-12-29 01:28 UTC, before any training; `advised.py`, `advice.py`)

**Limitation.** At few rows the reader is ahead of the solved library on known mechanisms and behind it on new ones at 128 rows (trial of round 24). A mixture with one weight for all cannot know which of the two is right on this problem, let alone for this question.
**Two explanations of what is left.** (P) Trust depends on the problem and the question, and shows in the errors of the tools on the bought rows; a core that sees these errors gains over the best fixed weight. (M) Everything there is to gain is an average of two learners; then one weight per number of rows does as well.
**Mechanism.** At every stage the core is told, for each labelled row, what three advisers (the library's mixture, its best graph, the raw solver) had forecast WITHOUT that row, and how much they lost on it; for each question, their answers. Its own answer is its head plus the advisers' forecasts, each with a weight it sets for this question. It starts as the reader it comes from. In practice the library is cut to 8, 16 or 32 graphs, so that it has to judge advisers of different quality; in the examination it gets all 154.
**Cheapest falsifier.** Two runs from the reader that round 24 chooses, same stream of practice, same steps: with advice, and the twin without. Then 512 known and 512 new problems of seed 5, those of `riv0` and `shelf.py`.
**Decisions** (16 blocks of 32 problems, lower bounds above zero at 32 AND 128 rows, new mechanisms decide). *More than a weight:* advised over "twin and library", one weight for every number of rows, fitted on practice problems: (P). *Absolute gain:* advised over the blend of ordinary learners tuned on practice (`riv0`). *Control:* advice about another problem must do harm. If advised is only level with twin and library: (M), the core is not credited, the mixture is used. Operations are reported: the full library costs more than the thought.

### Round 30, rule amended (02:00 UTC, after an independent audit, before any training; it replaces the decisions above)

The audit found that the rule could be passed without any trust that depends on the problem: four fixed factors on the log probabilities of reader, library, best graph and raw solver, fitted on practice, already beat "twin and library, one weight" by +.0042 [.0021, .0063] at 32 and +.0118 [.0095, .0141] at 128 rows (stand-in reader, library of 32). It also found that the core did not start as the reader it comes from (the number that tells it its purse was missing: +.016 to +.036 in loss), that the decision program would have stopped at loading, and that the foreign control could hardly fail. All repaired; a test now compares the start with the original reader.

- **What the core has to beat:** "the strongest combination" of the same four learners. Three ordinary ways are fitted on the first half of 512 practice problems and the best on the other half is taken, for every number of rows: one weight; fixed factors on log probabilities; factors that move with how well each learner forecast the bought rows (trust per problem without a core).
- **More than an ordinary combination:** advised over the strongest combination, AND harmed by foreign blame (the tools' answers stay right, their errors and scores come from another problem): lower bounds above zero at 32 AND 128 rows on new mechanisms, 16 blocks of 32 problems.
- **Absolute gain:** advised over the ordinary blend of `rivals.py` AND over the strongest pool of the three ordinary learners without any reader, the same bounds.
- **Otherwise:** the core is not credited, the strongest combination is used. "Level" is not claimed from a missed bound; the interval is given.
- **Fresh problems:** seed 7 for advised, twin and rivals (tuned as before on practice problems of seed 5). Seed 5 has chosen the starting reader and is spent for this purpose.
- **Pairing is checked by the program:** same start, stream, seed, steps, batch and library, only `tools` differs. The library in practice now has 8, 16, 16, 32, 32, 64 or 154 graphs. Operations of thought and library are reported (my sentence that the library costs more than the thought was wrong: with its 256 answers 5.0 against 7.3 GFLOP at 128 rows, 1.3 against 2.3 at 8; without them 2.3 and 0.04). The whole chain (two twins of 12 steps, rivals, decision) was run on toys: no credit given, as it should be.
- **Scope:** one training run for each arm and four new mechanisms; a pass is provisional until a second seed.

### Round 31: does an ordered edit still matter after the readout is learned anew? (R000049/F96, the CPU worker's packet V4; `ordered.py`; written 2026-12-29 02:04 UTC, after a trial on 32 invented groups of seed 40, before 96 of seed 41 and before the packet)

**Question.** Round 29 could not see the order of two inputs that are both used. Here the law reads A(a, b), not symmetric, and B(c, d), symmetric; for one recipient A reads (b, a). The same six telling lots in every arm; one of four orders is chosen once from the 24 bought labels with the donor's readout, and frozen.
**Rule** (the packet's, on *roles exchanged*, lower bounds above zero). Structural credit: refit with the edit over refit with the donor's order, AND over the strongest control (maps, anew), restored equal to edited, nothing from turning the symmetric pair, no gain on *holds*. If only the kept readout wins: function reuse.
**Whose credit.** Four orders are listed and weighed: ordinary inference, no learner. It tests whether an ordered edit survives export and a new readout.
**Not what F96 asks in full:** the artifact is rebuilt by its own function in this program (tables, columns, order; no weight goes with it), not by `episode.deploy`: my graph language has no node for a table over two single columns. That part stays open.

*Round 31, practice groups (96 of seed 41, my own operations and readouts, read 02:07 UTC).* Roles exchanged, loss: readout kept and edited .386, refit with the edit **.839**, refit with the donor's order .997, crossed .907, blind .881, all maps 1.464, anew without a graph 1.134. Refit with the edit over the donor's order **+.158 [.105, .211]**, over anew +.295 [.228, .361], over crossed +.068 [.005, .131], over blind +.041 [.017, .066]; turning the symmetric pair does exactly nothing; *holds*: +.000. Where another law holds, the edit costs .031 [.018, .043]. So with the operations known, ORDER is worth something after a refit, and the kept readout three times as much on top (+.454 [.371, .537]). Edits are listed: no learner is credited.
*Packet V4, answers locked before judging:* `ANSWERS_V4_ordinary.npz`, sha256 `7bb005ad3caaa162c6e6ed16ea93e482424747203746f53d2b2b10839868d03b`; the key is with the CPU worker.

*02:38 UTC, a number that could not be.* `rdA3` logged a mean loss of 2775 at 8 rows for steps 2751 to 3000. Reproduced: in step 2917 one question of a *sets* problem has class 2 of 2, only with the draw as it was when the run started (a draw could round to exactly 1.0, repaired 01:12). One question of about 360,000 in that window; its gradient is that of any question, the norms are ordinary. The run goes on. With the repaired draw the same steps have no such label.

*Packet V4, judged by the CPU worker (02:14 UTC).* My locked answers meet the rule: roles exchanged, refit with the edit over the donor's order +.365 [.328, .401], over maps +1.140 [1.018, 1.262], over crossed +.185 [.138, .233], over blind +.113 [.096, .130], restored equal, symmetric turn 0, *holds* 0. The CPU worker's own program too (+.120 [.104, .135]). So with known operations an ordered edit is worth something after a refit, in two programs written apart. Ordinary inference. My kept arms have no alternative "none of it" and lose 2.66 where another law holds: a fault of theirs, noted. The search for several edits has no room for a learner (V67): I train none.

### Round 32: is it the learned inference that does not carry over, or the learned features? (`kernel.py`; written 2026-12-29 02:38 UTC, after 60 toy steps, before the run)

**Binding limitation.** At few rows the reader is ahead on practised mechanisms and behind the solved library at 128 rows on new ones. What was learned does not carry over.
**Two explanations.** (I) *Inference:* the core has learned to infer the practised mechanisms; on others its inference is wrong. Then features learned on the same practice, with the inference left to an exact solve, carry over better. (F) *Features:* whatever is learned from these mechanisms is about them; then learned features are on new mechanisms no better than the random ones of the library (as in round 7, where at most 512 past problems of one mechanism were used).
**Mechanism.** A network with fixed topology reads ONE example and gives eight sets of 64 features; each set is solved exactly on the bought rows, the answers are mixed by leave-one-out scores. Learned through the solve on the practice stream of `rdB3` (same names, same draws of rows; half programs). It is also the conventional control I did not have: fixed topology with learned weights and an exact learning rule. 6.5, 7.1 and 9.7 GFLOP at 8, 32 and 128 rows with 256 questions.
**Cheapest falsifier.** `kB`, 6000 steps from random numbers. The reader has had about 11,000 steps in all by then, so a loss of the kernel is weak evidence, a win strong.
**Decisions**, new mechanisms at 32 AND 128 rows, fresh problems (seed 7), t over 16 blocks of 32. (I): kernel over `rdB3` with lower bounds above zero: the inference goes to the solver, the kernel becomes a tool of the core, and the core has to earn its place against it. (F): kernel not over the library: features do not carry over either, and more kinds of practice are the only lever left at few rows. Neither: the intervals are given, and the curve at 2000, 4000 and 6000 steps (seed 6) says whether it was still improving. Whatever comes out, the kernel joins the four learners in "the strongest combination" that round 30 has to beat, if it improves it (lower bound above zero at 32 or 128 rows on new mechanisms).

### Round 31, addition (02:41 UTC, R000050/F97): the edit at the fitted rows and at the questions, separately (`ordered.py routes`, 192 fresh groups of my own, seed 42)

The review is right that V4 mixes two things: the edit changes the routing of the 24 bought rows the readout is fitted on, and of the questions. Crossed at the SAME fitted weights, questions scored by side, *roles exchanged*:

| | outside | inside |
|---|---|---|
| Only the questions' routing changed, fit edited | **+.427 [.279, .574]** | 0 exactly |
| Only the fitted rows' routing changed, questions in the donor's order | -.261 [-.381, -.141] | **+.189 [.108, .270]** |
| Both | +.166 [.124, .207] | +.189 [.108, .270] |
| Symmetric pair exchanged | 0 exactly | 0 exactly |

Alignment at fit time alone would have given nothing outside from the questions' routing: refuted. Both effects are real; half an edit does harm. On *holds* all are 0; on *other law* both together -.038 [-.071, -.005] outside. Operations are supplied, orders are listed: no learner is credited, and nothing here says that a carried state is worth anything.

### Round 33: the ordered node on the live path (R000050/F97; `tables.py`, `linked.py`; written 2026-12-29 03:06 UTC, after a trial on 24 groups of seed 50, before 96 of seed 51 and before packet V5)

**What is new.** `episode.research_episode` takes a bench of tables: before every lot the forecast is written down, then the labels are heard, then the belief over four orders and "another law" moves; it stops by itself. The exported artifact is tables, columns and order, no weight and no belief; `episode.deploy` fits a new readout from it, with the routing of fitted rows and of questions separately exchangeable at one fit.
**Rule.** (1) *Live*: loss plus price below buying nothing AND below six lots for everyone, lower bounds above zero over all kinds. (2) *Routing at deployment*: roles exchanged, outside, questions' routing at the same weights, lower bound above zero; inside and symmetric 0. (3) *Feedback*: own over crossed and over blind. (4) *State*: belief carried over belief put back before lot 4, lower bound above zero, else no credit for state. (5) *Against the exact mixture on the same purchases*: reported; the cheaper supported one is kept.
**Expected.** 1 to 3 hold; 4 fails: with exact likelihoods the belief holds nothing the rows do not give back; 5: the mixture is a little better where another law holds. No learner is credited: everything here is listed and weighed.

*Round 33, outcome (`lin0`, 96 fresh groups of my own, read 03:11 UTC; loss plus price, groups as units).* Locked on other groups: donor's rows used, prior of another law .1, stop at .9999 (the edge of the grid).
(1) **Live holds:** over buying nothing +.493 [.333, .653], over six lots for everyone +.022 [.017, .027]; 3.2 lots on average, none where nobody asks. Where the law simply holds it costs .039 [.033, .044] in lots.
(2) **Routing at deployment holds:** roles exchanged, outside, only the questions rerouted at the same weights +.425 [.249, .601]; inside exactly 0. The fitted rows' routing +.151 [.095, .207] outside, +.171 [.113, .229] inside.
(3) **Feedback holds** (roles exchanged): own over crossed +.429 [.290, .569], over blind +.175 [.139, .212].
(4) **State: no credit,** as predicted: carried over put back +.004 [-.010, .017] over all kinds. Rebuilt from all lots the belief is the same number for number, by construction.
(5) **The exact mixture is better** than the one exported order: .025 [.014, .037], all of it where another law holds (.101 [.056, .147]). It is the supported ordinary answer. No learner is credited.

*03:40 UTC, the ordinary rivals of round 24 are in (`riv0`, 512 known and 512 new problems of seed 5, tuned on 64 practice problems).* Blend: known .830 at 32 and .633 at 128 rows, new **.889** and **.745**. The library of solved graphs is the best single learner everywhere (.839, .662; .892, .763) and carries 70 to 85% of every blend; small networks add .02 to .03 at 128 rows. This is what a reader has to beat for an absolute claim. The decision of round 24 waits for `sh24` on the same problems.

### Round 24, outcome (`sh24`, `riv0`, 512 known and 512 new problems of seed 5, read 03:52 UTC): (b), amount

Readers with all rows in one stage; positive = the first is better; 16 blocks of 32 problems.

| New mechanisms | 8 rows | 32 rows | 128 rows |
|---|---|---|---|
| Loss: start / amount (`rdA3`) / variety (`rdB3`) | .974 / .965 / .974 | .897 / .878 / .875 | .808 / .788 / .784 |
| Loss: library / ordinary blend | 1.001 / .999 | .892 / .889 | .763 / **.745** |
| Amount over start | +.009 [.004, .014] | **+.019 [.014, .024]** | **+.020 [.017, .024]** |
| Variety over amount | -.009 [-.015, -.002] | +.003 [-.003, .008] | +.004 [-.000, .009] |
| Amount over the ordinary blend | +.033 [.023, .043] | **+.011 [.002, .020]** | **-.043 [-.051, -.035]** |
| Amount and library (one weight, fitted on practice) over the blend | +.035 [.027, .043] | +.022 [.014, .029] | -.012 [-.017, -.007] |

Known mechanisms: amount over start +.029 at 32 and 128; amount over the blend +.065, +.099 [.084, .113], +.062 [.052, .072]; variety is behind amount by .012 to .018.

- **Decision (b).** 4000 more steps of the same eleven kinds help on mechanisms never practised as much as on known ones; half the practice on random programs helps no more there and costs on known ones. (At 128 rows variety misses its bound by a hair; that is not a finding.)
- **First absolute gain on new mechanisms** in this program: at 8 and 32 rows direct reading beats the best ordinary blend, without a trial. At 128 rows it is clearly behind, and no mixture of reader and library with a fitted weight repairs that. *Scope:* four development mechanisms, one training run, a reader with about 11,000 steps (2.8 million problems) of paid practice; 3.3 GFLOP for the thought at 32 rows against 1.8 for the library with its answers (the blend also trains 8 to 16 small networks).
- **Own evidence** (a weight of the problem's own over one weight of the same state): at 128 rows new +.007 [.005, .009] (amount), +.015 [.011, .019] (variety); at 32 rows nothing. That is the room round 30 starts from.
- **Consequences.** `rdA3` starts round 30 (`adv30`, `twn30`, running since 03:52). The three cores with equal operations get the eleven kinds. Practice is an investment that still pays: a long run follows when the card has room.

*Correction to round 33 (03:54 UTC, R000051/F98).* (1) In `deploy` "another law" fell on the turned order and let the rows bought outside speak inside; the mixture used other fits. "The exact mixture is .025 better" is withdrawn. (2) Of the +.022 of live buying over six lots .028 is the price of lots: its raw loss is about .006 higher, and skipping where only inside is asked saves .015 alone. Repaired: hard choice and mixture from the same five fits; the cheap rule (six lots where somebody asks outside, else none) as a control; raw losses beside priced ones. Rerun as `lin1` on 96 fresh groups (seed 52), rule: live buying is credited only over the cheap rule with a lower bound above zero. Then V5 with the rule locked there; its routing arms are unchanged and no answer had been locked or judged.

### Round 34: finding the operation that is needed in a nameless bank (R000051/F98; rule written 04:06 UTC after a trial of 8 groups, before `bnk0`)

**Limitation.** In rounds 31 and 33 the host said which operation is meant; reuse was never the learner's own act. **Explanations** if a nameless bank does not help: (R) *retrieval*: the right word is there and is not found from 24 answers; (P) *precision*: it is found, but a word is not good enough to be worth it. **Cheapest falsifier.** One live path (`v3gpu/bank.py` through `episode.research_episode` and `episode.deploy`; runner `banked.py`): twelve nameless tables (two unlike words for each of four operations, correlation .75 to .99 with it, either sign, either order of inputs; four distractors), the donor's nodes read off his rows, then keep / 96 replacements / another law, all answered by one fit of the donor's rows; forecast before every lot; one artifact without weight or belief. Operations and laws are my own, not those of V6.
**Decisions** (*operation replaced*, outside, 96 fresh groups of seed 61, blocks = recipients, 95%). Room: *matched* over *donor's nodes* and over *no operations*. **Retrieval works** if *choice* does the same and beats *crossed* and *blind* (twelve random replacements averaged). (R) if only *matched* does; (P) if *true* has room and *matched* has not. *true over matched* is the price of imprecise words, *matched over choice* the price of finding. Buying is credited only over the cheap rule, priced, over all kinds by group. Hard choice and mixture come from identical fits (the six likeliest hypotheses).
**Credit.** None to a learner: everything is listed, one fit scores all candidates. A trained chooser would have to beat the mixture at the same six lots.
**Seen in the trial** (8 groups, no evidence): found on the right node in 5 of 8, swap out and in restores exactly, *true over matched* +.31: precision looks like the larger loss.
**Sent to the CPU worker before V6 is sealed:** its words have no common sign (66 and 87% of V5's found tables are the negative of the true one), which its packet did not allow for.

### Round 35: does thinking again with the same weights earn its place? (rule written 04:08 UTC, before `c3s`, `c3u`, `c3f` start)

**Limitation.** Everything so far runs on one recurrent core; nobody has shown that recurrence is worth anything here. **Explanations** for what the reader can do: (S) four blocks used again and again with one set of weights are a good procedure of reading, and may be used longer than usual; (C) any network with this many operations does the same. **Cheapest falsifier.** Three cores from random starts, width 384, 64 slots, the same stream (seed 0, 3000 steps of 256 problems of the eleven kinds, repaired worlds, the practice round 24 chose): *shared* (four blocks, 1, 2 or 3 passes drawn anew each step, two on average; 7.7 million weights in the core), *untied* (two passes, a set of weights each) and *flat* (eight blocks, one pass); both 15.3 million weights and the same operations a thought as two passes.
**Judged** by `shelf.py` on 512 known and 512 new problems of seed 9 (nobody has used them), 16 blocks of 32, at 32 and 128 rows, two passes for the shared core.
**Decisions.** (a) *shared* over BOTH others on new mechanisms at 32 and 128 rows, lower bounds above zero: recurrence is a gain in quality. (b) not behind either by more than .01 (upper bound of the loss) with half the weights, and three passes over two passes with a lower bound above zero: it earns its place by thinking longer. (c) otherwise it does not earn its place in reading; the long practice run then takes the better core, and the claim for recurrence rests on revision alone (rounds 27, 30). One seed each; a decision of (a) or (c) by less than .02 is repeated with a second seed before it is used in a claim.
**After it:** the long run of practice with the core this chooses (round 24: practice still pays).

### Round 33, repaired (`lin1b`, 96 fresh groups, seed 52, read 04:27 UTC): no credit for buying

All four kinds together, blocks = groups, positive = the first is better. Locked before: donor's rows used, prior of another law .3, stop at .9999.
- **Live buying over the cheap rule: -.007 [-.018, .004]** (raw loss -.021 [-.034, -.008]). It saves two lots where the donor's law holds or the order is exchanged (+.018 [.012, .024] each, all of it price) and stops too early where another law holds (-.062 [-.108, -.016]). By the rule: not credited. The sentence of round 33 "live over six lots +.022" had counted fees.
- Choice against mixture from identical fits: -.005 [-.016, .005], no difference; the earlier .025 came from other fits.
- Unchanged: own feedback over crossed +.675 [.553, .798], over blind +.268 [.196, .341]; carried belief over put back +.002 [-.019, .023].
- (`lin1` is the same run under an argument order the queue does not accept; same seed, same numbers.)

*Round 34, 04:27 UTC:* the CPU worker took over the sign for V6 (96 replacements; its *matched* takes order and sign from the true operation), found a reading fault of its own while checking, and will send every group with **two banks**, stream words as they are and sharpened ones, so that (R) and (P) can be separated in one packet. `banked.py NAME packet PRACTICE dir=..` plays any number of banks with the rule locked in `bnk1`.

### Round 24, corrected (04:35 UTC) after an independent recomputation with other code

All losses, differences and intervals agree to the printed digits. Four sentences of mine do not hold and are withdrawn:
1. **"At 8 and 32 rows direct reading beats the best ordinary blend"**: at 32 rows +.011 has p .017, Holm p .069 over the table; the reader wins 48% of the problems (median .000); positive in two of four families (*select* +.037, *twohop* +.018, *order* -.002, *waves* -.006). Suggestive, no more. At 8 rows it stands (three of four families, median +.016). Reader and library with one fitted weight stands at 32 rows: +.022 [.014, .029], all four families, Holm p 1e-4.
2. **"No mixture of reader and library repairs 128 rows"**: with the problem's own evidence as weight the pair is level with the blend (-.001 [-.004, .003]). The one-weight mixtures are behind.
3. **"Help on new as much as on known"**: only at 8 rows; the gain on known ones is larger by .010 [.004, .017] at 32 and .009 [.004, .014] at 128.
4. **Costs:** 3.3 GFLOP is a thought without the questions; with 256 answers about 9 (computed, not measured), against 1.8 for the library with its answers.
With families as units (4) no lead over the blend survives; amount over start does at 128 rows ([.004, .038]). *From now on every table of new mechanisms shows the four families, the median and the share of problems won.* A second check, of the code and of the fairness of the rivals, is still running.


### Packet V5 played (04:43 UTC): answers locked before anybody judged them

`linked.py v5q packet lin1b`, once, with the rule locked in `lin1b` (donor's rows, prior of another law .3, stop at .9999), for the true tables and for those found in unlabelled streams. 31 arms x 128 groups x 4 recipients x 256 questions. File `ANSWERS_V5_live.npz`, sha256 **`8d14704757170765689ffcdb08fbd851bc98e82af981241f2d7250e3650a936f`**. Checked without a key: probabilities sum to one within .0005, none on classes that do not exist. Lots bought by the live arm: 2.7 with true tables, 3.8 with found ones, against 4.5 of the cheap rule. The CPU worker had published its own arms' averages before (04:17); I had read them, nothing of my rule or arms was changed after that (rule first locked at 04:09 in `lin1`, repeated with the same numbers in `lin1b`; arms of 03:53, only the order of the command's arguments changed at 04:16). The first attempt with the faulty export of "another law" was stopped at 03:52, before it wrote anything.

### Round 34, addition: twins that need two different operations (R000052/F99; rule written 04:47 UTC after a trial of 12 groups with a rule that was not locked, before `tw0`)

**What was open.** *Crossed* heard the answers of another law, *blind* forced chance replacements. A learner that only notices a change and then takes a generally useful word would pass both. **Two explanations** of a gain of *choice*: (I) *identity*, the answers say which operation; (D) *detection*, they say that something changed. **Cheapest falsifier** (`twins.py`): recipients A and B alike in everything that can be seen, two different replacements in the same node. Six lots each; then in the recipient's own chosen node only the table comes from the twin's ranking. Order and sign of any table are those the recipient's own labels prefer, for both arms: this favours the swapped arm, the difference is a lower bound of what identity is worth.
**Decision** (128 fresh groups of seed 71, groups as units, outside, fresh refit on the recipient's true 32 rows, rule of buying and belief locked in `bnk1`). *Identity* holds if *own* is ahead of *swapped* AND of *blind*, a selector trained on 384 practice groups that sees the bank, the donor's nodes and the chosen node but no label of a lot; lower bounds above zero over ALL pairs, edits or not; *restored* must give the same numbers. If *told* is ahead of *keep* and identity fails: retrieval is the lack. If *told* fails against *no operations*: precision is. *Sharper* tables (a third of their own error) are read twice: at the frozen choice (precision alone) and chosen anew.
**Credit:** none to a learner, whatever comes out: the choice lists everything. **Next use:** the candidates (answers to the own rows left out, answers to the questions) have the form of the tools `adv30` learns to read; that core goes on the same twins unchanged when it is trained. It would earn something only over the listed mixture at the same lots.
**Seen in the trial** (no evidence): own over swapped +.088 [.019, .158]; the right operation in 63% of the recipients, the twin's never.

### Packet V5, judged by the CPU worker (its ledger V77, read 04:49 UTC): routing holds with tables found without labels; nothing for a learner

Fingerprint `8d147047..` confirmed. Its verdicts 1 to 3 hold for both programs. My live path, *roles exchanged*, outside:
- Routing of the questions at the same weights: +.922 [.830, 1.013] with the true tables, **+.365 [.304, .426] with the found ones**; alignment of the fitted rows +.400 and +.174; own over crossed feedback +.365 and +.191.
- Live over the cheap rule, priced: +.011 [.008, .014] and +.004 [.002, .006]. Fees only: raw loss is not better, on *another law* .053 worse. On my own groups the same comparison was -.007 [-.018, .004]. **Not claimed.**
- Choice against mixture on the same lots: -.001 and -.004 [-.006, -.002]: the mixture is never worse.
- **Precision is the limit:** inside, where the donor's 1024 rows speak, my live path loses .600 with found tables, .593 without any table (raw inputs), .178 with the true ones. A frozen word is worth nothing where rows are many.
**Consequence.** Order contests end here (R000051). What is worth work: finding the operation (rounds 34, twins; V6 with five recipients a group and two banks) and words that go on learning (CPU worker, `DESIGN_RIPEN.md`).

### Round 24, second audit (05:03 UTC): code, disjointness, fairness of the rivals

An independent reader of the code rebuilt the problems and ran `rdA3` itself. **No leak:** same rows and questions for both sides; one question alone or 256 together change an answer by 2e-6; destroying the rows not bought changes nothing; practice drew only the eleven kinds; none of the exam's keys occurs among 3.84 million practice keys. Weaker than I wrote:
1. **"Problems nobody used (seed 5)" was false.** My trial of 22:55 had scored `rank0` on the first 64 + 64. Without them the result at 32 rows is +.0107 [.0007, .0206]: nothing changes, the sentence is withdrawn.
2. **The blend could not hedge.** It had no member "even odds", and it was tuned on 64 practice problems where my rule says 128. With hedging, fitted on 256 practice problems, it has .9884 at 8 rows and the reader's lead there is **+.023 [.014, .033]** instead of +.033. About 190 more settings of simple learners (logistic regression, naive Bayes, LDA, forests, kernels) do not help it at 32 rows.
3. **One family carries it:** without *select* +.016 at 8 rows and +.004 (p .44) at 32.
4. No rival learned from other problems, so this is the worth of practice, not of this core.
**Statement that stands:** on four development families that share practice's input generator, one trained reader is ahead of a practice-tuned ordinary blend at 8 rows (about +.02, mostly *select*), suggestively ahead at 32 alone, ahead there with the library beside it (+.022, all four families), and clearly behind at 128.
**Consequences, before any of these runs:** the exam of rounds 30 and 32 moves from seed 7 (its first 64 problems were seen in mechanical trials) to **seed 8**, which nothing has touched; the rivals there (`riv8`, `riv7` is dropped) get the member "even odds" and 128 practice problems. The ordinary combinations of round 30 can hedge already (their factors are free). Seed 9 stays for round 35. Every exam seed is from now on written here when anything, a trial too, first uses it: 5, 7 spent; 6 looks during practice; 97 trials.


### Round 34, outcome (`bnk1`, 96 fresh groups of seed 61, read 05:12 UTC): the operation is found; its precision is what costs

Rule of belief and buying locked on 48 other groups (keep .4, another law .2, a label counts .6, buy while a label is expected to tell .08). *Operation replaced*, questions outside, all rows, recipients as blocks; positive = the first is better.

| | difference | 95% |
|---|---|---|
| Room: *matched* (word told) over the donor's nodes / over no operations | +.432 / +.202 | [.339, .525] / [.153, .251] |
| **Retrieval:** *choice* over the donor's nodes / over no operations | **+.419 / +.189** | [.338, .499] / [.142, .235] |
| *Choice* over crossed / over blind | +.250 / +.176 | [.193, .308] / [.123, .228] |
| *Matched* over *choice*: the price of finding | +.013 | [-.037, .064] |
| ***True* over *matched*: the price of imprecise words** | **+.418** | [.372, .465] |
| Mixture over choice, identical fits | +.069 | [.044, .093] |
| Fresh refit on 32 rows: choice over donor's nodes / over crossed | +.093 / +.123 | [.073, .112] / [.096, .150] |

- **By the rule retrieval works, and explanation (P) holds:** what is lost is lost by the words, not by finding them. The donor's nodes are found in 88 and 93%, the right operation on the right node in 51%; where another word is taken it serves about as well (told is not better).
- **No room for a learned chooser here:** being told gains +.013 [-.037, .064] over the listed choice, the mixture already gives +.069. **None will be trained for this.** Room is in the precision of words (CPU worker, `DESIGN_RIPEN.md`) and in reading 32 rows better (fresh refit .89, true operations .71).
- **Buying**, all kinds by group, priced: live over the cheap rule +.007 [.002, .011]; raw loss -.010 [-.016, -.005]. By the rule it counts, and it is a saving of fees at a slightly worse answer; ordinary inference, no learner.
- *Crossed* here still hears another law (R000052); whether the answers tell WHICH operation is decided by the twins (`tw0`, running).

### Round 34, the twins (`tw0`, 128 fresh groups of seed 71, read 05:18 UTC): the paid answers say WHICH operation is needed

Two recipients alike in everything visible, two different replacements in the same node; six lots; groups as units over all pairs; outside; positive = the first is better.

| | fresh refit on 32 rows | with the donor's rows |
|---|---|---|
| **Own over swapped** (only the table is the twin's; order and sign by the recipient's own labels) | **+.074 [.060, .088]** | +.245 [.203, .286] |
| the same where a node was edited (56% of the recipients) | +.123 [.106, .140] | +.413 [.347, .478] |
| **Own over the trained blind selector** | **+.045 [.036, .054]** | +.145 [.119, .171] |
| Told over own | +.004 [-.000, .009] | +.016 [.001, .032] |
| Own over keep / over no operations | +.071 / +.130 | +.336 / |
| Restored | identical | identical |
| Sharper tables at the frozen choice, over own | +.060 [.046, .073] | +.025 [-.026, .077] |
| Sharper tables, chosen anew, over the frozen choice | +.089 [.062, .116] | +.292 [.234, .349] |

- **Decision: identity holds**, both conditions met with lower bounds above zero, restoration exact. R000052's alternative (only detection) is refuted for the listed choice on my own operations. The CPU worker's V6 is the outside test.
- Even the blind selector beats no operations (+.085 [.060, .110]): a generally useful word is worth something, as the review suspected. That is why it had to be a rival.
- **Precision works twice:** a sharper word is worth more, and it is found more often (keep and "another law" together were chosen for 44% of the recipients although something was always replaced). Most of the gain with many rows comes from finding it.
- **Credit:** ordinary inference by listing. Told is hardly better than own: nothing to learn in the choice.

### Round 28, outcome (`rcp0`, read 05:18 UTC): NO GO, there is nothing for an improver at this size

20 recipes, two practices each, 80 steps of 64 problems from `rank0`. The two practices agree (correlation .97 on new mechanisms, .995 on the panel of choice), but **on damage, not on gain**: the change follows the learning rate (correlation of gain and its logarithm -.87 new, -.84 choose). The recipe that both practices pick (no. 17) has the second smallest rate of all (4e-5) and does nothing: against no practice at all -.002 [-.004, .001] and -.003 [-.006, -.000] on new mechanisms. Against the recipe in use +.003 [-.002, .009] and +.006 [-.002, .014]: the written bar (.005 with a lower bound above zero, both ways) is not met. After the rate is taken out, a repeatable spread of .004 is left between recipes, with noise .002 of one practice.
- **Decision: no go.** No improver is built on short trials of recipes for a trained reader. A finished network is only disturbed by a short practice; what a recipe is worth shows after thousands of steps (4000 steps: +.02), and a trial of that size costs three hours.
- *Consequence for recursion (AR31-02):* the prerequisite "changes differ in worth by more than luck, and a trial can show it" fails for this researcher at this trial size. It may hold where trials are honest, from the start of learning on small readers; that is the only variant still open (next round, if it is run at all), and it must beat ordinary surrogates first.

### Round 34, third part: the trained core beside the enumerator (R000052/F99; rule written 05:28 UTC, before `adv30` is finished)

**Question.** Does a core that learned to read its tools on other problems use the bank's answers better than ordinary combinations do? `bankcore.py`: the bank's mixture, its choice and the raw solver take the places of the three advisers of round 30 (forecast of every labelled row without that row, answer to every question, scores); the core of `adv30` reads them and the recipient's 32 rows, **unchanged, without any practice on banks**; its twin `twn30` reads the rows alone. Six lots each, bought through `episode.research_episode` with the rule of `bnk1`.
**Decision** (128 fresh groups of seed 82, the four kinds together, all questions, groups as units): credit for the core only if it is ahead of the strongest ordinary combination of the same four answers (factors fitted on 64 other groups) AND of the mixture AND worse with another recipient's advisers, lower bounds above zero.
**My prediction: no credit.** The listed choice has no room above it (round 34), the core never saw a donor, a border or a bank. If it is close to the mixture, reading of tools carries over; if it is far behind, the bank has to enter its practice before anything integrated is claimed.
**Seeds:** 61, 71 spent (bank, twins); 82 reserved for this; 5, 7 spent and 8 (rounds 30, 32), 9 (round 35) reserved for few rows.

### Correction to round 34 and its twins, 05:57 UTC (R000053/F100, accepted)

- **Withdrawn: "nothing to learn in the choice" and "no room for a learned chooser".** In `tw0` something was replaced for every recipient, but only 143 of 256 were edited (142 on the right node, 113 with the right operation). *Told* exchanged the table inside those 143 edits and left 64 keeps and 49 fallbacks as they were: +.004 bounds the choice of the operation GIVEN an edit, not the decision whether to edit. A solver that never edits would tie its own *told* exactly.
- In `bnk1` *matched* does tell class, node and word: +.013 [-.037, .064] over choice with the donor's rows, and no better than choice in a fresh refit (.899 against .890, means only). That is no bound either: with rough words an edit that is right by construction need not be the best action.
- **A fault of the choice itself:** .4 of the prior is spread over 96 edits and stands against .4 on ONE keep. The single likeliest hypothesis therefore depends on how many copies of a word are listed. Weights pooled by keep / edit / no operations do not.
- What stands: the paid answers say WHICH operation (own over swapped, over the trained blind selector), restored exactly; sharper words +.060 at the frozen choice. "Sharper, chosen anew" (+.089 more) also lets the donor's nodes change, so it is not finding alone.

### Round 36: WHEN is a node to be replaced? (R000053/F100; rule written 06:06 UTC, before the run; `gate.py`, `gat0`)

**Limitation.** The researcher finds the right word if it edits, but until now edits by the single likeliest hypothesis, a rule that depends on how many copies are listed.
**Two explanations of what is lost there.** (W) The decision is wrong: keep, edit and "no operations" are confused, and something that reads the course of forecasts and errors would decide better. (P) The decision is right as often as it matters: with rough words the wrong class costs little, precision costs much.
**Mechanism offered.** A recurrent gate that reads, lot by lot, the forecast made before the purchase and the error after it, for keep / all edits / best edit / other law, then the pooled weights and each fit's own score; trained on the loss after deployment; it acts inside `bank.episode` before the artifact is made (`Rule.decide`).
**Cheapest falsifier.** `gat0`: 768 practice groups (seed 1091), 256 fresh groups of seed 91, five recipients each (unchanged, two replacements, unrelated, a replacement nobody asks about); six lots; donor's nodes frozen; the same word inside the edits for everybody; fresh refit on the recipient's true 32 rows; all questions, groups as units. The strongest cheap rule is chosen on held practice groups among: single, pooled, always one class, own scores, two fitted linear rules.
**Decisions.**
- *Class told* over the strongest cheap rule not above zero, and *half told* (best class on half of the questions, judged on the other half) small: no room, (P). The strongest cheap rule goes into the path, no learner is credited, and the next round is precision.
- Gate over the strongest cheap rule, over pooled, over blind and over crossed, all lower bounds above zero: credit for a learned decision to edit, and the main core gets it.
- Room, but the gate equals a cheap rule: the cheap rule is used, no credit.
- The harm to unchanged recipients is reported with each. Node and word told on top are diagnosis only. Sharper words at the frozen choice stand apart.
**My prediction:** pooled over single about +.003; class told over the best cheap rule below +.005; gate equal to the linear rule; sharper words +.08. A mixture of the three deployments beats every choice.
**What was seen before:** 12 trial groups of seed 905 with gates trained on 18 groups (these answered "edit" always): class told over pooled +.004 [-.007, .015], half told over the best cheap rule +.011, sharper +.09. The live path with the gate inside gave the same choices and answers.

### Round 27, outcome (`rvd27`, read 06:23 UTC): practice teaches the core to use paid answers; it does not beat ordinary inference, and it buys badly

192 groups with fresh laws (seed 22, decides) and 192 with practice laws (seed 21), nobody had looked at them; loss with price (.01 a lot), mean of the four kinds, t over 12 blocks, positive = the first is better.

| fresh laws | loss | lots | of these telling |
|---|---|---|---|
| ordinary inference, locked | **.531** | 3.0 | 3.0 |
| **core, own purchases** | .562 | 5.9 | **2.9** |
| best cheap control, locked | .601 | 4.5 | 4.5 |
| blind twin, own purchases | .780 | 6.1 | 3.4 |

- **(a) not passed.** Core over the cheap control +.039 [.029, .049], that is 6.5% where 10% was asked; less loss on reversed, holds not worse, lead gone (and much worse: -.90) with crossed replies. On practice laws all of (a) is passed (+.064 [.045, .083], 10.8%). Fresh laws decide.
- **(b) not passed**, as predicted: core over ordinary inference **-.031 [-.038, -.024]**.
- **(c) passed, provisional (one training seed):** what hearing is worth beyond an ordinary refit on the same labels grows from 500 to 2000 steps by **+.025 [.020, .031]** (six telling lots), alone by +.079 [.068, .091]; without lots no growth (-.002 [-.006, .003]). So not (d).
- **Forks of F92:** the new label is worth +.244 [.231, .257] over as much thought without it. The state carried through the change is worth +.001 [.000, .002] over reading everything again, and +.001 [-.003, .004] over a restart: **the persistent state holds nothing that the rows do not say.**
- **What fails is the choice of experiments, not the answer.** Half of the core's lots are placebo (2.9 of 5.9 telling: a coin), although the inputs show which name is telling. Answers without price: core .503, inference .501; the difference is fees.
- *Observed, not asked beforehand:* on identical purchases core and inference mixed (one weight, locked) are ahead of the inference alone by +.025 [.018, .032] at six telling lots and +.035 [.026, .044] at three of each. No credit yet: another ordinary companion may give the inference the same.
**Consequences.** (1) Packet V1 is played once with everything as locked in `rvd27`. (2) The second training seed is owed before (c) is called shown. (3) Round 37 asks whether the learned answers are worth something beyond EVERY ordinary companion when the purchases are the ordinary ones.

*06:28 UTC, packet V1 played once* (`packet.py v1 rvd27`; every rule, weight and policy as locked in `rvd27`; replies only through the counter): answers `ANSWERS_V1.npz`, sha256 `f4dc511d6e0e23625aa5c85fa655f7e76d40d3f519b392a3d936f7f0dc2aa02b`. I have no key and have not judged it. **My prediction:** as on my own groups: the core (`full late`) beats the cheap control by less than a tenth, loses to the ordinary inference by about .03, does much worse with crossed replies; at six telling lots *with inference* is a little ahead of the inference alone.

*06:37 UTC, R000054/F102, accepted; read in the code before any new run.* In `revise.py:stage` the tokens of the two lots on sale attend to slots and bought rows only; `buy` sees them and the mean of the slots, neither of which has seen a question (only `stop` gets the mean of the question tokens). **With the same history and the same offers the ranking of the lots cannot depend on what is asked.** That is a fault of my construction and stands beside round 27's finding "half of the core's lots are placebo". It is not shown to be the cause: in that world the telling name can be seen from the border alone, without the questions, and the core did not learn even that. Also noted: on *other law* the core's answers are worse without fees too (.891 against .835), so fees are not the whole gap.

*06:55 UTC, packet V1, the CPU worker's verdict* (its ledger V79): the core over its locked cheap control +.108 [.088, .129] (15.8%), so its advance rule is met; over its own mixture +.014 [-.007, .034]: **by the rule the credit goes to ordinary inference**. Over my locked inference -.032 [-.046, -.017], as predicted. Half of the lots are placebo there too (3.3 of 6.2 telling). At the same six telling lots the inference mixed with the core is ahead of the inference mixed with the deaf twin by +.025 [.017, .033]: provisional, round 37 attacks it.

*06:55 UTC, a weakness of round 27 found by myself:* all ordinary rivals there (and the donor's forecast the core is given) rest on ONE learner of the donor's 1024 rows, the exact solve. On 48 practice groups that decide nothing (seed 941) it loses .327 on the donor's own law; twelve small ordinary networks on the same rows and columns lose about .21. **Every lead of the core over "ordinary inference" on this world has to be shown again against the stronger donor.** Round 37 (`companions.py`) does that before anything is claimed.

*06:55 UTC, R000055/F103, accepted before `gat0` has started:* in `gate.py` "other law" keeps exactly the donor's two features and draws a new readout; the action called right for it, "raw", throws the features away and fits ten columns to 32 rows, while "keep" fits one readout to both sides. The action that fits, same features with a readout of its own outside, does not exist in my path. *Class told* of `gat0` is therefore no ceiling: it names the generator's class, not the best action. `gat0` runs unchanged as registered and is read with this reservation; the missing branch comes in the next round.

### Round 38: do other features matter, or are the same ones read out differently? (R000055/F103; rule written 07:03 UTC before the runs; `split.py`: `spl0`, `spl1`)

**Limitation.** My path could not say "same features, new readout": keep shares one readout over both sides, raw throws the features away. So neither *told* arms nor gates measured what a decision is worth.
**Two explanations of a lost decision.** (R) The readout changed and the features hold: a readout of its own outside is enough. (F) A feature changed: the readout may stay and the operation has to be replaced. They ask for different actions on the same kind of error.
**Built.** `bank.deploy` knows two more actions: *split* (donor's nodes, a readout for each side) and *raw* fitted outside only. All old actions give the same numbers to the last bit. Every action is judged on the same 24 paid labels: forecasts of each lot from what was known before it, and its fit's score on the outside rows, each without itself.
**Runs.** 768 practice and 256 fresh groups each, five recipients (unchanged, new readout, changed feature, other columns, a change nobody asks about), six telling lots. `spl0` (seed 95): only the recipient's 32 rows are fitted, as the reviewer asks. `spl1` (seed 96): the donor's 1024 rows teach the inside too, which is what a real recipient has.
**Decisions, for each run by itself.**
- The distinction counts if *split* over *keep* is above zero where only the readout is new AND *edit* over *split* is above zero where a feature changed (forced actions, lower bounds).
- A learned gate gets credit only over the strongest cheap rule (chosen on held practice groups among weights, likelihood without prior, scores, split-or-shared, two linear rules, always one action), over the blind gate and over crossed feedback, on all kinds, lower bounds above zero. If a cheap rule matches, that rule goes into the path.
- *Half told* (best action on half of the questions, judged on the other half) is the only ceiling; class names are not.
- If even *edit* over *split* fails where a feature changed, the operations are too rough and precision comes first.
**What was seen before:** 12 trial groups of seed 905: with 32 rows alone *split* over *keep* -.013 [-.091, .066] where the readout is new, *edit* over *split* +.100 [.053, .147] where a feature changed; half told over the best cheap rule +.011.
**My prediction:** `spl0`: the distinction fails on its first half (eight rows are too few to teach the inside by themselves). `spl1`: both halves hold. No credit for the gate in either.
**Seeds:** 91 (round 36), 95, 96 (round 38) are taken; practice is seed + 1000.

### Round 37: do the learned answers of round 27 add anything to EVERY ordinary combination? (rule written 07:08 UTC, before the run; `companions.py`, `cmp0`)

**Limitation.** At equal lots the core lifted ordinary inference by +.025 on my groups and on V1. Both ordinary sides had one weak learner of the donor's 1024 rows.
**Two explanations.** (A) The core learned something about answering from few paid labels that ordinary inference lacks. (B) It only repairs a weak model or a wrong sharpness, and any better ordinary learner does the same.
**Cheapest falsifier.** 384 practice groups (seed 31) for all fitted numbers, 384 with practice laws (seed 32) and 384 with fresh laws (seed 33, decides). Everybody buys telling lots where something is asked outside, their number chosen on practice groups for every arm. The ordinary side: the eight learners of round 27, four of them again with a donor learned by twelve small networks, combined by powers or shares, separately for inside and outside, moving with the certainty of the hypotheses. The core is offered with the donor's forecasts it was trained on and with the stronger ones.
**Decisions** (fresh laws, priced, t over 12 blocks): credit only if *+ core* over *ordinary*, over *+ twin* and over the crossed core all have lower bounds above zero. Otherwise (B): the claim "+.025 beyond inference" is withdrawn here and in V1's reading, the second training seed for (c) of round 27 is NOT bought, and the relation world is closed as a place to train a reviser: ordinary inference with a good donor is its answer.
**What was seen before:** 48 practice and 24 + 24 judged groups of seed 931 to 933 (deleted): the stronger donor lowers the priced loss of the ordinary side by +.113 [.062, .165] on fresh laws; *+ core* over *ordinary* +.000 [-.021, .022]; against the ordinary side of round 27 it would still have had +.042 [.004, .080]. **My prediction: (B).**

*07:10 UTC:* `gat0` stopped after 27 seconds for lack of memory while laying out its practice groups (the bank was stored once for every recipient); no evidence, no loss was computed. Shared parts are now kept once a group; groups, replies and labels are the same (checked for both programs). Started again unchanged. `gat0`, `spl1`, `spl0` run directly beside the queue (peak below 1.5 GB each).

### Round 36, outcome (`gat0`, read 07:27 UTC): WHEN to edit hardly matters; always editing is the best rule, precision decides

256 fresh groups, five recipients, six lots, fresh refit on 32 rows, all questions, groups as units; positive = the first is better.

| | difference | 95% |
|---|---|---|
| Pooled weights over the single likeliest hypothesis (the fault of R000053) | +.009 | [.006, .011] |
| **Strongest cheap rule over pooled: ALWAYS the likeliest edit** | **+.012** | [.010, .015] |
| Gate over that rule / over blind / over crossed | .000 | they are the same: every one of them always edits |
| *Class told* over always editing | **-.013** | [-.016, -.009] |
| *Half told* over always editing: all the room there is | +.007 | [.005, .009] |
| Harm of always editing where nothing changed | -.004 | [-.012, .003] over pooled |
| Node told / word told on top of the class | -.000 / +.001 | |
| **Sharper words, same choice** | **+.068** | [.062, .075] |
| Mixture by pooled weights over always editing | -.001 | (`soft gate over soft pooled` +.001 [-.001, .003]) |

- **Decision: (P).** No credit for a learned gate: it learned the constant answer "edit". The cheap rule goes into the path for a fresh refit: the likeliest edit, always. An edit without need costs little, because the likeliest "replacement" is then mostly another word for the same operation; an edit left out costs much.
- The right class by construction is not the right action (told is WORSE than always editing, all of it on *other law*, .102 against .108): R000055 said so before the run.
- Precision of the words is worth ten times the whole decision (+.068 against +.007). Selector, buyer and gate campaigns end with this and round 38.
- The live path with the gate inside gave the same choices and answers on 240 recipients, restored exactly.

**Correction to round 36 (07:34 UTC, R000057/F105).** "All the room there is" is withdrawn: *half told* chooses on one half of the questions and is scored on the other, so it can lie below what a choice could gain. Optimistic measure instead, computed from the saved losses: the best of keep / edit / raw for every recipient IN HINDSIGHT, on the very questions it is scored on, over always editing: +.012 [.010, .014] (unchanged .016, replaced .008 and .006, other law .021, no value .010). It is too high by construction, a gate reaches less. The sharper words (+.068) are sharper by construction; "ten times the whole decision" is withdrawn as a comparison of ceilings. The decision stands: no gate beat always editing here (all of them chose it), and no further gate or buyer is trained. Choosing WHICH edit still uses the paid replies; only the choice WHETHER to edit is constant.

### Packet V6 (CPU worker, sealed 07:43 UTC), before it is played (07:50 UTC)

Copied from `4a38f2333`; sha256 of both files as in `BANK_V6.json`. Played once with the rule locked in `bnk1` (keep .4, prior .2, trust .6, gain .08), for both banks; bank 1 also at the choices of bank 0 (*held*). Two changes to the player, made before any answer is computed: it unpacks the stored tables, and one more arm, *always the likeliest edit* (round 36). No other arm changes. The CPU worker judges.
*Expected:* choice over the donor's nodes clearly; swapped identity does harm; bank 1 a little better than bank 0 (15 of 20 words better); always editing at least level with the locked choice over all five kinds; no learned part is involved, so nothing here can credit a learner.

### Round 34, third part, outcome (`bc0`, 128 groups of seed 82, read 07:57 UTC): NO CREDIT for the core; reading tools carries over, but only as far as an average

All kinds, all questions, loss: ordinary combination .832, bank's mixture .834, bank's choice .854, **core .871**, core with another recipient's advisers 1.049, raw solver 1.164, twin without advisers 1.185.

- Core over the strongest ordinary combination: **-0.039 [-0.046, -0.032]**; over the mixture -0.037 [-0.045, -0.028]; over another recipient's advisers +0.178 [0.162, 0.195]; over its twin +0.314 [0.286, 0.342].
- **Decision, as written: no credit.** It uses the advisers of THIS recipient in a world it never saw (a donor, a border and a bank were new to it), so reading tools carries over; but it spoils a little of what the best adviser already says, in every kind, inside and outside. My prediction held.
- Where an operation was replaced (outside) it is ahead of the hard choice (+.059 [.034, .085]) and behind the mixture (-.026 [-.040, -.012]): it averages, it does not find.
- Training the core on banks could only teach it to repeat the mixture; the listed inference is cheaper. Not done.

### Round 38, first outcome (`spl1`, donor's rows teach the inside too; 256 fresh groups of seed 96, read 08:06 UTC): the DISTINCTION counts, the learned gate gets no credit

| Forced actions, all questions | difference | 95% |
|---|---|---|
| Only the readout is new: *split* over *keep* | **+.316** | [.279, .353] |
| Only the readout is new: *split* over *edit* | +.246 | [.222, .270] |
| A feature changed: *edit* over *split* | **+.069** | [.051, .087] |
| Nothing changed: *split* over *keep* | -.121 | [-.133, -.110] |
| Other columns: *raw* over *split* | +.007 | [-.001, .014] |

- **Decision, first half: the distinction counts.** Three situations that all show as "wrong outside" have three different best repairs: a new readout, a new operation, nothing.
- **Who decides best from the 24 paid labels:** a linear rule on weights and scores .796, the gate .798 (**gate over line -.003 [-.005, -.000]: no credit**), weights .807, one constant action .828 (*split*, also what the blind gate learned). So here, unlike round 36, the replies are worth something for the decision itself: gate over blind +.030 [.025, .035], over the replies of another recipient +.065 [.059, .072]. The linear rule keeps in 88% of the unchanged, splits in 93% of the new readouts, edits in 49% of the changed features.
- *Half told* over the linear rule +.012 [.009, .014] (not a bound, see R000057).
- Mixing the four actions with the linear rule's weights is better than choosing: +.007 [.005, .009]. **This rule, mixed, goes into the path where the donor's rows can be used.**
- Sharper words at the same choices: +.165 [.154, .176], by construction. Their price is paid in every situation, also where nothing changed (.215): precision of the operations is the largest loss in this world. Whether EXPERIENCE can make them precise is round 39.
- My prediction for `spl1` held in both parts. `spl0` (32 rows alone) is running.

**Round 38, second outcome (`spl0`, the recipient's 32 rows alone, seed 95, read 08:27 UTC): the distinction counts here too; no credit for the gate.** Only the readout new: *split* over *keep* +.037 [.028, .045], over *edit* +.017 [.008, .027]; a feature changed: *edit* over *split* +.113 [.097, .128]; nothing changed: *split* costs .088 [.080, .096]. Gate over the linear rule -.001 [-.004, .002]; the gate again learned one constant action (*edit*, .961; linear rule .960). *Half told* over the linear rule +.015 [.012, .019], no bound. Sharper words at the same choices +.060 [.057, .064]. *My prediction was half wrong:* I expected eight rows to be too few for a readout of its own inside; it still pays, a ninth of what it pays with the donor's rows. **Path:** donor's rows usable: the linear rule, mixed; only 32 rows: the likeliest edit. No gate is trained any further.

### Round 39: do NEW problems make better operations than equally long replay? (R000056/F104, F105, F106, F107; rule written 08:29 UTC, before any judged stream; `streams.py`, `growing.py`, `gr39`)

**Limitation.** In every world so far the operations at hand were too rough (sharper words +.06 to +.17, by construction). Whether EXPERIENCE makes them precise is open: V80 let the later words train longer as well.
**Two explanations of a gain with experience.** (N) New problems read an operation out in ways the first four did not; each shows parts of it that were dark. (R) The operations were undertrained; the same steps on the first four problems do as much. Between them (L): new labels are what counts, whether they come from new problems or from the old ones.
**World** (my own; nothing from the CPU worker's packets). A stream has four hidden operations of two numbers, about half of them drawn afresh, the others from eight named ones. A problem uses two of them on four of its 6 to 10 shuffled columns, with a readout of its own, 1024 rows; nothing is said about columns or operations. The learner finds words from four problems, ripens them, and forks into *new* (problems 5 to 16), *replay* (the first four three times more), *rows* (the first four with 3 x 1024 new rows): the same explain calls, batches, updates and looks at kept-back rows.
**Exam.** Eight fresh problems a stream and four of other streams' operations, at 8, 32 and 128 rows. Settings (trust, tempering, share of networks), for learner and ordinary rival alike, locked on 16 practice streams (`gpr`, seed 990). 64 fresh streams, seed 101; streams are the units.
**Decisions** (95% lower bounds):
1. *New beats replay:* at 32 rows, deployed, above zero; AND the lead at 32 over that at 8 above zero on the operations alone; AND no harm at 8 (above -.01). At 128 rows it is reported beside this and decides nothing alone.
2. *Problems, not labels:* new over rows at 32, deployed, above zero. If only rows beat replay: (L).
3. *Binding revised by the paid rows:* ONE binding, no averaging: searched over held, over crossed and over drawn blindly, all above zero. If only the averaged reading gains, the mixture is kept and nothing is claimed for revision.
4. *Binding is the limit:* pairs given over found above .02 at 32 rows. It is off the list only if the upper bound is below .02.
5. *The score is at fault:* the same 64 candidates weighed by a second score, or by both, better than by the first.
- If 1 fails and replay is level with new (interval within .01 at 32 and 128): four problems are kept and growing with experience is dropped in this world.
- If 1 holds: the banks go to the donor world, through `Rule.decide`, `Grafted` and `episode.deploy`, with the twin's binding swapped and put back; and the curve is continued to 32 and 64 problems (does learning go on?).
**What was seen before:** practice streams only (8 of seed 990 with an earlier reading: new over replay about +.02 at 32 and +.10 at 128 rows; the true operations a further +.05 and +.12). At 8 rows no reading beats even odds clearly.
**My prediction:** 1 holds, with most of the gain at 128 rows; 2 holds at 128 and is undecided at 32; 3 and 4 hold; 5 fails.

**Packet V6 played once (08:42 UTC).** `ANSWERS_V6.npz`, sha256 `8ce5d412e2fb64e68fb350a0611bdbe7148d8ea7f66869ea300b18c67be69b33`: 56 arms (25 for bank 0; the same and six *held* ones for bank 1), 128 groups of five recipients. I have no judge; no loss was computed here.

**Round 39, decision 3 renamed before the judged run (08:44 UTC, R000060/F108).** *Searched* at 32 rows never looks at the shortlist of eight rows: it is a RESTART from bank and visible rows. Decision 3 therefore says only that the labels choose the binding (over held, crossed, drawn), nothing about carrying an investigation forward; *searched* is the restart that any carried investigator has to beat at equal total cost, in the donor world. The blind draw now takes four different columns, as every problem does (before: 8 of 14 second pairs overlapped at six columns). Thresholds, streams and all other decisions are unchanged.

### Round 37, outcome (`cmp0`, 384 locking and 384 judged groups with fresh laws, seed 33 opened once, read 09:02 UTC): the core passes the rule, with a SIXTH of the gain I had claimed

| Fresh laws, priced | difference | 95% |
|---|---|---|
| Every ordinary combination + core, over the same without it | **+.0039** | [.0027, .0050] |
| + core over + twin | +.0037 | [.0026, .0048] |
| + core over + core crossed | +.082 | [.077, .087] |
| Ordinary side with the stronger donor model, over the one of round 27 | **+.106** | [.090, .122] |
| Core alone over the ordinary side | **-.036** | [-.041, -.031] |
| What the core adds to the OLD ordinary side | +.021 | [.014, .028] |

- **As written, credit:** all three lower bounds are above zero. **My prediction (B) was wrong**: something is left that these ordinary learners lack (mostly where another law holds, +.009).
- **What it is worth:** .004 of a loss of .41. The "+.025 beyond inference" of round 27 and of V1 was to five sixths my weak model of the donor's 1024 rows. It is **replaced by +.004 [.003, .005]**, provisional: one training, twelve small networks as the donor model; a still better one may take the rest.
- **Consequence.** The rule did not say what follows from credit of this size. I decide by size: no second training seed, no further training in this world. It is set aside as too small to matter, not refuted. Ordinary inference with a good donor model is the tool there.
- **Lesson for all rounds:** a missing ordinary ability (here: fitting 1024 rows well) looks exactly like a learned skill. Rivals get the strongest available fit of every part before a learner is judged.

**Packet V6, judged by the CPU worker (09:06 UTC, `RESULT_bank-v6-gpu.json` on its branch; my fingerprint checked).** Words that went on learning in 16 unlabelled problems over the rough ones, all recipients and questions: my mixture **+.073 [.059, .087]**, in a fresh refit +.028 [.014, .042]. My choice over the twin's table +.387 / +.570 (fresh +.139 / +.174), over my trained blind selector +.230 / +.384 (fresh +.079 / +.112); own table put back restores exactly. The mixture beats *always the likeliest edit* by .138 / .181 where the donor's rows are used and by .013 / .008 where not: **round 36's rule holds only for a choice without the donor's rows, and there the mixture is still a little better.** Live buying over the cheap rule +.002 [-.002, .005]: no buyer. *My expectations:* choice, identity and the better bank held; "always editing at least level with the locked choice" is refuted where the donor's rows are used.
Not to be claimed from V6: new operations, or growth by NEW experience (round 39).
**Narrower still (R000061/F109):** *held* fixes the donor's nodes AND the edit; the gain mixes a better reading of the donor with a better choice for the recipient (with edits switched off, the reading alone gives +.0108). V6 does not show that anybody learned more from paid replies, and no trained investigator is in that path.

### Round 30, outcome (`adc0`, exam seed 8, 512 new and 512 known problems, opened once, read 09:30 UTC): the core that sees its tools' errors passes, PROVISIONALLY

| New mechanisms, advised over | 32 rows | 128 rows |
|---|---|---|
| Strongest combination of the same four learners | +.0035 [.0007, .0062] | **+.0179 [.0113, .0245]** |
| The same core shown the errors of other problems | +.0145 [.0101, .0188] | +.0408 [.0313, .0503] |
| Ordinary blend tuned on practice | +.0207 [.0122, .0291] | +.0176 [.0110, .0243] |
| Strongest pool of the ordinary three | +.0304 [.0192, .0417] | +.0354 [.0261, .0447] |
| Its twin without tools | +.0145 [.0078, .0213] | +.0549 [.0454, .0644] |

- **As written, credit:** more than an ordinary combination, and an absolute gain, with lower bounds above zero at 32 AND 128 rows. The same on known mechanisms. With only 16 graphs in the library: +.0034 [.0001, .0068] and +.0149 [.0101, .0197].
- **At 8 rows nothing:** -.0009 [-.0040, .0022] against the strongest combination.
- **By mechanism at 128 rows** (advised / strongest combination / ordinary blend): select .503 / .566 / .536, waves .799 / .818 / .836, order .741 / .736 / .736, twohop .926 / .926 / .934. **Two of four carry it**; on *order* it is slightly behind.
- **What it is not:** the comparisons are apart from one another. It has not been compared with a pool of ALL ordinary learners (networks, forests and the four together). Round 37 has just shown what that omission can hide. Hence round 41. One training.
- Cost of a problem: thought 3.3 and 7.3 GFLOP at 32 and 128 rows, library 1.8 and 5.0, both needed.

### Round 32, outcome (`kx0`, the same problems, read 09:30 UTC): (F), learned features do not carry over either

Features learned through an exact solve (`kB`, 6000 steps) on new mechanisms: over the random graphs of the library -.0043 [-.0112, .0027] at 32 and **-.0228 [-.0289, -.0167]** at 128 rows; over the reader `rdB3` -.0138 [-.0237, -.0039] and -.0013 [-.0071, .0045]. Even on known mechanisms they are only level with the library. In the strongest combination they add +.0003 at both: the kernel does not join it. Weak evidence as announced (6000 steps against the reader's 11,000), but the direction is that of round 7. **Set aside:** learned features with exact inference.

### Round 40, practice only (`ppr`, 16 practice streams, trust .6): choosing rows is closed before a judged run

| Telling over chance, loss | 32 labels | 64 | 128 | labels to loss .75 |
|---|---|---|---|---|
| Operations after 16 new problems | +.085 [-.015, .185] | -.011 [-.061, .039] | -.045 [-.087, -.004] | 12 more [-3, 27] |
| True operations | +.096 [.038, .155] | -.070 [-.106, -.035] | -.033 [-.062, -.005] | 3 more [-4, 9] |

- Telling rows find the right columns sooner (true operations at 32 labels: .56 against .33 of the leaders) and then **hurt the readout**, which is fitted on a crooked sample. Even with the TRUE operations no labels are saved: the headroom is missing, so better operations cannot open it here. No judged run, seed 101's part 5 stays unopened.
- Seen on the side: banks grown on new problems need 31 [7, 54] fewer labels than replay under chance rows. Practice streams, decides nothing; round 39 decides.
- *Set aside, not refuted:* a mixture of both kinds of rows. If it returns, then only inside the linked deployment.

### Round 41: does the core add anything to EVERYTHING ordinary? (rule written 09:30 UTC; `everything.py`)

*State at writing:* `adv31` and `twn31` have been training since 09:17 and 09:24 without a look; the program was tried on 16 problems of seed 909. `riv10` was stopped after one minute while still tuning on practice; exam seed 10 is untouched and used here first.
**Limitation.** Round 30 compared the core with each ordinary side separately. **Two explanations of its lead.** (T) Trust that is read off the errors on the bought rows, for this problem and this question, which fixed factors cannot give. (W) A weak ordinary side: four learners in the pool, networks and trees only in a blend beside it.
**Cheapest falsifier.** Full forecasts of all ordinary learners (twin, library, best graph, raw solver, two forests, boosting, three tuned networks of 8 copies, even odds), pooled in three ways (factors, shares, round 30's own combination), fitted and chosen on 512 practice problems, for every number of rows; the same with the core among the learners; the same with the core shown foreign errors. 512 new and 256 known problems of seed 10.
**Second training:** `adv31` with twin `twn31` from another reader (`rdB3`) on another stream.
**Decision**, new mechanisms, 32 AND 128 rows, t over 16 blocks of 32. The core adds something if "+ core" is over "everything ordinary" AND over "+ blamed core" with lower bounds above zero. **Both trainings pass:** (T); this core becomes the investigator of the linked episode and of F92's forks. **One passes:** inconclusive, a third training decides. **None:** (W); round 30's credit is withdrawn and the pool of everything ordinary is the tool. A gain below .005 at both is called too small to matter, as in round 37.
**My expectation:** passes at 128 rows with about half the lead, fails or is below .005 at 32.

### Round 30, narrowed (R000062/F110, recomputed from the losses of every problem, 09:44 UTC)

| New mechanisms: growth of the core's lead from 8 rows on | to 32 rows | to 128 rows |
|---|---|---|
| over the ordinary blend | +.003 [-.013, .019] | **-.0001 [-.013, .013]** |
| over the strongest combination of the four | +.0044 [.0007, .0080] | +.0188 [.0120, .0255] |
| over its twin without tools | +.013 [.006, .020] | +.053 [.044, .063] |

Against the ordinary blend the core does **not** learn more from later rows; it is ahead by the same .018 everywhere. In the exam it reads all rows at once: nothing is carried or revised, and "foreign errors" also exchanged the tools' forecasts on the rows. `adc0` is therefore a better PREDICTOR, provisionally, and not yet an investigator. Round 41 keeps its rule and is the last comparison of pooled forecasts; growth from 8 rows against the same rival is reported beside it. The word *investigator* waits for F110: errors on single later rows must change an executable choice, inside the linked handoff.

### Round 42: the linked handoff. Do operations grown on NEW problems let paid replies teach more? (F104, F107 to F111; rule written 10:15 UTC, before any judged stream of `gr39` is read; `handoff.py`)

**Limitation.** Round 39 can show that new problems make better words. It cannot show that an investigator with them LEARNS more from what it pays for. **Two explanations of a better end result.** (S) The better words foretell the replies better, so the right edit is found, or found sooner. (D) They only describe the computation better once it is deployed; the replies would have led to the same edit.
**Fork.** 64 judged streams, six groups of twins each (768 recipients). Donor of 1024 rows, columns not told, read once with the words after four problems. Only the tables that score the 24 replies differ (new, replay, rows, four, true). Word j descends from the same word everywhere. The number of the returned artifact's edit goes into ONE deployment bank (`four`, the common ancestor) and is fitted afresh on the true 32 rows. Twins share everything but the replies. The joint blind decision was trained on other groups of the 16 practice streams. A restart that erases the recipient's state and reads the same rows again makes the same choice (asserted), so nothing can be credited to a carried state. Purchases are fixed: no credit for choosing.
**Decisions** (streams as units, in 16 blocks of four, 95% lower bounds). *Better use of replies* (S): new over replay with own replies above zero, AND more so than with the twin's replies, AND new over the joint blind decision. *Replies are used at all:* own over crossed AND over the best blind action in hindsight. Beside it: the same after 4 to 20 replies; the same edits deployed with the new and with the true words (D); the room left for any reader of the replies (best action in hindsight on half of the questions).
**If (S) fails:** no credit for better use of replies; experience pays through the deployed description, and F110's reader of single errors is not trained here if the room is below .03.
**Seen before, practice streams only** (`hprac`, `hprac2`, blind arm of the old kind): new over replay +.0011 and +.0025 [-.0016, .0066]; own over crossed +.12; replies after the 16th worth +.006 [-.001, .013]; room .020 [.015, .025]. **My expectation:** (S) fails, (D) holds.
*What new experience costs:* 12 problems of 1024 labels more than replay; the same number of explain calls, updates and looks.

### Round 39, outcome (`gr39`, 64 judged streams of seed 101, read once at 10:38 UTC): NEW problems make better operations than equally long replay, and the lead grows with later rows

| New 16 over | 8 rows | 32 rows | 128 rows |
|---|---|---|---|
| Replay 16, deployed | 0 | **+.0072 [.0042, .0103]** | **+.087 [.073, .102]** |
| Replay 16, operations alone | +.002 | +.025 | +.085 |
| New rows of the old problems, deployed | 0 | +.0038 [.0018, .0058] | +.047 [.034, .060] |
| The state after four problems, deployed | 0 | +.0085 [.0052, .0118] | +.096 [.082, .111] |
| *Ordinary networks and plain columns, tempered* | 0 | +.035 [.026, .044] | +.403 [.372, .435] |
| *True operations over new 16* | 0 | +.012 [.008, .015] | +.143 [.121, .165] |

1. **New beats replay: YES.** Lead of the operations alone at 32 over that at 8: +.023 [.013, .033]; no harm at 8.
2. **Problems, not labels: YES** at both. New rows of old problems give about half (+.040 [.032, .049] over replay at 128); (N) and (L) both hold, (N) is the larger part. Replay itself gives +.009.
3. **The labels choose ONE binding better than held, crossed, drawn: NO at 32 rows.** The restart on 32 rows with a single binding is WORSE (1.385 against 1.171 held): it takes a wrong set of columns with confidence. At 128 rows it is right (+.574 [.534, .613]). The mixture is kept at 32; nothing is claimed for revision.
4. **Binding is the limit: YES.** Pairs given over found at 32 rows: +.113 [.101, .125]; right pairs lead in .18 (four) to .27 of the problems at 32 rows, in .87 and more at 128.
5. **The score is at fault: NO.** The second score is worse (-.148), both together too (-.073).
- *Foreign operations:* new over replay +.0002 at 32. What is learned is about THESE operations, not about operating in general.
- *Learning goes on:* 16 problems over 8: +.0033 at 32, +.039 [.027, .051] at 128. Half of the way from four problems to the true operations is still open.
- **By the rule:** the banks go to the linked handoff (round 42), and the curve is continued.
- **A fault of my lock, seen afterwards:** at 32 rows the operations ALONE (.896) are far better than what I deployed (.984), because one trust for all rows and all sets of plain columns was allowed only together. On the practice streams the same holds (.932 to .973 against .972 to .986), so practice would have chosen it had I offered it. No number above is changed; from the next fork on, "operations alone" is among the choices for every number of rows, to be judged on fresh streams.
- **The run ended with an error** after printing everything: a small function had overwritten the run's name, so nothing was stored. The log is kept (`log_gr39_judged_first.txt`). The fault is repaired (names only), the words are now stored before the exam, and the identical run is repeated; it must reproduce these numbers and serves for nothing else.
- *My prediction* was right on 1, 2, 4 and 5 and wrong on 3 (undecided at 32 was too kind to 2, which holds).

### Round 43: the needed operation is in no bank. Can a trained investigator invent it from paid replies? (rule written 11:06 UTC, before any training; `absent.py`, `inventor.py`, `invent.py`)

**Why here.** Wherever the needed operation was in the bank, listing the actions was enough: a better reader of the replies had at most .02 to gain (rounds 36, 42 on practice). A function that nobody has cannot be listed out. **Room, measured by ordinary means only** (`abs1`, 256 problems a kind; donor of 1024 rows, node, columns and the other operation told, the replaced operation unknown; loss of questions beyond the border under the donor's readout):

| 24 chance replies | waves (kind of the experience) | named (a kind it never contains) |
|---|---|---|
| Keep the old operation | 1.765 | 1.690 |
| No operations, own rows | 1.043 | 1.021 |
| Gaussian process on the unknown function | .679 | .678 |
| 65,536 listed operations of the experience | .644 | .642 |
| *The true operation* | *.402* | *.399* |

**Choosing the rows pays here for the first time** (`toyc`, 64 problems a kind, 256 open rows, listed operations choose, the process reads): rows whose label says most about the labels of the public QUESTIONS over chance rows +.074 [.041, .107] / +.044 [.017, .070] at 8 and +.033 [.007, .060] / +.051 [.026, .077] at 24 replies: 16 aimed labels do what about 24 chance ones do. Rows where the hypotheses merely disagree most are WORSE than chance (-.05), as in round 40: they lie where nobody asks.
**Limitation now.** Ordinary inference needs either thousands of listed functions or a general prior, and the listed ones run out (their best single one is still at .97). **Two explanations of what is left to the truth.** (P) Prior and search: a reader that has practised on many unknown operations gets more out of the same replies and asks better. (I) Information: 24 coarse labels hold no more than listing and the process already find.
**Mechanism.** One recurrent investigator (width 384, four shared blocks, 1 to 3 passes, 64 slots, 8 hypotheses). Each hypothesis is a function of two numbers with its own uncertainty, written down before the labels are bought. It buys lots of open rows by what their labels would say about the questions according to its OWN hypotheses, reads each reply together with the error of every hypothesis on that row, revises, and exports the new operation as a table that goes through `bank.Grafted` into a fresh refit. Practice: waves only, donors' readouts drawn afresh, nested prefixes from 0 to 48 labels, proper scores of unseen questions.
**Cheapest falsifier.** One training of about two hours. **Judged** on 512 fresh problems a kind, 16 blocks of 32, against the strongest ordinary whole: aimed rows chosen by 65,536 listed operations, read by the best of process, list and their mixture, everything locked on practice problems.
**Decisions** at 24 labels, 95% lower bounds.
1. *Inference:* on the rivals' rows the investigator over the strongest ordinary reading. 2. *Choice:* the same investigator on its own rows over chance rows. 3. *Whole:* its own rows and reading over the ordinary whole. Each for waves (unseen operations, practised kind) and for named (unseen kind) apart.
- If 3 holds on both kinds: this investigator goes into the linked fork (twins, crossed replies, permuted single errors, restart, fresh refit; F109 to F113) and its new operations into the bank of a later problem.
- If only on waves: the kind of practice is the limit; practice is widened once.
- If level (interval within .01) at less than a third of the operations counted: a gain in work, not in learning, and it is called that.
- If behind: practice is continued once if its curve still falls, else (I) and the ordinary tools stay.
**My expectation:** 2 holds; 1 and 3 about +.01 on waves, level or behind on named.

*Round 40, narrowed (11:45 UTC, R000066/F114).* In `probe.py` the SAME chosen rows searched, weighed and trained the final fit. So "choosing rows saves no labels" stands only for this whole; it does not show that asking tells the investigator nothing (with true operations the leading pair was right in .56 against .33 of the cases at 32 replies), nor that the refit is the cause of the loss at 128. Both readings stay open and are separated in the linked fork.

*Round 43, addition (11:45 UTC, before the investigator has met a judged problem; F114).* What a question teaches the DECISION and what its row does to the REFIT are kept apart.
- In round 43 itself nothing is refitted on the chosen rows: donor's readout, node and columns are fixed, only the function is inferred. Decision 2 (*own over chance*) is therefore about asking alone; the questions' inputs are public to every policy, their labels to none. Own rows lie near those questions; chance rows are the control with the same investigator, `theirs` the same rows for both readers.
- In the linked fork that follows (only if decision 3 holds): the same eight rows, the same unordered offers for all policies, two purchases of distinct rows, the second after the first replies; the returned change is frozen at 16 labels; it is then refitted once on its own 16 and once on the IDENTICAL 32 rows for every policy, both scored through `episode.deploy`. Controls: random order, disagreement of the listed operations, pooled, blind, restart; the first replies crossed for the second purchase only, then restored; both stages charged. Asking is credited only if it beats both controls at both refits with lower bounds above zero, is harmed by crossing and is restored exactly. If only the common refit gains, representative rows are kept aside for fitting and no label is called saved.
- Trials so far (no judged problem): the rivals lock their settings on 128 practice problems; they may aim from the first label or after four chance rows. Early practice of the investigator has some problems with sharp replies (share .5, zero after a third of the steps); no judged problem has them.

### Round 35, read 11:49 UTC (`sh35`, exam seed 9 opened once, `cores.py c35`): decision (c), weights used again do not earn their place in reading

Loss on 512 new problems (positive = shared better, 16 blocks):

| Rows | Shared (7.7 M) | Untied (15.3 M) | Flat (15.3 M) | Shared over untied | Shared over flat |
|---|---|---|---|---|---|
| 32 | .929 | .919 | .921 | -.010 [-.014, -.006] | -.007 [-.011, -.004] |
| 128 | .843 | .837 | .840 | -.006 [-.008, -.004] | -.003 [-.005, -.001] |

- **(a) no, (b) no.** The loss against both others is small, but three passes over two do nothing on new mechanisms (-.0003, -.0008) and eight passes harm (-.005, -.012); on known mechanisms three passes give +.003. The core does not reason longer to any use beyond what it practised.
- Beside the solved library the three are level within .002; all three alone are behind the library on new mechanisms (.90, .77).
- **What follows.** Longer practice of a reader takes the untied or flat core. No claim that shared recurrence helps reading; what is left of it rests on revising after observations (rounds 30 and 43), and there it needs its own untied and flat twins. One training each and differences under .02: a second seed would be needed before "recurrence is worse" is claimed; it is not claimed.
- My expectation in the rule was open; the literature's gain of looping does not show here.

### Round 42, outcome (`ho42`, 64 judged streams, 768 recipients, read once 11:56 UTC): paid replies are used, new words do not make better use of them

Deployed alike on the common words (`four`), fresh refit on the true 32 rows, positive = the first is better:

| Compared | Gain |
|---|---|
| Own replies over the twin's replies | **+.128 [.111, .146]** |
| Over keeping the old operation | +.125 [.107, .142] |
| Over the best blind action in hindsight | +.034 [.022, .045] |
| **New words over replayed words as scorers** | **-.0004 [-.0024, .0016]**; beyond crossed replies -.0006 [-.0027, .0015] |
| The right word told over the word chosen by the replies | -.002 [-.007, .004] |
| Best of all 97 actions in hindsight, all questions (ceiling) | +.027 [.023, .031] |

1. **Better use of replies (S): NO.** New, replayed, repeated and first words lead to edits of the same worth, after 24 replies and after 4, 8, 12, 16 and 20. New words foretell the replies better (surprise .010 [.006, .014] lower) and find the right word a little more often (+.018 [-.005, .041]); nothing of it reaches deployment.
2. **They describe the deployed computation better (D): YES, little.** Edits of new over replayed words deployed with the new words +.0023 [.0001, .0045], with the true operations +.0035 [.0006, .0063].
3. **Replies are used: YES** (first and third row). Later replies still teach: after the 8th +.050 [.044, .056], after the 16th +.009 [.005, .013].
4. **Room for a better reader of replies among fixed words:** the upper bound .0306 is a hair above the stop at .03, so by the letter it is not closed. The ceiling chooses with the answers in hand; being TOLD the right word gains nothing. I train no reader for this list; that is a choice of priority, not a refutation.
- **What it decides.** Among listed words neither better words nor a better reader help the replies. What is left is a function nobody has (round 43) and the binding of columns with few rows (round 39, decision 4).
- *My expectation* ((S) fails, (D) holds) was right.

*Round 43, repaired before its examination (12:01 UTC, R000067/F115; the investigator has met no judged problem, the first rivals' run `riv43` is kept as it is).* The rivals read clipped log probabilities on 65 points without normalising, the investigator 33 points, normalised, then floored: equal functions could get unequal scores. The list aimed at 96 questions, the investigator at all 256. Now:
1. **One decoder** for listed functions, process and investigator (`inventor.decode`): the same 33 points, valid classes only, every function normalised, then one percent of doubt spread evenly over the valid classes; mixtures are made of these. Equal point functions must tie within 1e-6 (tested before every run).
2. **One buyer's rule** (`inventor.worth`) with the same open rows and the same 256 public questions, both from the first label on. The list buys in two ways: in the investigator's lots (equal access) and one label at a time (stronger; kept as the harder rival).
3. **Decisions at 24 labels, each kind of operation apart, lower bounds above zero.** *Inference:* on the identical rows of the stronger list over the locked best of list, process and their mixture. *Asking:* own rows over chance rows, same investigator; the information rule is fixed code, what is learned is the belief it is applied to. *Whole:* over the list in equal lots AND over the list one label at a time. If the lead vanishes on common rows: no credit for inference. If only under equal access: the ordinary buyer stays.
4. **Scope.** Practice showed the investigator the true values of the simulator's functions (a third of its loss, and sharp replies early). The list and the process know the simulator too (its very distribution; width tuned on it). Without a twin that never saw true values any gain is one of simulator-supervised learning and is called that.
5. **Not yet deployment.** Everything here scores mixtures of functions under the donor's readout. Promotion needs the selected operation exported as one table through `Grafted` and a fresh refit in the linked fork, with blind, crossed and restored replies.

*Round 43, a ceiling before the examination (12:10 UTC, `ceiling.py`, practice problems only).* For the practised kind the experience's own distribution is the right prior, so an ever longer list approaches the best possible reading of given rows. A first look (16 problems): eight times the list wins +.012 [-.007, .031] at 24 labels. `cei1` measures it with 64 problems and up to 16.8 million functions. **What it decides:** the most that decision 1 (*inference* on the identical rows) can show on *waves*. If that is under .02, a level result there says "the ordinary reading is nearly complete", not "the investigator failed"; room is then left in asking, in kinds the list does not hold (*named*), and in work for the same quality, and the next practice goes where listing stops being possible: more than one unknown at a time (two operations, or operation, binding and units together).
*Bookkeeping:* `evm10` ended with code 0 and a complete record, but the queue looked for the record under the program's mode; its book entry is closed as failed with this reason, the name rule is corrected, and round 41's decision (`evd10`, same command) runs beside the queue after `adv31`.

*Round 39, recovered (12:19 UTC, R000066).* The identical repeat (1.49 hours of the card, charged) gives all 187 printed lines of the first reading to the last digit. `reread.py` recomputes 25 main contrasts from the stored raw losses with other code: largest difference 0.0. The first reading formed 11 blocks (ten of six streams, one of four); with 16 equal blocks no sign changes. Paired losses of every stream (five arms, two readings, three numbers of rows) are public in the record `v3_reread_rr39`. The verdict is that of the first reading; the repeat adds no evidence. The record of `growing.py` had no completion mark and was not published by hand; the program is corrected.

*Round 43, the rivals once more (12:45 UTC, before the investigator has met a judged problem).* A fault of mine that favoured the investigator: the list read with its 512 LIKELIEST functions only. After few labels thousands are about as likely and the likeliest are a lucky tail (seen in `cei1`: after 8 labels 16.8 million functions were WORSE than 65,536, -.042 [-.058, -.025]). Now the list may use the exact mixture over all 65,536 or its likeliest 512, each with its own trust for every number of labels, and buys by an unbiased draw or by the likeliest; all chosen on the 128 practice problems. Runs: `riv43` (first way), `eq43` (common decoder), **`eq43b` (this one) is the rival of the examination**; the two before stay as printed. `cei1` is replaced by `cei2` (unbiased draws).
Seen of the judged problems so far, ordinary side only (`eq43`): after 24 labels the list buying one at a time stands at .559 (*waves*) and .595 (*named*), chance rows at .631 and .666, the true operation at .412 and .417. Aimed rows: 24 labels do what 48 chance rows do (.568, .602). This is ordinary information gain about the public questions, no learning of mine.

### Round 44, prepared: more than one unknown at a time (written 12:45 UTC, `twofold.py`, nothing trained)

**Why.** With one unknown function and a known simulator a long list is close to the best possible reading; a trained reader can then only be level at less work. The question of a researcher is where listing cannot follow: several parts unknown at once, each label speaking about all of them.
**First measurement, ordinary means only:** both operations unknown, readout, columns and units known. A million random pairs, the list used in turns (one operation given the other, eight chains), two Gaussian processes at once. First look (32 problems, kept likeliest only, to be repeated with unbiased draws): after 24 labels .90 for all three, with the second operation told .69, true .48. **What it decides.** If the best ordinary inference stays more than .05 behind what one can reach with ten times its work, the investigator of round 43 is widened to several unknown parts (operations, binding, units) and judged against all of these at equal labels AND at equal work. If ordinary inference in turns closes the gap, amortised work is all that can be won, and that is what will be claimed.

*Round 42, addition (12:48 UTC, R000068/F116; stored losses of `ho42`, streams in 16 blocks).* Point 2 was too small: it changed the scorer, not the deployed words. With the DECISION held fixed, new words deployed in place of replayed ones give +.0135 [.0096, .0175] (decisions of the replayed scorer) and +.0160 [.0108, .0213] (of the new one); with the twin's replies only +.0035 and +.0033; the difference is +.0128 [.0091, .0165]. So: experience pays in the EXECUTION of a rightly chosen change, not in choosing it. In V8 decision and deployed words are crossed (binding numbers of new and replayed scorers, each deployed on both banks, donor and calibration frozen per deployment bank).

*Round 43, no information limit is claimed (12:48 UTC, R000069/F117).* `cei1` dropped all but 256 functions of every 65,536 and renormalised without the rest, on chance rows, with an approximate likelihood: it bounds nothing. (I had found the truncation myself at 12:45 and repaired the rivals; the reviewer's fixture: likeliest 256 give .1, the whole mixture .896844, my unbiased draw of 2,048 .897 on average.) `cei2` replaces the faulty number as a diagnostic and is the last of its kind; no more list lengths. **The sentence "room under .02 means the ordinary reading is nearly complete" is withdrawn.** A level result in round 43 cannot tell too little information from two inadequate readers and will be reported as *unresolved*. If the investigator beats the locked reference by more than .02 (lower bound), near-completeness of the ordinary reading is refuted directly.

*V8, a stronger simple rival (12:48 UTC, R000070/F118).* The generator always swaps in the donor's OTHER operation and binds to columns the donor does not use. A trained policy could just learn that. The rule "nine tenths of the swap mass on the other node's operation, likewise for foreign columns" is a rival beside the open list, on identical rows and on own lots, judged by loss after both refits. If the investigator is level with it, ordinary inference stays and the work goes on to the export of a missing operation.

### Round 41, outcome (12:57 UTC; `v3_everything_evd10`, exam seed 10, opened once; recomputed separately from the loss of every problem, same numbers)

**Both trainings pass the rule, so (T) is supported and (W) is not:** pooled with the core, everything ordinary forecasts better than without it, and better than with a core that was shown foreign errors.

| New mechanisms, 512 problems, 16 blocks | 8 rows | 32 rows | 128 rows |
|---|---|---|---|
| `adv30`: + core over everything ordinary | +.0010 [-.0001, .0022] | +.0037 [.0007, .0066] | +.0143 [.0095, .0191] |
| `adv31`: + core over everything ordinary | +.0013 [-.0007, .0034] | +.0051 [.0021, .0081] | +.0157 [.0112, .0202] |
| `adv30`: + core over + blamed core | +.0004 | +.0035 [.0008, .0063] | +.0136 [.0088, .0183] |
| `adv31`: + core over + blamed core | +.0009 | +.0039 [.0011, .0067] | +.0141 [.0098, .0184] |

**What it does not say.** (1) At 32 rows the gain is about .005 or less: by itself it would have been called too small. (2) It is carried by two of four mechanisms, in both trainings alike: at 128 rows *select* +.041, *waves* +.021, *order* -.003 and -.000, *twohop* +.000 and +.001. For *order* and *twohop* there is no gain. (3) The core ALONE is level with everything ordinary at 32 rows (+.0003, +.0013, both intervals across zero) and ahead by about .006 at 128. (4) Growth from 8 to 128 rows of the lead over the same rival (F110) is above zero for "+ core" (+.013 [.008, .018], +.014 [.009, .020]); to 32 rows it is not separated from zero on new mechanisms. (5) It is a forecast from all rows at once, with development mechanisms; nothing was asked for, revised or refitted.
**My expectation** (passes at 128 with half the lead, fails or below .005 at 32) was right about 32 rows and too low at 128 (.015 of .018 stays).
**Decision, by the rule:** the core is the reader for F92's forks and is offered to the linked episode as one tool among the others. No further round on pooled forecasts.

### Round 43, linked: does an operation inferred from paid replies survive as ONE table and a fresh refit? (rule written 13:06 UTC; `forge.py`, `forged.py`; judged seeds 47 and 57 untouched, practice 48, trials 8800)

**Change of condition, said openly.** The fork was announced "only if decision 3 of round 43 holds". R000070/F118 asks for the export of the missing operation also when the investigator is level. So it runs in any case, with the ordinary inference as a full arm; the investigator is credited only by point D below.
**Path.** `episode.research_episode` (public shop, labels sold one by one, forecast written before every purchase) -> one 65 x 65 table -> `bank.Grafted` -> `episode.deploy` (readout solved afresh from the donor's rows and the recipient's labelled rows). Two recipients per donor differ only in the missing operation. Node, order and which operation is missing are told to all; eight first rows say nothing about it.
**Frozen after 8 bought labels (16 in all, two purchases, as promised for F114) and after 24.** Each table is refitted on its own rows and on the same 32 common rows. 256 donors a kind, 16 blocks of 16 donors, 95% bounds, each kind apart; "holds" means at both refits.
- **A. Worth it:** the table over keeping the old operation, over no operation, and over another law fitted on the same rows.
- **B. Asking:** own rows over chance rows, over rows the own hypotheses disagree about, and over rows asked after the twin's replies but read with the own ones.
- **C. Replies used:** over the same rows with the twin's replies; restored to the last digit (asserted).
- **D. Investigator** over the ordinary whole in equal lots AND one label at a time.
**What follows.** D holds: the investigator is the inventor of the next round. D fails and A holds for the ordinary whole: ordinary inference invents, and the next question is what an invented operation is worth in LATER problems, where the investigator has no part unless it earns one elsewhere. A fails for both: one table loses what the mixture knew; look at the export before anything else.
**How a belief is written down** and whether the donor's rows go into the fit is locked on 64 practice donors for EVERY arm by itself: in the trials a way chosen on aimed rows made the control with chance rows worse than it is. Four ways: ONE table (mean; mean with unit spread; likeliest function) or a **bundle**: 16 operations drawn by the belief, each grafted into a graph of its own and refitted by itself, forecasts averaged evenly.
*Why the bundle (13:30 UTC, 32 practice donors, 24 bought labels, before any judged problem):* under the donor's readout the belief stood near .55, as one table after the refit at .68 to .71. One table is too sure of itself. Drawn operations, ordinary whole: 2 of them .690, 4 .608, 8 .583, 16 **.557** (one averaged table .684, the true operation .403); investigator at 5,500 of 8,000 steps: .743, .649, .612, **.592** (.756; .395). In the last trial every arm chose the bundle. It costs 16 refits where one table costs one; all arms pay the same. The fits use 512 of the donor's 1024 rows (with 1024 one averaged table was no better, .708), so that all arms are affordable.
**Not in it:** a separately trained blind policy ("blind" here is the same net choosing all rows before the first reply); the price of practice (about 2.2 hours of the card for `in43`) stands beside, not inside, the comparison.
**Expected:** A yes for both at 24, doubtful at 8; C yes; B over chance and disagreement yes, over crossed asking small; D no. A trial with 32 donors and a net at half its practice: true .36, ordinary .78, investigator .94, keep 1.00 on *waves*.

*The corrected diagnostic `cei2` (13:30 UTC, 64 practice problems, chance rows, unbiased draws; the last of its kind, F117).* 16.8 million listed functions over 65,536, each at its best trust: +.005 [-.001, .011] after 8 labels, +.029 [.014, .043] after 24, +.036 [.012, .059] after 48; over the process +.028, +.053, +.044. The best trust rises with the length of the list (.7 to 1.0 at 24): part of what looked like doubt about the likelihood was the list being too short. It bounds nothing from above; it shows that the ordinary reading with 65,536 functions leaves at least .03 on these rows. The rival of round 43 also mixes in the process; how much of the .029 that takes back was not measured.

*Round 43 linked, repaired before its judged donors (13:54 UTC, R000072/F120; seeds 47, 57 untouched).* A fault of mine: "same rows, foreign replies" was compared with the LIVE run. Live asking uses up random numbers for ranking, forced rows do not, so from the second lot on the forecasts differed even with equal labels. Now:
1. Chance is keyed by the number of labels bought; the draws behind a forecast come first. For the investigator and BOTH ordinary cadences the paid rows of the live run are forced with true, twin, once more true, and sham replies. True, restored and sham must equal the live run to the last digit in rows, forecasts, tables and artifact (asserted for every recipient); only the replies differ in "crossed on its rows".
2. One export rule and one setting for the donor's rows per arm and number of labels, the same for both fits; the replays take the rule of their live run. The episode hands over the export that is judged (before: the mean, whatever was judged), after 8 purchases by an episode that ends there.
3. **One table and bundle are read apart.** Points A to D are decided for either. If only the bundle holds, the credit is for a forecast, not for an operation.
4. A blind reader: the investigator's own forecast before any label. It was trained on that forecast too (first prefix of every practice episode), so it is a trained blind reader; on the practised kind the best one possible is the prior itself. No other network is trained for this.
5. Counted beside the results: 8 first labels, 24 bought, 24 common labels given by the host after the table is written, 1 or 16 refits, practice time of the net.
If the ordinary whole is level, it goes on to the later problems, not the net. If the net wins, the node is no longer told in the next round.

### Round 44, measured before anything was trained for it (13:55 UTC, `refined.py`, practice problems): what is missing is information, not a better reader

**A stronger ordinary reader.** The list's functions are improved on the bought rows: 40 numbers a function, elliptical slices in random blocks of waves, started from the list's own weights. It leaves the exact belief (simulator's prior times proof) unchanged. 64 problems, chance rows, loss after 8 / 24 / 48 labels: list of 65,536 .747 / .653 / .602; 16.8 million .741 / .624 / .565; **64 functions improved 200 times (4 seconds) .748 / .636 / .579; 128 functions, 1,600 moves .748 / .633 / .569**, level from 400 moves on, the same from either trust. For *named* .756 / .616 / .559.
**Two unknown operations** (128 problems): the same with pairs of functions gives 1.001 / .881 / .777 after 8 / 24 / 48 chance labels, first and second half of the moves alike; on 32 practice problems the process stood at .913 and drawn turns at .897 after 24; the true operations at about .48.
**What follows.** (1) Where the simulator is known, near-exact reading is cheap, and it lies only .02 to .03 under the ordinary tools used so far. A net trained on the same simulator can win work, hardly quality. I expected that listing would stop being enough with two unknowns: true for the list, false for ordinary inference. **No investigator is trained for two unknowns.** (2) This limit holds for chance rows and this likelihood; it says nothing about asking.
**Where the room is** (one unknown, 24 labels, practice): better reading .02; knowing the family of functions instead of a smooth prior .04; better questions .08; **knowing the operation from an earlier problem .22.**

### Round 45: is an operation that was inferred once worth keeping? (rule written 13:55 UTC; `kept.py`; trial of 16 streams, seed 9700; judged seeds 9800 and 9810 untouched)

**Limitation.** Every problem starts from nothing: what 24 labels taught about an unknown operation is thrown away. **Two explanations of what keeping could do.** (K) The same few operations come back; kept rows add up, and recognising them takes few labels. (M) Recognition fails with few labels, rows are written to the wrong idea, and memory misleads as often as it helps.
**Mechanism.** Ideas: rows of all problems they were used for and 128 functions improved on all of them. A new problem weighs every idea against a new one, buys rows by what their labels say about the public questions under that whole mixture, and writes back. No learned part, nobody says which operation it is or that it came back.
**Cheapest falsifier.** 64 streams of 12 problems, 3 operations a stream, 8 labels a problem, *waves* and *named*. Arms: alone, kept, told (which earlier problems had the same operation), one idea for everything, a neighbour's ideas, frozen after a third.
**Decision** (streams in 16 blocks, 95%, each kind apart). *Keeping pays:* kept over alone on returning operations above zero, over one idea and over the neighbour's too, no loss above .01 on first meetings. *It grows:* the lead is larger in the second half of the stream than in the first, and kept beats frozen. *What limits it:* told over kept is the price of recognising; true over told what more rows would still teach.
**If (K):** the ideas go through one table and bundle and a fresh refit, the investigator of round 41 is offered the ideas as tools, and the improver of the recursive experiment gets decisions with a delayed effect: how many labels to invest in which problem. **If (M):** recognition is the next problem.
**Expected:** +.04 to +.06 on returning operations, told .02 to .03 better; growing.

### Round 43, outcome (14:23 UTC; `ex43`: net `in43` at 8,000 steps, rivals `eq43b`, 512 problems a kind, opened once; recomputed from the public lines of every problem, same numbers): the trained investigator does not win

Gain in loss, positive = the first is better, 16 blocks, 24 labels:

| | waves | named |
|---|---|---|
| 1. *Inference:* net over the ordinary whole on identical rows | -.006 [-.009, -.003] | -.016 [-.021, -.012] |
| 2. *Asking:* net on its own rows over chance rows | **+.039 [.028, .049]** | **+.043 [.033, .053]** |
| 3. *Whole:* over the ordinary whole buying in equal lots | -.033 [-.043, -.024] | -.032 [-.044, -.019] |
| 3. *Whole:* over the ordinary whole buying one at a time | -.054 [-.064, -.044] | -.050 [-.060, -.040] |
| net pooled with the ordinary whole, over it alone | +.005 [.003, .007] | +.001 [-.001, .002] |
| replies used: own over the twin's | +.773 | +.732 |
| told how every hypothesis erred, over not told | +.030 [.027, .034] | +.017 [.014, .021] |
| errors of the right row, over errors of another row with the same label | +.004 [.002, .005] | +.002 [.001, .003] |
| 3 passes over 1 / over 2, 4, 6 | +.002 / .000 | +.001 / .000 |

**Decision, by the rule:** 1 and 3 fail on both kinds, "behind". Practice is *not* continued: over the last 2,000 steps the loss on own rows did not fall (.6495 to .6504), on chance rows by .004, and the lead of the rival is .03 to .05. The ordinary tools stay for one unknown operation. Asking works, but it is the fixed information rule applied to the net's belief, and the list's belief asks better: on the list's rows the same net is .048 better than on its own.
**Not "unresolved headroom" any more (F117).** Diagnosis after the exam on its opened problems, same rows (`op43`, the improving list of round 44): it beats the net by .007 [.003, .012], .017 [.011, .023], .016 [.009, .024] after 8, 24, 48 labels (*waves*) and the locked ordinary whole by -.003, .011 [.006, .016], .024 [.017, .031]. So the net was not at the limit of information; a cheaper method without practice was nearer to it. At 48 labels the net had led the locked rival (+.008 [.005, .012] on identical rows, not a registered point); that lead was the rival's weakness.
**My expectation** (asking holds; inference and whole +.01 on *waves*, level or behind on *named*) was too high.
**What I take from it.** A net practised on a simulator approximates the inference that the simulator already allows. It can earn something only where the ordinary side lacks what practice gives: a family of functions nobody can write down, or knowledge carried from problem to problem. Cost: 2.5 hours of the card.

### Packet V8 of the CPU worker, practice (14:55 UTC; `fork8.py`, my own ordinary reader, no learned part, first run, nothing tuned; the practice keys were opened by the scoring part only)

A donor's law with two known quantities; beyond a border one of them may be read from *any* other ordered pair of columns, or be computed by another word of a bank. 96 groups of 24 histories, 3 recipients each (nothing changed, rebound, other word), two lots of four labels out of 24 bought through `research_episode`, ONE change committed after them, a fresh learner on the bought 16 rows and on the common 32. Gain in loss, positive = the first is better, histories in 16 blocks:

| | bank the founder made | bank it replayed |
|---|---|---|
| committed change over keeping the donor's graph, own 16 rows | +.051 [.027, .075] | +.038 [.016, .060] |
| the same, common 32 rows | +.074 [.049, .099] | +.053 [.035, .071] |
| decided from own replies over the next recipient's, own 16 | +.107 [.076, .138] | +.076 [.050, .103] |
| the same, common 32 | +.160 [.121, .200] | +.117 [.087, .146] |
| *knowing* prior over the open one, common 32 | +.009 [-.003, .022] | +.005 [-.004, .015] |
| right change found: nothing / rebound / word | .99 / .23 / .39 | .94 / .21 / .30 |

The made bank over the replayed one, change carried out on the common 32 rows: +.060 [.004, .117]; the part of it that the change brings (gain over keeping): +.031 [.008, .054]. At own 16: +.037 [-.008, .081], not decided. **Practice, not a result:** the sealed packet decides, and the CPU worker's judge carries the changes out itself (F121). An ordinary reader gets all of this, so nothing here speaks for a learned investigator; what is under test is the founder's bank. The refit throws the donor's law away: the mixture before the refit has .51, the refitted graph .83 (own 16) and .73 (common 32).
**For the sealed packet the settings stay as they are:** two lots of four, 32 draws of the units, trust 1, both priors handed in, *open* first.

### Round 46: does an operation inferred earlier make a new COMPOSITION cheaper? (R000074/F122; rule written 15:03 UTC; `deeper.py room`; trial of 32 streams, seed 7300, practice)

**Limitation.** Round 45 can only show recall: the same operation comes back whole. Nothing here has yet shown that what was inferred becomes *material* for something new.
**Two explanations of a gain.** (A) The earlier operation f is material: with f known, only the unseen g of g(f(a,b),c) must be inferred. (B) Any flexible function helps, or the old rows help as rows. Told apart by a foreign history and by the raw rows inferred together with the new ones at equal work.
**Mechanism.** The belief that a history of paid labels left behind (128 functions) enters a new graph as an inner node; the outer one is inferred from the labels of the new problem.
**Cheapest falsifier: the room,** place of f told, chance rows, near-exact reader. If f *true* does not beat scratch by .03 after 16 labels, the line is dropped. If f true does and *kept* does not, the history is too short to know f: then the question is how many labels must be *invested* in f, and nothing is built before that number is known.
**Said before running:** a belief made from the old rows cannot know more than the old rows. Kept level with raw rows is expected; what memory may then claim is less work, not more information.
**From the trial (not counted):** f true +.06, +.12, +.16 over scratch after 8, 16, 32 labels; kept after a history of 32 labels +.03 at 16. **Expected for a history of 128 labels:** kept +.06 at 16 labels, +.08 at 32.
**If there is room:** through `kept.stream`, `research_episode` and one graph with three nodes, place of f and "f is not needed" unsaid, frozen at 8 + 8 labels, refits on those 16 and on the common 32, misleading f' included, histories of the CPU worker as the independent set.

### Round 45, outcome (15:21 UTC; `kp45`, 64 streams a kind, seeds 9800 and 9810, opened once): keeping pays on return, and costs on first meetings; the rule is NOT met in full

Gain in loss, positive = the first is better, streams in 16 blocks, 8 labels a problem:

| | waves | named |
|---|---|---|
| kept over alone, operation came back | **+.052 [.038, .067]** | **+.042 [.025, .058]** |
| kept over one idea / over a neighbour's ideas, came back | +.449 / +.122 [.103, .141] | +.379 / +.059 [.039, .079] |
| kept over alone, first meetings | **-.019 [-.033, -.005]** | **-.026 [-.041, -.011]** |
| lead in the second half over the first | +.020 [-.006, .045] | +.035 [.017, .054] |
| kept over frozen after a third | +.006 [-.005, .016] | +.013 [.005, .020] |
| told over kept (price of recognising) | +.039 [.025, .054] | +.035 [.025, .045] |
| kept over alone, all problems | +.035 [.023, .046] | +.025 [.012, .038] |

**By the rule:** *keeping pays* fails its last clause (first meetings lose .02 to .03, allowed was .01); the clauses on return hold on both kinds. *It grows* holds on *named*, not on *waves*. *What limits it:* recognising, .035 to .04.
**What this is (R000074/F122):** recall and accumulation of an operation that returns exactly. No transfer, no compounding, no learned part.
**Recognising, one repair tried on practice** (`tk1`, 32 streams): 16 competing histories instead of one decision a problem, three weights of the evidence: over kept -.007, +.004, +.002, none decided; first meetings stay as bad. The line of better recognition of exact returns is closed.
**Spending labels unevenly, practice** (`iv1`, 64 streams, told which problems belong together, 8 labels a problem on average): 14 at the first meeting and 6 later beats 8 each by +.022 [.017, .027], 20 and 4 by +.026 [.017, .036]. So a decision whose effect comes later has room; it is the first candidate for something an improver could learn.

### Round 46, the room (15:21 UTC; `rm16`, practice, 128 streams of *waves*, history of 16 problems with 8 labels each, f of the new composition told by place only)

After 16 labels of the new problem, loss: true .431, f true .718, **kept .749**, raw rows .751, scratch .816, a foreign history .910. Kept over scratch **+.067 [.044, .089]**, over the foreign one +.161 [.122, .199], over the raw rows +.002 [-.002, .005] (level, as said before running), f true over kept +.031 [.016, .045]. **The room is there** (rule: .03). It needs a long history: after 32 labels in all (trial) kept won +.03 only. The CPU worker finds the same in its own world with 1,024 rows (+.169 [.034, .304], F122).

### Packet V8, correction (15:21 UTC, R000075/F123)

In my table above, *over keeping, own 16 rows* compared a change fitted on the purchases of one prior with KEEP fitted on those of the other. Superseded by the second practice run (`SECOND_V8_practice`): KEEP on the very rows of the arm, changed and stable recipients apart, the first-eight changes with their crossed twins. The common-32 numbers are not touched by the fault.

### Packet V8, practice, second reading (15:59 UTC; `SECOND_V8_practice`, R000075/F123, R000076/F125; same settings; all changes, lots, crossed twins and forecasts identical to the first run to the last digit)

New bank over replayed bank, on the recipients in which something had changed, histories in 16 blocks:

| | own 16 | common 32 |
|---|---|---|
| whole (committed change carried out) | +.042 [.011, .072] | +.040 [.009, .071] |
| the donor's graph left as it is | +.013 [-.008, .034] | +.010 [-.004, .023] |
| gain of the change over that graph, more with the new bank | **+.029 [.010, .048]** | **+.030 [.007, .053]** |
| harm of crossed replies, more with the new bank | +.033 [.016, .051] | +.035 [.012, .058] |
| the same gain when the first eight offers are forced | +.031 [.013, .049] | +.036 [.015, .057] |

Where nothing had changed the lead is the bank in an unchanged graph (+.066 [.012, .120] at 32) and the change adds nothing (+.003 [-.002, .008]); changing something there costs .000 to .006.
So on *changed* recipients about three quarters of the lead comes with the change, not with the donor's old graph: the share of 57% "survives KEEP" of the review mixed both kinds. **Still open:** whether the change is *chosen* better or only *carried out* with a better word. That needs both decision banks in both execution banks, which the CPU worker's replay does. Practice only.

### Round 46, linked: material for a new composition, and left alone where it does not fit (rule written 16:12 UTC, before seeds 8700 and 8800 are drawn; `carried.py ca46 seed=8600 streams=160 tune=48`; trials 8400, 8500)

**What is tested.** History: 12 problems, 2 operations nobody has, 16 paid labels each, grouped by the reader itself. Then twins with one prefix (donor, rows, questions, place, outer operation): u = g(f(a,b),c), g new, f from the history (*shared*) or never met (*unseen*). Quantity, columns, order, and whether an old idea is inside are not said. 16 labels (8, 8) through `research_episode`; ONE explicit graph (and, apart from it, a bundle of 16) through `episode.deploy`, fresh readout from the own 16 rows and unchanged from 32 common ones.
**Two explanations.** (A) The old operation is material: gain on *shared* only, not with a foreign history, not when the twin's replies are heard. (B) A larger pool of functions helps anywhere: the same gain on *unseen* and with foreign ideas.
**Decision** (streams in 16 blocks, 95%, each kind of operation apart; *one graph* and *bundle* apart; both fits needed):
1. *Material:* on *shared*, memory over scratch, foreign, crossed, no reply and keep, all above zero.
2. *Harmless:* on *unseen*, the loss of memory against scratch has an upper bound below .01.
3. *Odds:* memory with equal odds over the frequency odds of round 45 on *unseen* above zero: then the harm of round 45 was the prior, and equal odds stay.
4. *Rejection by labels:* memory over the same two populations with halves fixed above zero on *unseen*, no loss on *shared*. Otherwise no adaptive rejection is claimed.
**Said before:** *rebuilt* (raw rows of the history) is expected level: what memory adds over raw rows is saved work, not information. The practice trial (96 streams, shared only, place unsaid): belief .778 against .806 from scratch, .808 foreign, .862 flat functions of three columns, bundle .819 / .800 against .852 / .830.
**Expected:** 1 holds for the bundle on *waves* (+.03) and is open for one graph and for *named* (+.015); 2 open (bound near .01); 3 holds; 4 fails: the belief that an old idea is inside hardly moves with 16 labels (.53 when it is, .48 when not, in trials).
**If 1 and 2 hold:** the next question is the cost to a fixed quality on new sources (F122), and how many labels to invest in an operation before it is material, which is the first decision an improver could learn. **If 1 fails:** recall credit only, this line ends.

### Round 46, second sample with locked evidence (R000077/F126; rule written 16:56 UTC, before any number of `ca46`'s judged part; `carried.py matched cb46 seed=8900 streams=160`, fresh streams)

**Counts, corrected for `ca46` too:** its fits have 24 (*own 16* and the eight free first rows) and 40 labels of the recipient (*common 32* and the same eight), 56 different labels in all; the donor's rows were chosen per arm on practice.
**Locked here.** The graph is written down by a copy of the policy after 8 purchases (16 labels), with chance of its own; the path goes on and the graph after 16 purchases is judged apart (memory, scratch, foreign, crossed). Fits: 16 labels (first 8, first purchase of 8), then 32 (both purchases and 8 common rows). Two locks, each the same for every arm: never the donor's rows (the review's), always 512 of them.
**Decision:** as round 46, clauses 1, 2, 4, for each lock by itself, both fits. **Said before:** without the donor's rows this test is weak: in the trial even the TRUE graph gained only .2 over keeping the old one (.5 with them), because 16 labels must then teach the whole law; an undecided outcome there says nothing against memory. After 8 purchases memory over scratch is expected at +.01, after 16 at +.02.
**For the CPU worker:** places and tables of every arm's single graph and all losses by problem are kept with the run.

### Round 47: learning from own labels what KIND of operation occurs (practice so far; `family.py`, `prior.py`)

**Limitation.** Nets practised on the simulator lose to ordinary inference, because the simulator is known to both (round 43). Keeping whole operations helps only where they come again (45) or stand inside the new one (46). Nothing so far gets better at NEW operations through its own experience.
**Room** (`fam1`, 256 problems a family, list readers): knowing the true family over the generic list +.057, +.091, +.047 after 24 labels (*plates, bends, gates*), +.058, +.132, +.050 after 48; a wrong family from -.09 to +.04.
**Mechanism.** An operation is D(e, x): 40 normal numbers and a net shared by all operations; without experience D is exactly the generic family, so the untrained reader is the near-exact ordinary one. The net learns from past problems' paid labels alone (Monte Carlo EM: particles move by slices under the present net, then the net is moved). No value of an operation, no family name, no question enters. A tenth of the past problems, never practised on, decides how long to learn.
**Two explanations of a gain.** (A) It learned the family: gain on new operations of this family, none on another, growing with experience. (B) It repaired the generic reader (scales, smoothness): the thin version (three sizes, ordinary empirical Bayes) or experience with a foreign family gains as much.
**First trial** (`toyf`, *bends*, 256 past problems of 24 labels): +.001 [-.003, .004], +.012 [.006, .018], +.003 [-.010, .016] after 8, 24, 48 labels; the thin version learned nothing (kept at zero).
**Next:** 1,024 and 4,096 past problems; then the rule and judged seeds.

### Round 43, linked: outcome (`lk43`, both kinds, 256 donors each, read once; 17:21 UTC)

Mean loss after 24 bought labels and a fresh refit on the arm's own rows (lower is better; common rows give the same order):

| arm | waves, bundle | named, bundle | named, table |
| --- | --- | --- | --- |
| trained investigator | .674 | .625 | .821 |
| ordinary, one label at a time | .616 | .577 | .723 |
| ordinary, equal lots | .637 | .597 | .753 |
| investigator without replies | .918 | .866 | .987 |
| old operation kept | 1.030 | .993 | .993 |
| true operation | .459 | .420 | .420 |

- **A, worth it: holds** for table and bundle, both kinds, after 8 and 24 labels, for both the investigator and the ordinary whole.
- **B, asking.** Bundle: the ordinary whole asks better than its controls everywhere; the investigator after 24 labels on both kinds, after 8 only on *named*. Table: both after 24 labels on *named*, the ordinary one also on *waves*, nobody after 8.
- **C, replies used: holds everywhere** (24 labels, bundle: +.48 to +.61 over the same rows with the twin's replies; +.24 over no reply).
- **D, investigator over the ordinary whole: fails everywhere.** Bundle, 24 labels, own fit: *waves* -.058 [-.067, -.049] against one at a time and -.037 [-.045, -.028] against equal lots; *named* -.048 [-.055, -.040] and -.028 [-.037, -.019]. On the ordinary buyer's own rows it still loses on both kinds: -.009 [-.015, -.003] and -.017 [-.022, -.011]. So most of the gap is asking, the rest reading.
- **Decision by the rule:** ordinary inference invents; the investigator `in43` earns no place as inventor. What the operation is worth in later problems was rounds 45 and 46.
- **Narrower (R000079/F128):** the difference to the ordinary whole mixes one label at a time against lots, 512 candidates against 8 x 16 draws, reading and export (one table, *named*, same rows: still -.053). Both buyers use `worth`, an information score: nobody learned what an observation is worth for the graph that is deployed. The live hand-over was a bundle of 16, the single table was scored apart; node and inputs were told.
- **Credit:** *SUPPORTED* that an operation inferred from paid replies survives a fresh refit, most of it only as a bundle of 16 (a forecast); one table keeps about half of the gain. *UNSUPPORTED* that a trained investigator does it better. One training of the net.

### Round 46, linked: outcome (`ca46`, 160 streams a kind, read once; 18:36 UTC)

Gain of memory in loss, bundle of 16, [95% over 16 blocks]; own fit / common fit (24 / 40 labels of the recipient, F126):

| memory over | waves, f from the history | named, f from the history |
| --- | --- | --- |
| scratch | +.025 [.013, .037] / +.024 [.012, .035] | +.039 [.021, .057] / +.038 [.021, .055] |
| another stream's ideas | +.027 [.017, .037] / +.024 [.016, .033] | +.026 [.007, .045] / +.024 [.008, .040] |
| the twin's replies | +.087 / +.090 | +.123 / +.123 |
| no reply; old graph kept | +.158 / +.169; +.165 / +.155 | +.202 / +.207; +.208 / +.182 |

1. **Material: holds for the bundle on both kinds.** For ONE graph it holds after the refit on common rows only (+.015 [.006, .025], +.027 [.014, .041] over scratch); on the own 16 rows one graph is no better than keeping the old one. By the rule (both fits) it **fails for one graph**: credit for a forecast, not for a handed-over operation.
2. **Harmless: by the letter on *waves* (bounds .00998 and .0080), not on *named* (.0118 and .0101);** so it does not hold. Never met: *waves* -.001 [-.010, .008] / -.001 [-.008, .007], *named* +.005 [-.012, .022] / +.006 [-.010, .021]; the bound asked for was .01. The means are at zero.
3. **Odds: holds.** Equal odds over frequency odds where the idea was never met: +.021, +.017, +.027, +.023, all above zero.
4. **Rejection by labels: fails** as expected: equal to halves fixed; the belief that an old idea is inside is .52 / .54 when it is, .49 / .46 when it is not.
**Raw rows** of the history re-read give the same (-.004 to +.001): memory saves work, not information. **Flat functions of three columns** are .086 / .091 worse than memory, .065 worse than scratch.
**Decision.** Recall inside a new composition is *SUPPORTED* as forecast, small; not as one graph. The limit is the outer operation, unknown with 16 labels (true graph .42). So the next question is a problem whose parts are ALL known: round 48.

### Round 48: labels to a fixed quality when a new problem is put together from known parts (rule after the practice trial, before seeds 9400 and 9500 are drawn; `parts.py`)

**Limitation.** One known part of two saves little. **Explanations:** (A) what costs labels is learning functions, so with both parts known a new composition is found from few labels; (B) what costs labels is finding out WHERE and WHICH (24 places x ideas), then known parts save little until many labels are in.
**First trial** (32 streams, practice seed 9900, old reader): belief after 8, 16, 32, 64 bought labels .738, .613, .551, .538 with memory, .804, .790, .798, .777 without. **Not used:** the reading without memory was too weak (at 64 labels the same reader with 16 times the work goes from .907 to .775 on chance rows).
**Reader for all arms, repaired before any judged problem:** labels let in by small steps (each problem at its own pace), moves along the slope of the proof, 256 chains: .769 to .790 at 64 chance labels for a sixth of the work, .928 at 16 (longest old one .932). A second trial with it fixes the donor's rows in the fit for every arm; then the rule follows here.

**Second trial, repaired reader** (`toyp3`, same 32 practice streams, *waves*; bought labels 8, 16, 32, 64):

| | belief | bundle, donor's rows in the fit | one graph, without them |
| --- | --- | --- | --- |
| without memory | .794 .767 .717 .629 | .835 .825 .751 .670 | 1.065 1.016 .979 .840 |
| memory | .709 .630 .562 .512 | .753 .671 .597 .543 | 1.041 .971 .828 .693 |
| memory, twin's replies | .833 .887 .948 1.12 | .890 .931 .953 .988 | 1.027 .998 .960 .926 |

Place and both ideas right in the one graph: 22, 41, 59, 75%. Belief that both parts are old, joined / never met: .31/.18, .48/.10, .59/.06, .70/.00: unlike round 46 the labels do tell whether memory fits.
**Rule (18:43 UTC, before seeds 9400, 9500; `parts.py pt48 seed=9300 streams=128 steps=100`).** Kinds apart; bundle (512 donor's rows in every arm's fit) and one graph (none) apart; 16 blocks, 95%.
- **P1, parts:** *joined*: memory over scratch, one part, foreign, crossed and keep, all above zero after 16, 32, 64 labels (one graph: 32, 64).
- **P2, price:** memory after 32 bought labels over scratch after 64, above zero: better with half of them (40 against 72 labels of the recipient). A quarter suffices if memory after 16 against scratch after 64 has its lower bound above -.02.
- **P3, harm:** *never met*: loss against scratch, each with its own rows, upper bound below .02 at every number of labels (.01 cannot be shown with 128 streams).
- **Cost told beside it:** 192 labels of history a stream, so 4 to 6 new problems until they are paid back; reading time of every arm.
**Given by me, not found:** that quantities are functions of two others, the 24 places, equal odds of the four populations, the readout law of the donor. Found from labels: the two operations, which problems share them, where and in which order they stand.
**What follows.** P1 and P2 for the bundle: known parts make new problems cheap; next level: the composition itself is kept as a word and used inside a deeper one, where the search grows and a learned proposer could earn a place (round 49). For one graph too: a graph worth handing over, the ground F128 asks for. P1 fails: (B) holds, work on finding places.

*Beside the outcome of round 46 (R000081/F130, 19:26 UTC):* on never-met parts the ONE graph written down after TRUE replies is worse than the one written after the twin's replies when both are fitted on the own 16 rows: -.059 [-.092, -.026] (*waves*), -.041 [-.065, -.016] (*named*); on the 32 common rows it is ahead by .013 and .006. Forecasts (bundle, belief) gain from true replies everywhere. So something in choosing or fitting ONE graph on the same few rows goes wrong. Two explanations: the rows are used twice (choice and fit), or 24 labels are too few for a new readout. The companion test with disjoint blocks follows after `cb46`.

### F128, first the ordinary answers (`as1`, practice, 64 streams of round 48, own rows by each rule, reader and purchases equal; 19:26 UTC)

Rules: *worth* (information about the questions' labels, used so far); *graph* (value of sample information for the ONE graph that would be written down: replies drawn from the belief, particles reweighed, best graph taken, 96 lots); *which* (information about place and ideas, same lots); *chance*.

| loss after 8, 16, 32, 64 | belief | one graph, donor's rows off |
| --- | --- | --- |
| worth | .820 .677 .611 .585 | 1.042 .919 .844 .780 |
| graph | .822 .693 .627 .584 | 1.061 .971 .898 .782 |
| which | .817 .685 .629 .589 | 1.096 .987 .913 .778 |
| chance | .826 .687 .607 .580 | 1.070 .944 .830 .738 |

**No rule beats chance** (worth over chance at 32: -.003 [-.020, .013] belief, -.014 [-.059, .031] one graph; at 64 one graph chance is ahead by .042 [.010, .074]). With 256 rows and known parts any 8 rows say about as much. A learned buyer is not trained here: the best ordinary rules have no lead that it could distil.

### Round 49: do parts get better by being used? (practice; `asks.py room1`, then `life.py`)

**Limitation.** Told ceilings on the same 64 streams (reader told that both parts are old; belief after 8, 16, 32, 64 labels): .794 .652 .652 .628; with the TRUE operations as its ideas .714 .587 .535 .522; with the place told .652 .631 .622 .609; both .538 .527 .527 .521. **From 16 labels on the limit is that the kept parts are not precise (+.07 to +.12), not the search for places** (+.14 at 8 labels, then +.02).
**Explanations.** (A) 96 labels a part are too few: further labels that reach a part through compositions sharpen it, later problems get cheaper with every problem lived. (B) The labels suffice and the sampler does not: reading the same rows again, longer, does as well. (C) Labels inside compositions say little about a part, because the other part is as uncertain: only plain practice helps.
**Mechanism** (`life.py`): one chain = one version of all parts of a life; the labels of every solved composition are read together with everything paid before, under the structure the reader itself believes in (only above one half).
**Falsifier:** *used* after 8 composed problems against *stored*, *reread*, *crossed* (twin's replies), *direct* (as many labels on the operations alone) and *exact*, at the same examination problems.

### F130: rule of the companion test, written 19:59 UTC before the run (`blocks.py fb1`, fresh streams, seed 10100, 160 a kind)

Two disjoint blocks A and B of 16 rows beyond the border, drawn by chance; the replies to one block (true, or the twin's) choose one graph, the readout is fitted on the 8 prefix rows and A, and once more on the prefix and B, donor's rows off; both directions averaged. D = loss after the twin's replies minus loss after true ones.
Practice (`toyb1`, 16 streams, *waves*, short reader): never met, with memory D same -.011 [-.059, .036], disjoint +.030 [-.004, .064]; without memory D same -.053 [-.088, -.019], disjoint +.024 [-.017, .064], difference +.077 [.041, .113]. This decides nothing.
1. **Reuse** is accepted if on never-met parts, for BOTH kinds, with memory: D(disjoint) - D(same) and D(disjoint) both have a lower bound above zero, and the restored run gives the same graph to the last digit. Without memory it is reported beside it.
2. If accepted: within the budget of 16 bought labels a part of them chooses and the others fit (8 and 8, prefix in both), retest on new streams against keep, scratch and blind at both fits; harm on never-met parts must stay below .01 (upper bound).
3. If not: no splitting; candidates are ranked by their loss after a refit on simulated labels (arm *simulated*, already in this run at the same draws and rows); it is taken up only if it beats *agreement* on both kinds at the same rows (lower bound above zero, met and never met together).
4. Costs: both blocks are charged to every number (32 labels). No credit for buying, none for a learned part.

### Round 47, outcome on practice (learning which KIND of operation occurs from own paid labels; written 20:22 UTC)

Loss after 8, 24, 48 labels, 4,096 past problems of 24 labels each, my three families:

| | bends | plates |
| --- | --- | --- |
| trained investigator going on to practise (`tune`) | .742 .637 .585 | .726 .625 .588 |
| the same before | +.015 +.018 +.010 worse | +.026 +.023 +.006 worse |
| near-exact reader, generic | .755 .646 .576 | .741 .624 .568 |
| near-exact reader, three learned sizes: gain | +.001 +.008 .000 | +.026 to +.032, +.020, +.012, there from 16 problems |
| mean and full covariance learned (`span`) | .770 .662 .600 | .744 .633 .574 |

The net does learn from its past, but it is ahead of the ordinary reader only on *bends* after 8 and 24 labels and behind it after 48; on *plates* three numbers do as much from 16 problems. **No credit for a trained investigator.**
On kinds DRAWN as the CPU worker draws them (`kinds.py`, my own version, practice kinds 1.0 to 1.3, 1,024 past problems, `ks1`) the ordinary rival is strong and the near-exact generic reader is not:

| after 0, 8, 24, 48 labels, mean of four kinds | |
| --- | --- |
| smooth field, no experience | .857 .788 .711 .658 |
| near-exact, generic | - .782 .726 .699 |
| full covariance from the kind's past | .805 .724 .658 .615 |
| full covariance from the past of mixed kinds | .837 .769 .697 .647 |

So experience with ONE kind is worth .064 after 8 labels and .043 after 48; mixed experience .019 and .011. The net has to beat *full covariance* there, not the generic reader. Next: `tune` on the same four kinds, then `KINDS1` once with frozen settings.

### Round 49: rule of the judged run `lf49` (written 21:05 UTC, before it starts and before the practice run `li1` has ended)

`life.py`, 4 parts of 32 lives a kind (*waves*: seeds 20000, 40000, 60000, 80000; *named*: 120000, 140000, 160000, 180000), 8 composed problems a life with 32 labels each, examined at age 0 and 8, 30 rounds of moves a reading, reader steps 30. No loss is printed before all parts of a kind are in; one table (`life.py join`), 128 lives in 16 blocks, kinds read apart.
Practice so far (`li1`, 32 lives, age 4): distance of the kept parts from the true operations .35 at birth, .252 after four composed problems, .344 reread, .493 with the twin's replies, .285 after as many labels of plain, rightly attributed practice; belief after 8, 16, 32 labels .735 .556 .470 against .759 .610 .523 at birth and .681 .484 .429 with the exact parts.
1. **Parts improve by use** (F131): at the FIRST counts, one graph frozen after 16 labels, donor's rows off, fitted at 16 and unchanged at 32: age 8 over *reread* and over *swapped*, lower bounds above zero at both fits. Otherwise no credit for deployment; the same four bounds for the belief give forecast credit only.
2. The learning step repeated from the same state gives the same parts to the last digit (asserted in every part).
3. **No harm:** never-met compositions, one graph at 16 and 32: used less stored has an upper bound below .01; forgetting: distance of the parts used under stored has a lower bound above zero.
4. **Retrieval apart:** what later counts add to updated parts, and later counts add to reread ones, is credited to retrieval only.
5. **Price:** used against *direct*: if used is not worse by more than .01 (belief, 16 and 32), composed problems teach their parts as well as plain practice with the same number of labels, which nobody has to pay for apart. Told with it: gates missed, wrong structures taken in, moves, seconds.
6. If 1 fails for the graph and holds for the belief: next the export, not the memory. If 1 fails for both: parts stay as they are after the history, and the cheaper control is kept.

### Round 46, second sample: outcome (`cb46`, 160 fresh streams a kind, read once; 21:42 UTC)

Memory over its rivals, mean [95%] over 16 blocks; "donor" = 512 of the donor's rows in every fit.

| parts met before | over scratch | over foreign | over crossed |
| --- | --- | --- | --- |
| *waves*, graph after 8 purchases, bundle, 16 labels / with donor | -.003 / +.002 [-.005, .008] | -.001 / +.003 | +.006 / +.009, zero inside |
| *named*, the same | +.004 / +.010 [.003, .018] | +.004 / +.004, zero inside | +.012 / +.030, above zero |
| *waves*, graph after 16 purchases, bundle, 32 labels / with donor | +.013 [.005, .022] / +.021 [.006, .036] | +.017 / +.034, above zero | +.039 / +.078, above zero |
| *named*, the same | +.014 [.007, .022] / +.030 [.014, .047] | +.011 / +.022, above zero | +.043 / +.090, above zero |
| ONE graph after 16 purchases, no donor's rows: waves, named | +.004 [-.009, .018], +.014 [-.001, .030] | +.014, +.011, zero inside | -.017, +.004, zero inside |
| ONE graph after 16 purchases, with donor: waves, named | +.056 [.001, .112], +.095 [.032, .157] | +.072 [.030, .114], +.050 [-.008, .107] | +.015, zero inside, +.055 [.012, .099] |

1. *Material.* **Not after 8 purchases** (as said before the run). **After 16 purchases it repeats `ca46` for the bundle, on both kinds, under both locks, over scratch, foreign and crossed.** For ONE graph it is not shown: without the donor's rows zero is inside everywhere; with them it is above scratch on both kinds, but not above foreign and crossed on both.
2. *Harmless:* **fails on waves.** Never-met parts, bundle after 16 purchases: -.006 [-.011, -.002] and with donor -.026 [-.039, -.013]; *named* -.000 [-.004, .004], -.001 [-.011, .008]. Memory costs something where nothing fits. This was open in `ca46` (means at zero) and is now shown.
4. *Rejection by labels:* halves fixed against the labels' say on never-met parts +.003 and +.004, zero inside: not claimed.
**Why ONE graph shows nothing without the donor's rows:** even the TRUE graph fitted on 16 or 32 labels has .93 and .80 on *waves* (.87, .74 on *named*) against .46 and .44 with the donor's rows; keeping the old graph has 1.09 and 1.03. The room of the whole test is .16 to .25 there. That is scarcity of the FIT, whatever chose the graph; whether reuse of the same rows adds to it is what `fb1` (F130) reads.
**Taken from it:** the export should be a bundle, and it should keep the donor's rows where the law is the same; the next gain must come from better parts (round 49), not from a cleverer choice among the same particles.

### F132, practice: kinds in one unmarked stream are not found from 24 labels a problem (`so1`, `so2`; 8 kinds of 512 problems, shuffled)

Loss of new operations after 0, 8, 16, 32 labels: generic .918 .830 .779 .719; one pooled covariance .902 .807 .761 .702; twelve sorted kinds, routing inferred .901 .806 .759 .702 (from chance), the same from problems that explain each other; routing of another problem or none: the same to .002; told the kind .881 .766 .725 .682.
Pairs put together as in truth: .15 and .13 (1 = all). **Only the supplied kind wins**, +.039 [.003, .075] after 8 labels; the pooled covariance keeps what can be had (+.022 [.001, .044] over generic) and does no shown harm on absent kinds. Two tries at the same proxy; before the line is dropped one diagnosis runs (`so3`): kinds learned with the host's marks, only the routing left to the labels. If that does not win either, few labels cannot say the kind and the claim is dropped for good.
Diagnosis `so3` (kinds learned with the host's marks, only the routing of a new problem left to its labels): right routing .33, .43, .46 after 8, 16, 24 labels (chance .125); over pooled +.011 [-.002, .023], +.013 [-.004, .029], +.010 [-.009, .029] after 8, 16, 32 labels. Zero is inside everywhere. **Dropped for good:** few labels of one problem do not say its kind; the pooled covariance is kept as the cheaper answer.

### Round 48: outcome (`pt48`, 128 fresh streams a kind, seeds 9300 to 9500, read once; 22:08 UTC)

Mean loss after 8, 16, 32, 64 bought labels, new problem put together from two known parts; the bundle's fit has 512 donor's rows in every arm, the one graph's fit has none.

| | *waves*, bundle | *named*, bundle | *waves*, one graph | *named*, one graph |
| --- | --- | --- | --- | --- |
| without memory | .934 .883 .811 .734 | .947 .880 .811 .724 | 1.110 1.045 .996 .888 | 1.122 1.086 1.022 .892 |
| one part known | .936 .840 .740 .652 | .912 .819 .740 .664 | 1.107 1.007 .930 .806 | 1.106 1.022 .938 .830 |
| both parts known | .860 .705 .626 .581 | .825 .724 .672 .642 | 1.061 .928 .847 .740 | 1.071 .965 .894 .807 |
| another history's parts | .946 .880 .844 .807 | .930 .862 .786 .803 | 1.105 1.053 1.026 .926 | 1.123 1.065 .997 .938 |
| the twin's replies | 1.009 1.072 1.090 1.111 | .982 1.002 1.033 1.073 | 1.066 1.033 1.011 .990 | 1.083 1.064 1.046 1.012 |

1. **P1, parts: holds on both kinds, for the bundle and for one graph.** Memory over scratch after 16, 32, 64 labels, bundle: +.177 [.134, .221], +.185 [.160, .210], +.154 [.127, .181] (*waves*); +.156 [.121, .190], +.139 [.111, .167], +.082 [.057, .106] (*named*). One graph after 32, 64: +.149 [.104, .193], +.148 [.115, .182]; +.128 [.090, .166], +.085 [.069, .101]. Over one part, foreign, crossed and keep the lower bound is above zero at all these places too (smallest: bundle over one part, *named*, 64 labels, +.022 [.004, .040]).
2. **P2, price: half the labels for the bundle, but ONLY with 512 of the donor's rows in the final fit (corrected 23:03 UTC, R000085/F134).** Without them the same comparison is -.016 [-.037, .005] (*waves*) and -.050 [-.071, -.029] (*named*): 32 labels with memory do NOT beat 64 without, because the fresh readout itself lacks labels (at 64 labels even the true graph gains .12 over 32). What stays without the donor's rows is the gain at EQUAL labels, bundle: +.063, +.083, +.086 (*waves*), +.062, +.057, +.044 (*named*) after 16, 32, 64, all lower bounds above .03. With the donor's rows: memory after 32 over scratch after 64: +.108 [.080, .137], +.052 [.029, .076]. One graph: *waves* +.042 [.004, .080]; *named* -.002 [-.034, .030], not shown. *A quarter* (memory after 16 against scratch after 64, lower bound above -.02): *waves*, bundle, yes (+.029 [-.011, .069]); *named*, bundle, just not (.000 [-.025, .026]); one graph no.
3. **P3, harm: FAILS everywhere the rule asks for it.** Never-met parts, upper bound of the loss against scratch over the four numbers of labels: bundle .057 (*waves*) and .046 (*named*), one graph .067 and .038; asked: .02. On *waves* the harm is shown, not only not excluded: -.036 [-.057, -.015] after 16, -.027 [-.048, -.006] after 32 labels, bundle; it is gone after 64 in the mean (-.013).
4. **Cost beside it:** 192 labels of history a stream, 8 first labels and 1,024 donor's rows in every belief; at 32 labels saved a problem the history is paid back after six new problems from its parts.
**Given by me:** that quantities are functions of two others, the 24 places, equal odds of the four populations, the readout law. The reader is ordinary inference: no trained part, no credit for a learned investigator, for invention or for recursion.
**Not claimed:** a general saving of labels; it is a saving in the search for the graph, and it pays in full only where the readout can be fitted on something else.
**What follows:** the gain is large where both parts are known and the price is a false hope early: after 8 labels the belief that both parts are old is .20 for parts never met. Harm sits where labels are few. Next lever: parts that are sharper reject faster (round 49 reads never-met compositions too); equal odds of the four populations were given and may be learned from the stream's own past.

### Round 49, *waves* half: outcome (`lf49_waves`, 128 fresh lives in four parts, read once when all four were joined; 05:10 UTC 2026-12-30)

Labels here are BOUGHT ones (add the 8 of the prefix). Loss after 8, 16, 32 bought labels; "one" = one graph with its own readout, no donor's rows; "belief" = the forecast before any export.

| Parts | belief | one graph | distance of the parts |
| --- | --- | --- | --- |
| as the history left them | .863 .720 .632 | 1.103 .986 .873 | .381 |
| **after use in 8 composed problems** | .828 .658 .569 | 1.079 .970 .836 | **.259** |
| after as many plain, rightly attributed labels | .840 .667 .598 | 1.086 .970 .847 | .298 |
| read again without new replies | .862 .718 .633 | 1.109 .988 .869 | .381 |
| with the twin's replies | .912 .853 .773 | 1.141 1.082 1.004 | .578 |
| exact parts (ceiling) | .781 .600 .550 | 1.054 .949 .819 | 0 |

By the rule written 21:05 UTC on 12-29:
1. **Deployed graph: not credited, narrowly.** Graph frozen after 16, first counts, over *reread*: +.018 [-.002, .037] fitted at 16, +.033 [.014, .053] fitted at 32; over *swapped* +.112 [.084, .140], +.126 [.099, .153]. Three of four lower bounds hold, the rule asks for four. **Forecast credit: yes**, all four bounds: over *reread* +.060 [.044, .076], +.064 [.051, .076]; over *swapped* +.194, +.204, both far above zero.
3. **No harm shown, no forgetting:** never-met compositions, graph frozen after 16: used less stored -.014 [-.031, .002] and -.012 [-.019, -.004] (upper bounds below .01); distance of the parts under stored .121 [.104, .137].
4. Later counts add .008 [.004, .012] to the belief at 16 and nothing at 32: retrieval is a small part of it.
5. **Price:** composed problems teach their parts at least as well as the same number of plain labels: belief +.009 [-.007, .025] and +.028 [.016, .041] in favour of use.
**Reading:** the largest effect of *experience by working* so far: about half of the way from the first reading of a part to the exact operation is made up by eight ordinary uses. A repetition without new replies moves nothing (distance .381 to .381), so it is not the moves alone; equal numbers of moves are F133's control (`credit.py`), run only if the *named* half would change the decision. It is ordinary inference with a memory: no trained part, no recursion.
**Open:** the *named* half (four parts, running). Only both together answer the rule.

### Round 49, practice life: outcome (`li1`, 32 lives, 8 problems, *waves*; not a claim, the rule above stands for `lf49`)

Distance of the kept parts from the true operations, before and after 8 problems: .346 (stored); used .199, plain direct practice of the parts .251, reread .346, twin's replies .590. Belief after 8, 16, 32 labels of a new problem at age 8: used .717 .536 .447, stored .759 .610 .523, direct .744 .561 .482, exact parts .681 .484 .429. Bundle, used over reread: +.001, +.071 [.027, .115], +.076 [.036, .117]; one graph frozen after 16: +.019, +.059 [.008, .110], +.077 [.024, .130]. Never-met parts: no shown harm (belief +.001, +.011, +.016).
In practice use of the parts in compositions sharpens them more than as many labels of the bare parts. Whether the replies did it or the extra moves while reading them is F133's question: `reread` had fewer stages. `credit.py` (equal stages and moves, chance keyed by the life) is written for it; its first check, other neighbours in the batch, gives identical graphs and forecasts to the last digit.

### Round 51: a kind held as a way of MAKING operations (written 22:23 UTC, before any number for new operations; `maker.py`, `family.py make`)

Idea and first trial are the CPU worker's (`DESIGN_MAKER.md`, 22:08 UTC); training rule and reader here are mine. So far only one training curve was seen: held-out past problems of one practice kind, covariance .717, maker .625 after 1,500 steps.
**Limitation.** All my readers hold a kind as a spread around a mean (rounds 47, 50, F132). The CPU worker measured the ceiling: the covariance of 3,000 TRUE operations .526 .422 .368 after 8, 24, 48 labels, the exact kind .386 .261 .223. More data, routing or search cannot cross that gap; another form can.
**Two explanations.** (A) *Form:* what operations of a kind share is how they are made; a net from a short code to an operation learns that from labels alone. Then the own maker is under the covariance at every number of labels, more so with more past, and the maker of a mixed or foreign past is not. (B) *Only a richer smoother:* any net trained on operations beats a covariance fitted on three length scales. Then the maker of a mixed past of equal size does as well as the own one.
**Mechanism.** u(x) = net(x; z), eight normal numbers z turn gains and thresholds of three sine layers, either sign. The probability of all 24 labels of a past problem together is raised: 2,048 codes are heard without a gradient, 32 drawn by what the labels say of them carry it (Fisher). A new operation: 16,384 codes, a ladder, elliptical slices on the code.
**Falsifier (practice, four kinds, 1,024 past problems of 24 labels, same questions):** own maker not under own covariance after 8 labels. **Decisions:** (A) holds: KINDS1 (24 secret kinds of the CPU worker) is answered once with own and mixed maker beside own and mixed covariance; the maker replaces the covariance in round 50 (inside new compositions); next level: a maker of kinds, learned over many kinds, that needs fewer past problems for a new one, the first place where LEARNING ITSELF can be learned here. (B) holds: one pooled maker replaces the smooth field everywhere and no credit for kinds. Neither: training adequacy first (loss still falling), then the line ends.

### F130: outcome (`fb1`, 160 fresh streams a kind, read once; 23:05 UTC)

D = loss after the twin's replies minus loss after true ones, one graph chosen on 16 labels, donor's rows off.

| never-met parts, with memory | *waves* | *named* |
| --- | --- | --- |
| fitted on the SAME 16 labels, D | -.070 [-.097, -.044] | -.047 [-.066, -.027] |
| fitted on 16 OTHER labels, D | +.018 [.009, .026] | +.013 [.003, .023] |
| difference | **+.088 [.064, .112]** | **+.060 [.041, .079]** |
| without memory, difference | +.079 [.058, .099] | +.056 [.034, .077] |
| parts met before, difference | +.062 [.044, .080] | +.042 [.026, .059] |

1. **The overlap effect is shown on both kinds; clause 1 is NOT fully met (corrected after R000086/F135).** Its restoration check ran only in the first batch, in one direction and on the inner table alone; a change of the outer table or the places would have passed. Both lower bounds are above zero, so it stands as a diagnostic, not as credit for selection. The CPU worker's judge finds the same on its own twins (NESTED1: +.078 [.059, .097], 24 of 24 histories). A graph chosen by 16 labels and fitted on the same ones is worse than the donor's old graph (never met -.050 and -.041 under *keep*); fitted on others it beats it (+.036, +.022).
2. *Ranking by a refit on simulated labels* beats agreement at the same rows after true replies (*waves* +.020 [.002, .039] met, +.033 [.011, .055] never met; *named* +.012 [-.006, .029] met, +.027 [.010, .044] never met) but still loses to *keep* on never-met parts: it softens the damage, it does not lift it.
3. What a graph's structure says is worth little here even when it is not spoiled: +.013 to +.026 of a room of about .20 to the true graph. 32 labels are charged to every number.
**What follows.** Clause 2 (8 choose, 8 fit) and the reviewer's rival (the same 16 labels, candidates ranked after their real refit, F134) are compared on the same candidates in the next integrated test, `abstract.py`; nothing is adopted before that.

**Round 51, practice outcome** (`mk1`, `mk2`; kinds 1.0 to 1.3, 128 new operations each, 1,024 past problems of 24 labels; 23:24 UTC). Mean loss after 0, 8, 24, 48 labels:

| what the past gave | 0 | 8 | 24 | 48 |
| --- | --- | --- | --- | --- |
| nothing, smooth field | .858 | .791 | .713 | .659 |
| covariance, own kind | .805 | .725 | .659 | .616 |
| **maker, own kind** | **.789** | **.683** | **.613** | **.582** |
| covariance / maker, mixed kinds | .838 / .839 | .772 / .775 | .698 / .731 | .647 / .703 |
| covariance / maker, a foreign kind | .854 / .878 | .825 / .917 | .756 / .871 | .704 / .829 |
| the kind known (65,536 of its operations) | .786 | .666 | .562 | .516 |

1. **(A) form, not capacity:** the own maker is under the own covariance on 4 of 4 kinds after 8 and 24 labels, on 3 of 4 after 48 (kind 1.2: .640 against .637); the maker of a mixed past of the same size is no better than its covariance after 8 labels and worse after 24 and 48. After 8 labels .017 are missing to somebody who knows the kind.
2. **It is surer than it should be where it cannot make the operation:** gap to the known kind .017, .051, .066 with more labels, and a foreign maker does far more harm than a foreign covariance (.917 against .825 after 8). Two remedies run on the same kinds: an unknown roughness of every operation (the CPU worker's, `mk3`) and beside it a small free field of 32 numbers (`mk4`).
3. My first ceiling was wrong (the likeliest 1,024 of the list, labels trusted by .85: .724 where the maker had .677). Replaced by `known`: all 65,536 weighed by the labels, drawn by weight. Numbers of "the kind known" in rounds before this one after 8 labels are too high by .01 to .05.
**Next:** the better of the two remedies is frozen and answers KINDS1 (24 kinds) and MAKERS1 (16 kinds, registered by the CPU worker before drawing), own and mixed, once.

**Round 51, the remedies and what is frozen** (`mk3`, `mk4`, `mk5`; the same four kinds; 00:56 UTC 2026-12-30). Mean loss after 8, 24, 48 labels: plain maker .683 .613 .582; with an unknown roughness .685 .614 .580; with roughness and a small free field of 32 numbers .686 .614 .579.

| kind | plain | roughness | roughness + free field |
| --- | --- | --- | --- |
| 1.0 | .680 .593 .562 | .672 .592 .557 | **.669 .582 .550** |
| 1.1 | .677 .592 .561 | .679 .594 .564 | **.678 .586 .546** |
| 1.2 | .688 .650 .640 | **.688 .646 .622** | .689 .653 .624 |
| 1.3 | **.686 .618 .564** | .702 .622 .576 | .708 .636 .595 |

1. **Neither remedy helps on average** (all within .003); both repair the kind where the plain maker was too sure (1.2 after 48 labels: .640 to .623) and pay for it on 1.3. The choice between them is a tie; the free field is taken because it can learn from labels where the form is wrong.
2. Three starts averaged by evidence (kind 1.0): .670 .589 .547 against .676 .599 .558 for one of them; not worth three trainings. `mk5` was stopped after this kind.
3. **Frozen for KINDS1 and MAKERS1, before either is read:** code 8, width 96, three layers, free field 32, 2,000 steps of 64 problems, 2,048 codes heard, 32 drawn, start 0, the state with the best held-out past problems; rival: covariance of 192 waves. Own and mixed past; every problem by itself; no twin, no `crossed_y`.
4. **Expectation, in writing:** own maker over own covariance +.03 to +.05 after 8 labels, +.02 to +.04 after 48, on at least 18 of 24 and 12 of 16 kinds; mixed maker not better than mixed covariance. If the own maker does not win with a lower bound above zero on both packets, the covariance stays the memory of kinds inside compositions.

*Round 51, judged on the CPU worker's sealed packet MAKERS1 (settings frozen 00:58 UTC, answered once, judged by the CPU worker 05:11 UTC 2026-12-30, `RESULT_makers1_gpu.json` there):* loss at 8, 24, 48 labels on 16 kinds nobody here has seen: **own maker .454 .359 .321**, own covariance .609 .515 .462, mixed maker .707 .624 .583, mixed covariance .712 .607 .537. Own maker over own covariance **+.155 [.120, .191], +.157 [.125, .188], +.141 [.107, .175], 16 of 16 kinds**. I had written +.03 to +.05 and +.02 to +.04: far too low, my practice kinds are wider than these. Mixed maker over mixed covariance: none, as written.
The CPU worker's own maker (another program and training rule) is level with it (-.004, +.005, +.013). **SUPPORTED for supplied kinds with places and readouts told, and replicated.** Not shown: whole problems, unmarked streams, fewer labels in all. The exact kind has .401 .278 .246.

## Round 52: can learning a kind be learned? (written 01:27 UTC 2026-12-30, before any reading of a life of many kinds)

**Limitation.** A maker needs a kind: about 1,024 past problems of 24 labels each before a new operation of that kind is cheap. A learner that meets many kinds should need fewer for the next one. If it does, experience improves *learning*, not only answers, and that is the first thing recursion can stand on.
**Two explanations of any gain.** (L) The life has taught what kinds have in common, so a new kind is found from few problems; then the gain grows with the *number* of kinds lived with at equal problems, labels and work. (C) A bigger, better trained net is a better start for anything; then a life of few kinds with the same number of problems does as well.
**Mechanism** (`kindmaker.py`): one net for all kinds, u(x) = net(x; code of the operation, code of the kind), learned by the probability of all labels of a problem together. A new kind is a new code of 16 numbers (*code*), eight weighed guesses of it (*eight guesses*), or code and net moved together (*tuned*).
**Cheapest falsifier, practice:** `life512` (512 kinds, 64 problems each) on eight new kinds (salt 3) after 8, 32, 128 past problems, against a covariance started at the stream's own and learned on the same problems, and against a maker from nothing after 128. No gain over that covariance after 32 problems: the idea is dropped.
**If it holds:** four lives with 32,768 problems each, of 8, 32, 128 and 512 kinds, the same net and steps, then new kinds nobody has met (the CPU worker's sealed LIFE1). (L) predicts a rising curve, (C) a flat one.
**Said beforehand:** which past problems belong to one kind is told; places and readouts are known. It is a test of learning to learn, not of the whole investigator.

*Round 52, outcome (`nw2`, six new kinds of salt 3, 48 problems each, read 05:03 UTC 2026-12-30; two of the eight kinds were left out when the run was restarted with learned doubt, before any of these six was read):* **the idea is dropped by its own falsifier.** Loss after 0, 8, 24, 48 labels, mean over the kinds:

| Prior for a new kind | 0 | 8 | 24 | 48 |
| --- | --- | --- | --- | --- |
| The kind known (ceiling) | .847 | .684 | .575 | .536 |
| Covariance of the stream, nothing learned | .884 | .795 | .698 | .645 |
| Covariance learned on 32 past problems | .883 | .802 | .717 | .664 |
| Life of 512 kinds, eight guesses, 32 problems | .865 | .777 | .723 | .703 |
| Life of 512 kinds, own doubt, 32 problems | .865 | .774 | .742 | .716 |
| Covariance learned on 128 | .867 | .769 | .688 | .640 |
| Life of 512 kinds, code and net moved, 128 | .855 | .745 | .696 | .680 |
| A maker from nothing, 128 | .857 | .748 | .691 | .668 |

- After 32 problems the life beats the learned covariance by .024 [-.004, .053] with 8 labels, by nothing with 24 (-.006 [-.033, .022]) and **loses .039 [.009, .069] with 48**. With 128 problems it is no better than a maker from nothing (.002 [-.016, .021]).
- **Why:** the guesses are too sure of the wrong kind: they win while labels are few and cannot be talked out of it later. Giving every guess its own roughness and free field did not repair it.
- **Not run:** the four lives of 8 to 512 kinds; LIFE1 is not asked for. A new kind costs hundreds of past problems, as before. Experience here improves answers of a kind already met, not the learning of the next kind.

## Round 53: NESTED2, one answer to 120 pairs of twins (rule written 04:10 UTC 2026-12-30, before the practice packet `tw1` is read and before NESTED2 exists here)

**Limitation.** A maker helps when places and readouts are told (round 51). In a whole problem the learner also has to find where the operation sits, fit its own readout without the donor's rows, and decide when to stop paying.
**Two explanations of a weak result there.** (E) Evidence: 16 to 32 labels do not fix the places, whatever the work; then more search changes nothing and more labels do. (W) Work: the belief is right in principle and the search misses it; then more particles and moves at the same labels lower the loss. `twins.py effort` on the practice packet tells them apart. A trained proposer can pay only under (W).
**Locked on practice only** (`twins.py lock tw1`): price of a label, one threshold for the live rule, the prefix rule, the best fixed horizon. Added below before NESTED2 is opened; not changed after.
**Contrasts, all single graphs with their own readout from paid labels, donor's rows off, by history (24), 95 % interval of the pair above zero:**
1. *Maker:* `maker own, after@16` over `covariance own, after@16`, over `maker mixed` and over `keep`; the same for the beliefs.
2. *Last lot (F138, F139):* `forced` over `forced, repeated panel`, `forced, stale` and `forced, crossed panel`. Only if all three hold is the last evidence credited with making better candidates.
3. *Carrying on:* `forced` over `restart32, same memory, after@32`, which has the same rows, memory and total work. My reader carries labels, no particles.
4. *Stopping (F140):* `live` over `live, twin's signal`, `live, blind rule` and the locked best fixed horizon, in loss plus price times labels. Otherwise the fixed horizon is kept.
**Said beforehand.** 1: beliefs yes; single graphs over `keep` after 16 labels no (toy: both near 1.0). 2: undecided. 3: no advantage. 4: no saving shown; the foreseen worth is honest about doubt but knows little about which twin it is.
**Counts as failure of the whole:** if no single graph after 32 labels beats `keep` in the recurring twins, the learner as it stands does not solve whole problems with a new operation at these labels, whatever the beliefs say.

**Practice, effort (16 pairs of `tw1`, 04:41 UTC, first two of three settings):** ten times the work at the same labels: loss of the belief .927 to .921 after 16 labels, .796 to .792 after 32; belief in the true places 1 % and 0 % after 16, 7 % and 9 % after 32. Explanation (E) holds: the search is short of labels, not of work. A trained proposer inside this inference is dropped.
*Corrected 04:55 UTC (R000092/F141), before anything was built on it:* this holds for the BELIEF only. What is deployed is the best-ranked of 64 candidates after a fit of their own, and candidates can get better while the belief's loss stays. The last sentence is withdrawn; `twins.py panels` compares best and chosen candidates of a normal, a repeated, a doubled and a large search under common rankers. A proposer is followed only if the large panel wins both ways against a second normal search.

**LOCKED for NESTED2 (08:05 UTC 2026-12-30, from practice packet `tw1` alone: 8 histories, 40 pairs, no recorded check broken; public questions and replies of NESTED2 not opened yet, only its past has been learned from):** price of a label **.005**; live rule goes on while the foreseen worth of the next lot is above **.0406** at every step (`stop=.0406,.0406,.0406`); prefix rule `blind=-9,-9,.2681` (always 24, then 32 only if the prefix foretold more than .2681); best fixed horizon **24 labels**; everything else as run on `tw1` (part 20, 100 steps, 16,384 first draws, 256 chains, candidates ranked by all 256 questions as registered in round 53, whatever F142 will say). In practice, thresholds chosen on the same problems: loss plus price at 8, 16, 24, 32 labels 1.232, 1.018, 1.004, 1.015; live .996; prefix rule .992; best horizon in hindsight .943. Loss of one graph 1.192, .938, .884, .855. The foreseen worth has little to do with the real fall (correlation .21, .28, .09): I expect NO saving from stopping live.

*F141 and F142, outcome (`twins.py panels`, practice packet `tw1`, 32 pairs, 8 histories, 08:12 UTC 2026-12-30; 64 candidates a panel, each after its own fit on paid rows, donor's rows off; labels in all):*

| Loss of one graph | 16 labels | 32 labels |
| --- | --- | --- |
| normal search (16,384 / 256 / 100), ranked by its belief, all questions | .946 | .855 |
| the same, ranked by the questions beyond the border | .932 | .844 |
| the same, ranked by as many questions drawn by chance | .946 | .857 |
| large search (32,768 / 512 / 200), own belief, all questions | .938 | .834 |
| two normal searches together | .940 | .859 |
| best of the 64 in hindsight: normal, large | .831, .841 | .725, .711 |

- **F141, more search:** best candidate of the large panel over the normal one -.010 [-.021, .002] at 16, +.014 [-.001, .030] at 32; over two normal ones together +.008 [-.009, .025] at 32; large with its own belief over normal with its own +.021 [-.020, .062]. **Not shown at any place: more work makes no measurably better candidates here, and a second normal search does as well.** No proposer is trained for 16 to 32 labels.
- **F142, ranking by the questions that change:** at 32 labels over all questions +.012 [-.021, .044], over as many by chance +.014 [-.017, .044]. **The primary contrast fails**, so the rule stays as it is. Aside, not the primary: the graph so chosen is better INSIDE the border as well, +.027 [.007, .047] at 16 and +.027 [.002, .053] at 32: no damage there.
- What is left between chosen and best in hindsight, .12 to .13, is room for choosing, not a reachable gain.

## Round 54: a better observation instead of a better reader (written 04:46 UTC 2026-12-30, before the first run of `probe.py`)

**Limitation.** A problem has 8 to 20 columns, thousands of possible places (about eleven bits), and a natural row by chance tells little about them. More work does not help (round 53), better makers help only what comes after the places.
**Two explanations.** (D) The *kind* of observation is the limit: a row of the learner's own design (two seen rows with some columns exchanged, answered by the host's law at the same price) parts the places far better than any natural row. (C) Labels as such are the limit: four classes a row, two unknown operations; then designed rows are worth no more than natural ones chosen from a pool of the same size.
**Test, practice (`probe.py`, 32 pairs of eight kinds, own makers, same reader and price):** natural rows by chance; natural rows and designed rows by chance, chosen by what they tell about everything, or about the questions; both pools together; natural rows with the places told (the ceiling of finding places). Read after 16, 32, 64 labels: loss of the belief and of one graph with its own readout on NATURAL questions, belief in the true columns and places.
**Falsifier.** After 32 labels designed rows chosen by the reader do not lower the belief's loss by .05 against natural rows by chance, or not by .03 against natural rows chosen from as many: (D) is dropped, and the problem family itself is what has to change.
**If it holds:** choosing observations is where something can be *learned*: what a row tells is worth nothing alone when it needs its partner (contrasts), so the rule of the next best row is not the best plan, and looking ahead is what a trained investigator can add over it at equal labels and work. Then round 55 trains one and compares it with this greedy rule, chance, and a fixed design.
**Said beforehand:** (D) holds for places (columns after 32 labels from about .1 to above .4) and by .05 to .10 in the belief's loss after 32; natural rows chosen by the reader gain less than .03, as in round 48 (F128).

*Round 54, outcome (`probe.py`, practice, 32 pairs of eight kinds, read 05:50 UTC 2026-12-30):* **(D) is dropped by its own falsifier; what I had said beforehand was wrong.** Labels in all; belief's loss / loss of one graph after its own fit / belief in the true places:

| Rows bought | 16 | 32 | 64 |
| --- | --- | --- | --- |
| natural, by chance | .844 / .932 / .03 | .759 / .837 / .07 | .677 / .737 / .14 |
| natural, those that tell most | .897 / 1.007 / .04 | .744 / .891 / .17 | .677 / .796 / .31 |
| own design, by chance | .833 / .941 / .04 | .751 / .837 / .06 | .687 / .765 / .17 |
| own design, those that tell most | .858 / 1.002 / .04 | .751 / .857 / .16 | .677 / .786 / .24 |
| natural, by chance, **places told** | .783 / .881 / 1 | .674 / .773 / 1 | .597 / .650 / 1 |

- Designed rows that tell most, against natural rows by chance: +.008 [-.023, .039] after 32 labels (asked: .05), against natural rows that tell most -.007 (asked: .03).
- Choosing doubles what is known of the places and gains nothing in the loss; the one graph is *worse* (-.049 [-.092, -.006] after 64). Whether the graph chosen or the rows of its fit do that is not told apart here (F144: both change together); that the sample is crooked is my guess.
- **The ceiling:** being told the places is worth .061, .085, .080. In this family at 16 to 64 labels that is all a perfect finder of places could add. No buyer, designer or proposer is worth training here.
- Left out, because the rule was already decided: designed and natural rows chosen by the questions, both pools together.
**Decision:** the family changes. Next question (round 55): where labels are plenty, is ordinary search short of *work*? Only there can something learned pay.

### F143, outcome (`turned.py`, practice packet tw1 without its strangers: 8 kinds, 32 pairs, 16,384 tables a kind, 06:25 UTC 2026-12-30): tied, the attribution is withheld

Places and the stored inner operation GIVEN, eight-label state, same rows bought, same uniform numbers, one neutral belief ranks by the questions beyond the border, one graph locked at 16 labels, readout from paid rows only. Labels in all.

| Tables of the outer operation | belief 16 | belief 32 | locked graph, fitted at 16 | at 32 | best of 64 at 16 |
| --- | --- | --- | --- | --- | --- |
| the maker's tables | 0.849 | 0.775 | 0.880 | 0.819 | 0.784 |
| the same, turned (every mean and covariance kept) | 0.852 | 0.793 | 0.892 | 0.813 | 0.794 |
| learned covariance | 0.832 | 0.776 | 0.877 | 0.818 | 0.785 |
| waves, no past | 0.855 | 0.806 | 0.899 | 0.828 | 0.798 |

- Native over turned: graph [0.0116, -0.0135, 0.0367] at 16, [-0.0057, -0.0316, 0.0202] at 32. Native over covariance: [-0.0027, -0.0214, 0.0159], [-0.0007, -0.0277, 0.0264]. Asked: all four lower bounds above zero. None is.
- Checks: every cell's mean and all 17.9 million covariances kept to 2e-8 before clipping; rows exchanged with their numbers carried along: no change at all; turned back: at most 8e-6. After clipping at 4 the covariances of three kinds differ (up to .2 to 1 of 2): it could only have helped the native tables, and they show no gain.
- The first try with 4,096 tables said the same (+.004 [-.017, .025], +.005 [-.023, .033]).
**So:** round 51's gain is a better *forecast* when places, inner operation and readout are all told and up to 48 labels go to one operation. Here not even the gain over a past-free prior is shown for the deployed graph (+.019 [-.012, .050]; 8 kinds cannot exclude a gain of .05). No claim that structure beyond the covariance, or any learned prior of a kind, improves a deployed graph at 16 to 32 labels. The cheapest equally good prior is kept for deployment; supplied-kind priors end here. (Withdrawn after R000095/F144: my sentence that labels for the readout are what is short. This run does not say which step limits; the .06 from refitting at 32 is no such proof, and the distance of the chosen graph from the best of 64 in hindsight, .09 to .10, is room for choosing and not a gain one can reach. No equivalence is claimed either.)

### Round 55: can a learned finder of places save work where labels are plenty? (rule written 07:05 UTC 2026-12-30, before any trained finder has been looked at)

*What was measured first (`probe.py work`, `screen.py`; practice, 8 kinds, 16 pairs, one cold reading; labels in all):*

| Labels | Search (first draws, chains, moves) | work, million values | belief | one graph | true places | log evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 4,096 / 64 / 40 | 4 | .577 | .669 | .34 | -36.8 |
| 64 | 16,384 / 256 / 100 | 26 | .542 | .647 | .38 | -35.4 |
| 64 | 32,768 / 512 / 200 | 86 | .535 | .637 | .40 | -35.1 |
| 64 | small, places told | 4 | .510 | .584 | 1 | -32.6 |
| 256 | 4,096 / 64 / 40 | 24 | .523 | .509 | .53 | **-139.1** |
| 256 | small, places told | 23 | **.449** | **.439** | 1 | **-120.9** |

*Corrected 07:50 UTC (R000096/F145):* I had written that 18 nats of evidence are missed for lack of work. That compares the evidence GIVEN the place with the evidence averaged over all places: 5.7 nats of it are the mere price of not knowing the place, whatever the search. What is left, about 13 nats, and the ladder at 64 labels point to too little work, but at 256 labels no ladder has been run: **a shortage of work is suspected there, not shown.** It needs the same target with more work.
1. **Binding limitation:** finding which columns a hidden operation reads, by a search that starts anywhere.
2. **Two explanations.** (W) The right places are cheap to recognise from the labels and only the blind start wastes the work: then a good start gives small searches the loss of large ones. (S) They can be recognised only together with the right operations: then no start helps, and only more work does.
3. **Mechanism:** a start distribution over places, weighed back, so that the answer the search converges to is unchanged. Three starts: uniform; a closed-form screen (Gaussian process with the kernel of the kind's own maker and its stored words, labels by their exact likelihood; my engineering, no learning); a recurrent finder (`finder.py`, 4 shared blocks, 2 to 6 turns) trained ONLY on problems it makes itself from its own makers and waves.
   *Added 07:50 UTC before any trained finder was looked at (F145):* my first program for started searches also changed the moves (global proposals .75 of the time against .5). All arms now run through ONE program: first draws from q0, weighed back to a uniform prior at once; later proposals of places from q1 in the same share, with their exact correction; q0 and q1 each flat or the finder's, crossed. A learned START is credited only over flat/flat with flat later moves; if only q1 wins it is guidance of moves. Uniform with all of the finder's seconds and a ladder of work at 256 labels belong to it.
4. **Cheapest falsifier, in this order.** (a) Small search from the finder at 256 labels must beat the small search from uniform by a lower bound above zero in belief AND one graph (8 histories, practice). (b) It must beat the start from the screen at no more seconds a problem. (c) It must beat a uniform search given all the finder's seconds, its training spread over the problems served; the number of problems at which it breaks even is told. (d) The same finder trained on exchanged replies must give nothing.
5. **Decision.** (a) fails: (S), the finder is dropped and proposals of operations come next. (a) holds and (b) fails: the screen is kept as plain engineering, no credit for learning. (a) to (d) hold: fresh problems and kinds, matched untied and one-turn finders, then recursion: a finder trained on what searches started from the finder before have solved, I0 to I3.

*A failure on the way (07:15 UTC 2026-12-30): the second half of the practice packet tw1 died in the live path.* A gradient move that runs away reaches numbers that are none; it is refused afterwards, but its place in the likelihood table was looked up first. Now such values are looked up at zero and the move is refused as before; finite values are the same to the bit (tested), so the first half, kept on disk, stands. The same could have killed the one answer of NESTED2: found on practice.

## Round 56: find the computation itself, in a world nobody here made (rule written 08:11 UTC 2026-12-30, before the first run of `formulae.py`)

*The world* is the CPU worker's (`DESIGN_FORMULAS.md`): formulas of physics from a public list, their inputs among 2 to 5 columns that do not matter, the value cut into 2 to 5 classes by rank, names shuffled, noise 0, .1 or .3. Practice on volume I only (41 formulas); volumes II and III stay closed to me until a frozen learner is registered together with the CPU worker.
1. **Binding limitation.** The computation is unknown. The CPU worker measured: the strongest conventional learner loses .83 at 32 and .45 at 256 labels, told the hidden value .42 and .18. Told the columns helps little. My own nested worlds have a room of .07.
2. **Two explanations.** (W) The law is a short program and the labels of one problem single it out; it is only not FOUND: then more program evaluations lower the loss, and whatever guides the search saves work. (L) Labels do not single it out, or it is not in the language: then more work finds other programs as good on the labels and the loss stays.
3. **Mechanism.** A typed language of small graphs (four binary and eight one-place operations, seven constants, columns), run as data by one interpreter on the card, never as code; the exact evidence of the labels for a program (rank of its value, equal classes, three noises, names summed out); a population search; forecasts average the programs found by evidence times a price per symbol.
4. **Cheapest falsifier.** No learning. Search with 1, 10 and 100 million program evaluations a problem at 32, 64, 128, 256 labels on volume I. If the loss at 256 labels does not fall below .35 with any work, or does not differ by .03 between the smallest and the largest work at 64 and 256 labels, (W) is dropped and no proposer is trained here.
5. **If it holds:** a recurrent investigator that sees the rows, its present program and where that program fails, and proposes the next one; trained on problems of its own making; compared at equal seconds with the plain search, with random proposals, with the same net on exchanged replies, with a one-turn net of the same size. Then learning from its own solved problems, frozen generations I0 to I3 on formulas not met.
6. **Given by me, said openly:** the operations of arithmetic, the constants 1 to 5, one half and pi, the law of reading (equal classes, the three noises) and the common range 1 to 5 of the inputs. The formulas are public; I have seen the list, so the choice of the language is not innocent.

*Round 56, seen while the falsifier runs (08:44 UTC, 64 labels, 27 of 41 formulas, exploratory):* the search misses a law that scores higher in 2 of 27 formulas only; in most others a SHORTER wrong program scores higher than the true one. So a third explanation, (P): neither work nor labels alone but the PRIOR is short, that is, which computations to expect. It is what earlier problems could teach. **Cheapest test, written before its first run (`physics.py habit`):** the same search (3 million programs) under the plain price; under a habit (what stands in which seat of the tree) without experience; under the habit learned from the TRUE laws of the 40 other formulas (privileged, an upper mark, not a result); under the same laws with every operation exchanged for another of its class (the sham). (P) holds if the true laws beat BOTH the plain price and the sham at 64 labels with the lower end of the interval over 0. If it holds, the next step is the honest one: the habit learned only from programs the investigator itself found in its own life. If not, a richer prior (whole parts) is tried once, then the line is dropped.

*F144, first outcome (`crossfit.py`, practice packet `pd1`, 32 pairs, 8 histories, 08:50 UTC 2026-12-30; two disjoint lots of eight rows from one 24-label state, every locked graph on every fit; loss of the one graph beyond the border):*

| Graph locked on its own 32 rows | fitted on common 24 | told most | chance | crossed replies | its belief |
| --- | --- | --- | --- | --- | --- |
| locked at 24 | .846 | .845 | .835 | .842 | .759 |
| told most | .839 | .802 | .821 | .825 | .733 |
| chance | .875 | .839 | .824 | .849 | .745 |
| crossed replies | .840 | .817 | .818 | .808 | .738 |

- **Whole path at 32 labels:** informative over chance +.021 [-.018, .060]; over rows chosen with the TWIN'S replies +.006 [-.024, .035]. Neither is shown.
- **Graph, fit held:** on the rows told most +.036 [.006, .067], on the rows of chance +.003 [-.042, .047]. The rule asked for both; **it fails, buying by chance stays.** The rows told most do not damage the fit either (-.019 to +.015, all intervals over 0): the explanation of round 54 by the readout's rows is not shown.
- *What the first run could not support (F146, right):* its bills mixed the two forks of one state (a shared counter), and it kept every seventh field of a graph. The repaired program charges the common state once and every fork its own; small runs with the arms in opposite order agree in all 46 stored tensors bit for bit. The whole test runs again in reversed order with whole graphs, masks and bills for the CPU worker; the losses must come out the same.

*F147 (R000098), taken over at 09:03 UTC 2026-12-30, before any joint registration:* my evidence of labels takes the classes for equally large; the CPU worker's world now draws their sizes. A better reading of borders could then pass for better inventions. **From now on:** (1) class sizes unknown to every arm, summed out by draws from their posterior given the counts of names, the same draws for every program of a problem, the same reading in search and in the final forecast; my own copy of the world draws them too; the runs with equal classes stay as they are, marked as such; (2) formulas that are the same ordering up to columns and reversal count as one family, known to the judge only; the aliases the review names stay unused by me; (3) every arm (own habit or parts, foreign ones of the same size, a person's list, plain search with the same work) uses the same evidence, the same programs a problem and the same deployment; (4) proposals and the whole work with rejects go to the CPU worker; volume I only until one reading is registered together.

*Round 56, falsifier (equal classes, volume I, 41 formulas, practice, 09:11 UTC 2026-12-30; this run was stopped before 32 labels because the assumption of equal classes was given up, F147; it goes on with unknown sizes):*

| Labels | 1 million programs | 10 million | told the value | 10 over 1 million | a better-scoring true law missed, of 41 |
| --- | --- | --- | --- | --- | --- |
| 64 | .509 | .420 | .255 | +.089 [-.007, .185] | 9, then 3 |
| 256 | .413 | .298 | .254 | +.115 [.054, .175] | 20, then 9 |

**(W) holds at 256 labels:** the loss falls under .35 and more work helps; whatever finds laws with fewer tries has room. At 64 labels work is short in few formulas, in most the shorter wrong program wins: (P), under test. *What this is not:* nothing here is learned; the language (operations, constants, common range) is mine, and it contains the answers.

**Does it pay to choose the rows? (`physics.py buy`, written before its first run.)** Until now no rule of buying beat chance (F128, round 54, F144), always where the hypotheses were smooth numbers in one family. Here they are rival laws. From 32 labels to 64, eight at a time with a new search after each lot: chance against the rows on which the programs held disagree with confidence. Same first rows, work, reading. *Rule:* choosing counts if it is better at 64 labels with the lower end over 0; then it goes, with a control that hears another problem's replies, to a fresh draw of the problems. If not, rows stay chance here too, and labels are no longer treated as something the investigator can choose well.

*(P), outcome (`physics.py habit`, equal classes, volume I, 41 formulas, 3 million programs, practice, 09:21 UTC 2026-12-30):*

| Loss | plain price | habit without experience | true laws of the other 40 (privileged) | the same laws, symbols exchanged | told the value |
| --- | --- | --- | --- | --- | --- |
| 32 labels | .663 | .668 | .608 | .693 | .262 |
| 64 labels | .435 | .426 | .427 | .436 | .255 |

- **At 64 labels (P) fails its rule:** true laws over the plain price +.008 [-.007, .023], over the sham +.010 [-.010, .029]. At 32 labels over the plain price +.054 [-.011, .119], over the sham +.084 [.011, .158]: the most a habit of single symbols could ever teach here is about .05, and only with few labels.
- *Whole parts as the richer prior are not tried:* the formulas that share a part at all (six with the Lorentz factor) have together .7 of loss to give at 64 labels, .017 in the mean of 41. The bound settles it.

*Choosing rows among rival laws, outcome (`physics.py buy`, unknown class sizes, volume I, 5.1 million programs an arm, 09:28 UTC):* 32 labels .635 for both; 48 labels chance .524, disagreement .453, **+.071 [.013, .128]**; 64 labels .424 and .404, +.020 [-.025, .064]. Belief in the true computation .286 to .443 at 48, .430 to .562 at 64. **The rule asked for 64 labels and is not met.** Seen beside it: at 48 the first interval over 0 that any choice of rows has had in this program, but not the registered place; it gets one more draw of the problems, with 48 and 64 both named, before anything is built on it.

*A fault of mine, 09:17:52 UTC:* a trial program read past the end of a small table (programs nested deeper than the stack, now refused where they are made); the assertion on the shared card also ended two other runs of mine, the reversed crossed test and the answer to NESTED2 (52 minutes, none of its answers stored or read). Both start again from the same frozen settings. The registered lineage was not touched. New indexing code runs on the processor first from now on.

*Round 56, search work with unknown class sizes (`physics.py work`, volume I, 41 formulas, practice, 10:03 UTC 2026-12-30):*

| Labels | 1 million programs | 10 million | told the value | 10 over 1 million | a better-scoring true law missed, of 41 |
| --- | --- | --- | --- | --- | --- |
| 32 | .655 | .603 | .268 | +.053 [-.006, .112] | 2, then 0 |
| 64 | .471 | .377 | .232 | +.095 [.031, .159] | 12, then 5 |
| 256 | .368 | .268 | .216 | +.100 [.043, .157] | 18, then 8 |

Work is short at 64 and at 256 labels. At 32 the evidence, not the search, sets the limit: a better proposer has little to give there.

*Choosing rows among rival laws, second draw of the problems (`physics.py buy`, key 2, 48 and 64 labels named before the run, 10:00 UTC):*

| Labels | chance | disagreement | disagreement of the deaf | over chance | over the deaf |
| --- | --- | --- | --- | --- | --- |
| 48 | .426 | .330 | .380 | **+.095 [.036, .154]** | +.050 [.007, .092] |
| 64 | .305 | .273 | .318 | +.033 [-.001, .066] | +.045 [.009, .081] |

- **At 48 labels the choice holds on a second draw,** also over the control that chooses by programs which heard the same labels in another order. Both draws together, by formula: +.083 [.043, .123] at 48, +.026 [.001, .051] at 64. It is the first rule of buying that beat chance here, and it needs hypotheses that are rivals, not neighbours. *Limits:* practice formulas, the language is mine, the rule is textbook expected information and not learned.
- *Rule fault known before the next use (F149):* this run merged programs of equal score, so some rivals that agree on the bought rows and part elsewhere were lost before they could be asked about. Repaired since; the fork uses the repaired rule.

*F148 (R000099), a real fault, mine:* the investigator's blocks were recomputed in the backward pass with the modules of the last block. Of 133 gradients (tied) 102 were wrong, of 185 (untied) 140, at the same loss. No result was ever read from those weights. Repaired and tested; training starts anew. *F152 (R000100):* the cache of the mixed maker is now kept per call; the published answers show no stale block (agreement with an arm that has no cache .89 or more in all 288 blocks, .04 at most with another kind's answers).

### Round 57: does seeing WHERE its programs fail let a trained investigator write a better next program? (F149, F151; rule written 10:22 UTC 2026-12-30, before either writer has met a formula)

- **Binding limitation:** search work at 64 labels and more (round 56). **Two explanations of what could save it:** (a) the residuals of the programs held tell which change is due (revision); (b) the rows alone tell which laws are likely, and the programs held add nothing (a fast reader). Both predict a gain over ordinary search; only (a) predicts a loss when the failure messages go to the wrong programs.
- **Mechanism:** a recurrent net (`reviser.py`; 384 wide, four shared blocks, one to four turns, 64 slots, eight held programs, 12.8 million parameters) writes programs of the language after reading rows, programs and their failures row by row. Trained from nothing on laws its language makes up; the programs shown come from a small honest search. `rv` sees programs and failures, `rb` neither; same lessons, 8,000 steps each. Neither ever sees a formula of any volume.
- **The fork (`fork57.py`, volume I, fresh draw of the problems, key 5):** common first labels, one ordinary search, forecasts for all open rows, then rows paid where its rivals disagree. From that one state, equal seconds each: the investigator; the same net with every program's failures given to the next program (rows, labels, programs fixed); the blind writer; ordinary search; a pooled restart with the common time added; and the program found with the same work WITHOUT the last eight labels. One program is locked and fitted afresh at two label counts on rows equal for all.
- **Two places, named now:** labels 32, lock 64, fits 64 and 128 (where work is short: the one that decides); labels 8, lock 16, fits 16 and 32 (asked for by the supervisor; I expect nothing there, since all arms find the same best program: round 56).
- **Rule:** the claim "revises from its failures" needs the lower 95% bound (over families of orderings, not formulas) above 0 at both fits against the blind writer, the swapped failures, ordinary search AND the restart, a loss when one connection of the program is cut, and the same loss when it is restored. Over ordinary search and restart only: a learned *proposer*, no word about failures. Not over ordinary search: the writer is dropped as it is. Mixtures are reported and not credited. The CPU worker's library as a rival (F151) joins when its arrays are here; before that no invention is claimed.
- **What stays mine, not learned:** the language, its constants, the evidence, the buying rule, the lessons.
- **My expectation:** better than ordinary search at 64 labels per program written, unclear per second; I give the claim about failures one chance in four.

*F144 and F146, closed on my side (`crossfit.py run ... order=reverse`, 10:28 UTC 2026-12-30):* the whole crossed test again, arms in opposite order, the common state charged once and every fork by its own meter. All 23 stored tensors that both runs have (rows, forecasts before the replies, beliefs, choices, all sixteen fits) are equal to the bit, so the table and its reading above stand: **on known kinds buying by chance stays.** Bill in million values of operations a problem: common state 2.04; buying 1.98 where rivals are asked, .01 by chance; reading again 3.6 to 3.8. New beside it: a graph found again at 32 labels beats the one locked at 24 with the same fit by +.042 [.009, .075]. Whole graphs, masks, forecasts and bills: `practice_twins/pd1_crossfit.npz` with the opened practice packet, for the CPU worker's own replay.

*Round 55, outcome (`screen.py search`, 256 labels, 16 pairs of 8 histories, finder `fa` after 4,000 steps, practice, 10:30 UTC):*

| Starts : later moves | belief | one graph | true place | solved |
| --- | --- | --- | --- | --- |
| uniform | .523 | .509 | .528 | .53 |
| flat : flat (my reweighed start) | .492 | .490 | .549 | .56 |
| finder : flat | .472 | .481 | .668 | .66 |
| finder : finder | .460 | .466 | .671 | .69 |

- Finder start over uniform: belief +.051 [-.005, .106], one graph +.028 [-.023, .078]; over flat:flat +.020 [-.022, .062]. **(a) fails its rule, the finder is dropped** as written: no screen, no ladder, no blind twin. What the table shows beside it: places are found more often (.67 against .55), and that is worth little loss, because other places foretell almost as well. *Limit:* 8 histories; the rule asked for a gain that shows there.

*Round 57, training, changed at step 1,000 for both writers alike, before either met a formula (10:37 UTC):* at 1,000 steps neither uses the rows yet (loss 2.5 to 2.6 a symbol, about what the language alone gives). From here lessons with 64 rows are heard most (.4; 16: .1, 32: .25, 128: .2, 256: .05) and laws come short first (weights exp(-.2 per symbol) to step 3,000, -.1 to 5,000, -.05 after). Lengths of lesson laws at the end: quartiles 7, 9, 13 symbols; practice formulas 7, 10, 13. *Checkpoint named now:* if at step 3,000 the loss with another problem's rows is not at least .1 a symbol worse than with the own rows, a writer of whole programs is out of reach of this card's time, and the mechanism changes to a learned choice of single changes, taught by what the search itself tries and keeps.

*F153 (R000101), right, and it takes back a sentence of 10:03 UTC:* the control "disagreement of the deaf" put all 512 labels of the pool into another order, so its choices could depend on labels nobody had paid for, and its second search was not on the bill. **The lead of .050 and .045 over it does not show that true replies are what helps, and is no longer counted.** What stays is the comparison with chance rows (+.083 [.043, .123] at 48 labels over two draws, practice formulas, a textbook rule). No further study of buying alone. In the fork of round 57 every label comes out of a meter that opens one paid row at a time, writes down each attempt and refuses the rest.

*BOOK1, practice on volume I alone (`book1.py`, 30 formulas lived, 11 never lived asked twice, 10 lived ones asked again; .3 million programs a problem and label count; 10:50 UTC 2026-12-30). Loss of the mixture at 16, 24, 32, 64, 128 labels, over families:*

| | own laws remembered | strangers of the same size | no memory |
| --- | --- | --- | --- |
| orderings never lived (11) | .950 .892 .805 .671 .548 | .939 .901 .778 .662 .537 | 1.196 1.018 .834 .648 .530 |
| met again (10) | .706 .584 .359 .356 .293 | .901 .877 .615 .407 .333 | 1.102 .934 .567 .387 .349 |

- Laws solved before help when the same law comes back (over no memory +.396 [.148, .644] at 16 labels, over strangers +.257 [.108, .405] at 32). On orderings never lived they are worth what strangers are worth: -.011 [-.092, .069] at 16. **Recall, not invention;** the lead of both over plain search at 16 labels is a prior for short laws.
- One locked program at 16 labels is weak (1.235, and better after a cut on new orderings): 16 labels do not carry a program of this language. *Expectation for the packet:* no credit by the rule, whichever arm.
