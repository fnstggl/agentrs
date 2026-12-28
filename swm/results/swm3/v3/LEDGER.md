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
