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
