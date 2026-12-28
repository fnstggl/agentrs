# Claims

Rebuilt from saved records by `experiments/swm3/handoff/claims.py`, 2026-12-28 07:48 UTC. The decision rules are in `swm2.investigation.evidence` and in the `PREREG_*.md`.

12 INCONCLUSIVE, 41 NOT TESTED, 57 SUPPORTED, 19 UNSUPPORTED.

## Learned researcher of ordinary training (WS5, 6)

Not run as registered: development showed no lead over a fixed rule with early stopping (ledger V6, V8). Continued by the A40 worker.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| constructed algorithms beat the best fixed rule on unseen targets | NOT TESTED | researcher_full_1: no finished job names this record, so it does not count |  |
| prior experience transfers to unseen targets | NOT TESTED | researcher_full_1: no finished job names this record, so it does not count |  |
| observation is needed | NOT TESTED | researcher_full_1: no finished job names this record, so it does not count |  |
| separate trials pay for themselves | NOT TESTED | researcher_full_1: no finished job names this record, so it does not count |  |
| chosen trials beat random trials | NOT TESTED | researcher_full_1: no finished job names this record, so it does not count |  |

## Editor of researchers, I0 to I3, on real training (WS9)

Belongs to the A40 worker; its records are read by another program (fleet/verify_lineages.py).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants improve over generations | NOT TESTED | recursion_0 does not exist |  |
| evolved editor with its memory beats frozen ancestor without | NOT TESTED | recursion_0 does not exist |  |
| evolved editor beats frozen ancestor at equal memory | NOT TESTED | recursion_0 does not exist |  |

## Learned inventor of programs (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| beats random programs at equal evaluations | SUPPORTED | +0.869 [+0.820, +0.918] | 4 |
| beats greedy screening at equal validations | UNSUPPORTED | -0.703 [-0.855, -0.550] | 4 |
| failure information is needed | SUPPORTED | +0.852 [+0.812, +0.893] | 4 |
| seeing where the program fails helps | SUPPORTED | +0.324 [+0.300, +0.348] | 4 |
| needs its own failure | SUPPORTED | +0.840 [+0.791, +0.889] | 4 |

## Improvers whose discoveries are the next improver's tools (WS7, 9)

'Better tools from the same experience' means one level further per generation; on levels its ancestor reached a descendant finds the same. Only the memory changes between generations. The search (one stored computation inside another) was written by Claude and mirrors how the worlds are built: that an improver without the parts of one level cannot reach the level two above is close to certain by construction. What was tested is whether the chain of own discoveries holds over four levels.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| descendants discover what the frozen ancestor cannot | SUPPORTED | +0.938 [+0.865, +1.010] | 8 |
| improvement goes on after the first generation | SUPPORTED | +0.984 [+0.947, +1.021] | 8 |
| need their own ladder's discoveries | SUPPORTED | +0.938 [+0.888, +0.987] | 8 |
| nothing to gain without reusable parts | SUPPORTED | +0.000 [+0.000, +0.000] | 8 |
| every generation makes better tools from the same experience | SUPPORTED | +0.781 [+0.647, +0.915] | 8 |
| learners with the last tools beat all others on level 4 | SUPPORTED | +2.598 [+2.474, +2.722] | 8 |
| tools serve combinations of level 4 never practised | SUPPORTED | +2.560 [+2.379, +2.742] | 8 |

## A judge trained in one domain and used in another (real tables) (WS8)

All six seeds are examined on the same 16 held-out tables: the intervals hold for new trainings, not for new tables. 'The lessons must be true' rests on one table (datasets/quakes); without it false lessons are as good.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| practice in other domains helps before short practice on tables | SUPPORTED | +0.126 [+0.093, +0.159] | 6 |
| it is worth as much as equally long practice on tables | INCONCLUSIVE | +0.003 [-0.007, +0.014] | 6 |
| mixed practice is worth as much as practice on tables alone | UNSUPPORTED | +0.077 [+0.045, +0.109] | 6 |
| the lessons must be true | SUPPORTED | +0.050 [+0.015, +0.085] | 6 |
| the trained judge beats the best rule without practice | UNSUPPORTED | +0.002 [-0.007, +0.012] | 6 |

## Improvers that edit their own search procedure (WS6, 9)

The settings, their ranges, the permutation test among them and the way of learning from outcomes are written by Claude; the learner only chooses. New worlds: mean of 48 and 24 rows. Nearly all of the gain comes from one setting (store a discovery after one task instead of two).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| the descendant beats its frozen ancestor on new worlds | SUPPORTED | +0.907 [+0.404, +1.409] | 8 |
| accumulating edits beats as many edits of the ancestor | INCONCLUSIVE | +0.056 [-0.035, +0.148] | 8 |
| choosing by results matters | INCONCLUSIVE | +0.221 [-0.153, +0.595] | 8 |
| learning from the outcomes of its own edits beats blind edits | INCONCLUSIVE | +0.273 [-0.032, +0.577] | 8 |
| outcomes of earlier lives predict which edits help in a new world | SUPPORTED | +0.190 [+0.070, +0.309] | 8 |
| they tell more than the places where earlier lives ended | INCONCLUSIVE | +0.145 [-0.090, +0.381] | 8 |
| outcomes of edits in earlier lives help from the first generation | INCONCLUSIVE | +0.055 [-0.122, +0.233] | 8 |
| these outcomes must be true | INCONCLUSIVE | +0.020 [-0.029, +0.068] | 8 |
| knowing the outcomes beats inheriting the last procedure | UNSUPPORTED | -0.251 [-0.411, -0.092] | 8 |
| the experienced descendant also learns unfamiliar targets better | SUPPORTED | +0.125 [+0.100, +0.149] | 8 |
| it does no harm on any unfamiliar target | SUPPORTED | +0.041 [-0.015, +0.097] | 8 |

## Does learning from its own edits pay? 24 fresh lineages (WS6, 9)

Same eight settings, written by Claude. Informed by the family above; only fresh lineages count. Most of every step comes from lineages that flip one switch; 'accumulating' loses its lower end when any one of eleven lineages is left out.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learning from their outcomes beats blind edits | INCONCLUSIVE | +0.035 [-0.085, +0.154] | 24 |
| the outcomes must be true | INCONCLUSIVE | +0.006 [-0.101, +0.113] | 24 |
| choosing by results matters | SUPPORTED | +0.536 [+0.238, +0.834] | 24 |
| accumulating beats as many edits of the ancestor | SUPPORTED | +0.169 [+0.008, +0.329] | 24 |
| every generation improves on the one before | SUPPORTED | +0.229 [+0.026, +0.432] | 24 |

## Rejecting knowledge that does not apply (WS4)

'Rejects' means costs less than 0.1 log loss: tools of the wrong memory are still taken up, less often and for little.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| a memory from another world harms the usual rule | SUPPORTED | +0.152 [+0.091, +0.214] | 8 |
| scrambled search rejects that memory without experience | SUPPORTED | +0.024 [-0.015, +0.064] | 8 |
| scrambled search still uses the right memory | SUPPORTED | +2.975 [+2.854, +3.097] | 8 |
| learned trust is lost after a move | UNSUPPORTED | -0.024 [-0.053, +0.005] | 8 |
| thresholds tuned on experience elsewhere reject it as well | SUPPORTED | +0.015 [-0.020, +0.050] | 8 |
| learned trust beats thresholds tuned on the same rehearsals | UNSUPPORTED | -0.025 [-0.073, +0.024] | 8 |

## Experiments whose value shows later (WS5)

All six networks take the safe small reading; such a learner also passes 'does not gamble' (ledger V30). In 'one head gambles' the arms also differ in who finishes the training branches.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | UNSUPPORTED | -0.016 [-0.026, -0.007] | 6 |
| does not gamble when the sign is missing | SUPPORTED | -0.001 [-0.003, +0.000] | 6 |
| needs complete returns | UNSUPPORTED | +0.001 [-0.002, +0.004] | 6 |
| one head for exploring and deciding gambles | SUPPORTED | +0.467 [+0.423, +0.511] | 6 |
| needs true outcomes | SUPPORTED | +0.433 [+0.215, +0.652] | 6 |

## Learned judge of new computations (WS4, 6)

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned judge beats tuned greedy search | NOT TESTED | building_second_all_1 does not exist |  |
| needs true outcomes | NOT TESTED | building_second_all_1 does not exist |  |
| needs the rows | NOT TESTED | building_second_all_1 does not exist |  |

## Memory of discovered computations (WS7)

Every mechanism of these worlds is in the list of 80 computations that the exhaustive search tries, and all worlds share a family of 14 mechanisms (V19): the claims are about new combinations. The learner looks two steps ahead, except in 'selection and combination', where it does not; with lookahead that claim would fail at 24 rows (V25).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| nested, better than every search without memory | UNSUPPORTED | -0.111 [-0.183, -0.039] | 12 |
| nested, as good as the exhaustive pair search with fewer computations | SUPPORTED |  | 12 |
| sums of mechanisms from few rows | UNSUPPORTED | -0.107 [-0.219, +0.006] | 12 |
| sums of mechanisms from more rows | UNSUPPORTED | -0.166 [-0.287, -0.044] | 12 |
| beats memories without the mechanisms | SUPPORTED | +2.857 [+2.751, +2.963] | 12 |
| sums need selection and combination | SUPPORTED | +0.453 [+0.347, +0.560] | 12 |
| each stored computation is needed | SUPPORTED | +1.880 [+1.711, +2.049] | 12 |
| experience accumulates | SUPPORTED | +2.039 [+1.635, +2.444] | 12 |

## Operations made by the learner itself (WS6, 7, 9)

How operations are found, pooled, merged and revised was written by Claude; the operations are the learner's.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| later levels need them | NOT TESTED | forming_pool_1004 does not exist |  |
| serve combinations never practised | NOT TESTED | forming_pool_1004 does not exist |  |
| solves more every day | NOT TESTED | forming_pool_1004 does not exist |  |
| each day opens functions the learner of the day before cannot learn | NOT TESTED | forming_pool_1004 does not exist |  |
| later experience still improves how new functions are learned | NOT TESTED | forming_pool_1004 does not exist |  |
| learns on as well as by living through everything again, five times cheaper | NOT TESTED | forming_pool_1004 does not exist |  |
| the operations matter, not only the stored quantities | NOT TESTED | forming_pool_1004 does not exist |  |
| leaves tasks alone that it cannot solve | NOT TESTED | forming_pool_1004 does not exist |  |
| no harm where nothing earlier helps | NOT TESTED | forming_pool_1004 does not exist |  |
| nothing to gain without reusable functions | NOT TESTED | forming_pool_1004 does not exist |  |
| revising old ones by later evidence helps | NOT TESTED | forming_pool_1004 does not exist |  |
| nothing is made of nothing | NOT TESTED | forming_pool_1004 does not exist |  |

## Real purchases of information (WS1, 5)

Credit rule, actions and costs were written by Claude. Interval over training seeds; a claim also needs the one over 43 sources of problems. The two plans without trials are buying three blind and stopping by the own checked loss; a better one found afterwards is 0.009 [0.004, 0.014] behind the learner (V35).

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| later returns teach it to try first | INCONCLUSIVE | +0.008 [+0.003, +0.013] | 6 seeds |
| the outcomes must be true | SUPPORTED | +0.025 [+0.018, +0.033] | 6 seeds |
| beats the two registered plans without trials | SUPPORTED | +0.015 [+0.010, +0.020] | 6 seeds |
| as good as the best fixed plan with trials | INCONCLUSIVE | -0.011 [-0.016, -0.006] | 6 seeds |
| better than the best fixed plan with trials | UNSUPPORTED | -0.011 [-0.016, -0.006] | 6 seeds |

## A learner whose expectations grow with its experience (WS4, 8, 9)

All domains consist of functions of two inputs with one covariance per domain; that form and the way of estimating it were given by Claude. Averages of four domains: the learner loses to the best usual kernel in one of them (waves). None of the 31 usual kernels has a direction; with such ones added there is no lead over the best chosen kernel, only of learning on top of it (`VERIFICATION.md` V9). A second reading is worth more than twice the experience in two of four (V41). Rereading converges: 0.13, 0.07, then 0.02 and 0.01.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| experience with functions that never return makes a better learner | SUPPORTED | +0.843 [+0.726, +0.961] | 12 |
| more experience, better learner | SUPPORTED | +0.239 [+0.210, +0.268] | 12 |
| it is knowledge of this domain | SUPPORTED | +0.901 [+0.784, +1.019] | 12 |
| the answers must be true | SUPPORTED | +0.752 [+0.657, +0.848] | 12 |
| beats the best of 31 usual kernels | SUPPORTED | +0.183 [+0.146, +0.220] | 12 |
| learning improves on the best usual kernel | SUPPORTED | +0.325 [+0.305, +0.344] | 12 |
| beats the best usual kernel picked for each task | SUPPORTED | +0.212 [+0.172, +0.252] | 12 |
| experience in four other domains helps in a new one | INCONCLUSIVE | +0.083 [-0.004, +0.171] | 12 |
| no harm where the given ones were right | SUPPORTED | +0.020 [-0.004, +0.044] | 12 |
| a better learner learns more from the same experience | SUPPORTED | +0.127 [+0.102, +0.152] | 12 |
| and once more | SUPPORTED | +0.071 [+0.043, +0.099] | 12 |
| a second reading is worth more than twice the experience | SUPPORTED | +0.045 [+0.018, +0.073] | 12 |
| the reader must know the domain | SUPPORTED | +0.107 [+0.079, +0.135] | 12 |

## A third level: a new kind of domain after a life in others (WS4, 8, 9)

Functions of two inputs; five kinds of domains, their form, the mixture and its estimation were written by Claude. The person's kernels were written with the new kinds in view, which favours them.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| experience with other kinds of domains makes a new kind cheaper to learn | NOT TESTED | families_waves_1003 does not exist |  |
| two tasks are worth more than sixteen without that experience | NOT TESTED | families_waves_1003 does not exist |  |
| finding the mixture beats expecting the average | NOT TESTED | families_waves_1003 does not exist |  |
| the old answers must be true | NOT TESTED | families_waves_1003 does not exist |  |
| more old domains, better learner of new ones | NOT TESTED | families_waves_1003 does not exist |  |
| no harm after 64 tasks | NOT TESTED | families_waves_1003 does not exist |  |
| as good as a person's 99 kernels | NOT TESTED | families_waves_1003 does not exist |  |

## Discoveries made possible by learned expectations (WS4, 6, 7, 9)

Same given form of functions as above; how operations are found and stored was written by Claude.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| experience without any returning function lets it find what its ancestor cannot | NOT TESTED | growing_plaids_1003 does not exist |  |
| and solve new tasks its ancestor cannot | NOT TESTED | growing_plaids_1003 does not exist |  |
| experience in another domain does not | NOT TESTED | growing_plaids_1003 does not exist |  |
| experience with false answers does not | NOT TESTED | growing_plaids_1003 does not exist |  |
| it finds more than with the best usual kernel | NOT TESTED | growing_plaids_1003 does not exist |  |

## Investigations of real network training (WS1, 5, 8, 9)

88 targets; every outcome is a real training from a fresh start, looked up for whoever asks for it. Set of 256 rules, list builder and rule of choice were written by Claude. The first claim rests on convolutional networks (0.40); without them it would fail (0.030): for real tables and recurrent networks the interval over targets reaches zero (V39). 'Improves how it investigates' compares equal numbers of trainings, but the better chooser has seen more of them; the family below separates the two.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| experience with made-up problems makes investigations of unfamiliar networks cheaper | SUPPORTED | +0.152 [+0.133, +0.171] | 12 youths |
| choosing its own experiments teaches it more than random ones | SUPPORTED | +0.086 [+0.040, +0.131] | 12 youths |
| the outcomes must be true | SUPPORTED | +0.263 [+0.163, +0.363] | 12 youths |
| it still improves after 48 targets | SUPPORTED | +0.046 [+0.023, +0.070] | 12 youths |
| what it learns improves how it investigates | SUPPORTED | +0.041 [+0.002, +0.080] | 12 youths |
| as good as a person's plan for the same number of trainings | SUPPORTED | -0.016 [-0.038, +0.007] | 12 youths |
| adapting to the outcomes on the target beats its fixed list | UNSUPPORTED | +0.003 [-0.009, +0.016] | 12 youths |

## Does research on real training improve itself from generation to generation? (WS9)

Recursive improvement is claimed only if the second, third and fourth claim hold together (`PREREG_HEIRS.md`): a descendant has seen more trainings than its frozen ancestor.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| the third descendant's experiments teach more than random ones | SUPPORTED | +0.047 [+0.034, +0.059] | 12 youths |
| more than its frozen ancestor's | UNSUPPORTED | +0.005 [-0.004, +0.015] | 12 youths |
| more than an ancestor's with as many trainings | UNSUPPORTED | -0.003 [-0.009, +0.003] | 12 youths |
| experience it chose itself makes a better chooser than as much random experience | UNSUPPORTED | -0.004 [-0.017, +0.009] | 12 youths |
| every generation is better than the one before | UNSUPPORTED | -0.001 [-0.010, +0.007] | 12 youths |
| there is still something to gain | SUPPORTED | +0.026 [+0.021, +0.031] | 12 youths |

## Networks written by a network (WS2, 3, 10)

Invented mechanisms and real tables, 8 and 32 labelled rows. The strongest conventional learner is a tuned mixture of all of them (V37). Costs: processor time for 128 problems on a machine shared by several jobs; the network answers them in one batch, the conventional learners one after another, and the practice of the writer (hours) is not in it. Blind: a network trained without the rows; it shows what is possible without evidence, not what the seeing one uses.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| at 8 rows as good as the strongest conventional learner | SUPPORTED | +0.002 [+0.001, +0.003] | 4 seeds |
| at 8 rows better than the strongest conventional learner | UNSUPPORTED | +0.002 [+0.001, +0.003] | 4 seeds |
| at 32 rows as good as the strongest conventional learner | UNSUPPORTED | -0.032 [-0.033, -0.031] | 4 seeds |
| reading the evidence matters | SUPPORTED | +0.032 [+0.031, +0.033] | 4 seeds |
| a new problem costs 20 times less computation | SUPPORTED | +182.400 [+103.900, +320.500] | 3 |

## Experiments whose value shows later, with products of action and situation (WS5)

The repair was found on development seeds after the family above had failed (V30, V36); only the fresh seeds count.

| Claim | Result | Mean difference, 95% interval | Units |
|---|---|---|---|
| learned plan beats the best one-step plan | NOT TESTED | twins_bound7_16 does not exist |  |
| products of action and situation are what it took | NOT TESTED | twins_bound7_16 does not exist |  |
| as many weights with sums do not do it | NOT TESTED | twins_bound7_16 does not exist |  |
| needs complete returns | NOT TESTED | twins_bound7_16 does not exist |  |
| needs true outcomes | NOT TESTED | twins_bound7_16 does not exist |  |
| does not gamble when the sign is missing | NOT TESTED | twins_nocluebound7_15 does not exist |  |

