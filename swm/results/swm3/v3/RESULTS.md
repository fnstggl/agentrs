# Results of v3 on the A40: what stands

Development results on synthetic problems with 2048 labelled rows. Lower is better. Nothing here is registered; the sealed mechanisms have not been opened. "New" means four families of mechanisms nobody practised on (*twohop, select, order, waves*), "known" the eleven of practice. **All intervals: 95%, t over 8 blocks of consecutive problems** (12 blocks where marked). One training seed of everything that is trained. Recomputed from the raw records by an independent agent at about 22:10 UTC on 2026-12-28; its corrections are in this version. History, rules written before each run and errata: `LEDGER.md`; records: `RESULTS.jsonl`.

## 1. Absolute quality on repaired worlds (96 + 96 fresh targets, seed 101, about equal operations; round 23, rule written before)

| Learner | new | known |
|---|---|---|
| *always*: graph search from found first graphs, tuned rule, four graphs | .413 | **.288** |
| the same from the old first graphs | .429 | .304 |
| One small transformer (width 24, depth 2), chosen on practice, 12 trainings averaged (70% of our operations) | **.413** | .383 |
| Conventional plan for our purse | .419 | .375 |

- **New mechanisms: no gain.** Ours over the averaged transformers -.000 [-.026, .026], over the plan +.005 [-.014, .024]. The hope that the faulty problems had hidden a gain is refuted and dropped.
- **Known mechanisms: a gain in absolute quality at equal operations a target:** +.096 [.053, .138] over the averaged transformers, +.087 [.033, .141] over the plan. The first graphs come from research on practice problems of the same mechanisms (its cost is not in the table), and the older set of graphs shows it too (+.080, +.071): it is knowledge of these mechanisms, not a better way to learn.
- The found first graphs over the old ones: +.016 [-.002, .033] new, +.016 [-.000, .033] known. Not established.
- The supervisor recomputed the main contrasts from the published records and gets the same numbers (R000048: -.00017 [-.02598, .02564] new, +.09593 [.05343, .13843] known).

## 1c. Few rows: reading directly against ordinary learners (512 + 512 problems, seed 5, round 24, rule written before; the first 64 + 64 had been seen in a trial)

Loss, lower is better. The blend was put together on practice problems from solved library, kernel, trees, boosting and small networks.

| New mechanisms | 8 rows | 32 rows | 128 rows |
|---|---|---|---|
| Ordinary blend | .999 | .889 | **.745** |
| Our reader (`rdA3`), one thought, no trial | **.965** | .878 | .788 |
| Reader and solved library, one fitted weight | .963 | **.867** | .757 |
| Reader over the blend | +.033 [.023, .043] | +.011 [.002, .020] | **-.043 [-.051, -.035]** |

- **On these four development mechanisms**, which share the input generator of practice, the reader is ahead of the ordinary blend at 8 rows (three of four families, 63% of the problems) and behind at 128. *A second audit (05:03 UTC, code and rivals):* no leak was found, but the blend could not hedge towards even odds; once it may, **the lead at 8 rows is about +.02** (+.023 [.014, .033]), most of it from *select*. **At 32 rows reading alone is only suggestive** (corrected 04:35 UTC after an independent recomputation; an earlier version called it a gain): +.011 comes from a minority of large wins (it wins 48% of the problems, median .000), holds in two of four families, is +.004 (p .44) without *select*, and does not survive a correction for the number of comparisons (Holm p .069).
- **The reader beside the solved library, one weight fitted on practice, is ahead at 32 rows: +.022 [.014, .029]**, in all four families, Holm-safe. With a weight of the problem's own ("by evidence") the pair is level with the blend at 128 rows (-.001 [-.004, .003]); with one weight it is behind (-.012).
- With the family as the unit (four of them) no lead over the blend has a lower bound above zero (8 rows [-.034, .105]; 32 rows, with library, [-.006, .051]). Nothing here is a statement about new mechanisms in general; the four sealed families are for that.
- No rival here learned from other problems. The lead shows what practice is worth, not this architecture (round 35 compares architectures with the same practice).
- On known mechanisms ahead everywhere: +.065, +.098 [.084, .113], +.062 [.052, .072].
- **More practice helps, more variety does not** (rule (b)): 4000 further steps on the same eleven kinds +.019 [.014, .024] at 32 and +.020 [.017, .024] at 128 rows on new mechanisms; half random programs instead: +.003 [-.003, .008] and +.004 [-.000, .009] over that, and worse on known ones.
- *Scope:* four development mechanisms, one training run. The reader's practice (about 2.8 million problems) is paid once and is not in these numbers; a thought costs 3.3 GFLOP at 32 rows and about 9 with answers to 256 questions, the library with the same answers 1.8. The blend the practice chose holds only library and small networks (.85 and .15 at 32 rows). Nothing here is recursion.

## 1a. What carries over from a solved problem (few rows; rounds 26, 27, 29; 192 groups, fresh laws)

| A law that reads one other column than before; 16 rows bought where it changed | loss |
|---|---|
| Learned anew from the rows | 1.018 |
| The old function, every renaming or merging of its classes weighed by the rows | .883 |
| The right columns handed over, fresh weights | .833 |
| **The old function kept, every exchange of one input weighed by the rows** | **.433** |
| The same, right exchange handed over | .404 |

- **Reusing the function is worth most:** +.450 [.416, .484] over the best change of outputs. The CPU worker found the same independently (+.326). This is ordinary inference over a list; no learner is credited.
- **The wiring alone is worth something too, if it is right or if there are enough rows** (corrected after R000049; an earlier version of this page said "not the wiring", which was too strong): handed over with fresh weights +.049 [.012, .087] at 16 rows; found by weighing with fresh weights -.014 [-.054, .026] at 16 rows, +.057 [.028, .087] at 24 (the last one exploratory).
- **The order of two inputs that are both used** (operations known, readout learned anew from 32 rows): on the CPU worker's sealed packet V4 the right order beats the donor's by +.365 [.328, .401]. Two effects are in that number (R000050). Separated on 192 groups of my own at the same fitted weights: only the questions rerouted, +.427 [.279, .574] where the law changed and exactly 0 elsewhere; only the fitted rows aligned, +.189 [.108, .270] on the unchanged side. The four orders are listed, no learner.

## 1b. The first comparison (old worlds, 64 + 64 targets, seed 61): superseded by section 1

| Learner | new | known | operations a target (10^12) |
|---|---|---|---|
| Conventional portfolio tuned on practice (transformers and one dense network), its four best picks (`usu1`) | **.434** | .308 | 13.5 / 14.3 |
| *always* with another rule and a reader that allows random answers (`are8`) | .452 | .284 | .24 |
| *always*: graph search from found first graphs, tuned rule, four graphs (`are6`) | .457 | **.282** | .24 |
| One small transformer, first of the plan (`usu3`) | .467 | .375 | **.057** (one trial, one training) |
| Graph and learning rule searched together, four graphs (`are6`) | .475 | .314 | .24 |
| Conventional plan for our purse, one learner chosen of several tried (`usu3`) | .483 | .359 | .21 |
| Graph search with the ordinary rule of all earlier v3 rounds, four graphs (`are6`) | .501 | .346 | .24 |

- **New mechanisms: no gain in absolute quality.** *always* is not shown to be ahead of the conventional plan for the same purse (+.026 [-.005, .057]), **nor of one small transformer that uses a quarter of its operations** (+.011 [-.013, .034]). The search of all earlier v3 rounds is behind that transformer by .033 [.005, .062]. The large portfolio, at 56 times our operations, is ahead of that earlier search (+.067 [.031, .103]) and ahead of or level with *always* (+.023 [-.010, .057]).
- **Much of our number is averaging:** *always* deploys four learners, the plan of `usu3` one. The first member of *always* alone has .519, the small transformer .467.
- **Known mechanisms:** ahead at the same operations a target (+.077 [.028, .125] over the plan, +.093 [.046, .141] over the small transformer), level with the large portfolio at a sixtieth of its operations (+.026 [-.011, .063]). **This counts only what a target costs.** The first graphs came from research on 1024 practice problems and trials on 96 more, about 138 x 10^12 operations; the rival was tuned on 32 practice problems, about 53 x 10^12 (estimate).
- *always* is the best of four arms of `are6`; its learning rule was the best of 40 on 32 practice problems, chosen by the engineer (me). It is not a discovery of the system.
- The bound from random labels is about .15 to .17 on new mechanisms. Everybody is far from it.

- **Fault in the test problems (found 22:33 UTC):** in *order* (a quarter of "new") 28% and in *prototypes* 48% of the labels are decided by a number that has nothing to do with the mechanism. The comparisons above are still comparisons on equal targets, but "new" is partly not what it says. The worlds are repaired and the main comparison was repeated on fresh targets with a stronger rival: section 1. No claim rests on this table.

## 2. What the system's own parts add

| Part | Effect, new mechanisms | Measured on | Status |
|---|---|---|---|
| First graphs found by research on other practice problems, against the old 64 (`are2`) | +.038 [.011, .065]; known +.024 [.007, .041] | paid loop, 64 targets, seed 21, old rule | seen once, with one memory; never repeated. The rule written before asked for a gain over *kept* graphs too: not met |
| Found against merely kept graphs | - | paid loop | withdrawn (fault in the control) |
| Search of graph and rule together, against rule alone (`are6`) | -.000 [-.005, .005] | paid loop | no effect |
| Investigator that reads outcomes, against its trained blind twin (round 10) | .000 [-.002, .002] | recorded pools, 128 problems, 12 blocks | reading adds nothing. Both are better than chance on these pools (+.010 [.005, .014]) |
| Decider found by its own loop, against evolution (`are1`) | -.025 [-.053, .004] | paid loop | closed |
| Editor that writes from errors, taught by forecasts (`are5`) | -.012 [-.024, .001] | paid loop, seed 47; never run on known | closed |
| Choosing the kind of graph from a few paid outcomes (`chg0`) | -.006 [-.015, .003] | replay of a fixed table, 128 problems | closed |
| Weights carried from one practice problem chosen by chance (`sta0`) | -.010 [-.037, .018]; **known -.014 [-.026, -.001], harm** | 64 fixed graphs, no search | closed for this way of carrying |
| Different structures in the mixture, against one graph trained four times (`edi0`, F91) | +.001 [-.003, .005]; known +.002 | paid loop, 128 + 128 targets | no effect: the mixture gains by repeated training |
| Edits, against the unedited first graphs with the whole purse (`edi0`) | +.011 [-.0005, .023]; known +.014 [.007, .021] | same | rule not met on new |
| Invented operations put into a slot of a fixed search (packet S1, judged by the CPU worker) | over blind +.020 [-.008, .048], over random +.007 [-.014, .027] | 16 histories, 64 recipients | no advantage; the retained state adds +.014 [-.010, .038] |
| Reader with a share of random answers, and two other steps of the rule (`are8`) | +.005 [-.006, .016] | paid loop | rule not met |

**No trained investigator beats plain evolution in this loop, and no recursive improvement of the integrated investigator has been shown.** The registered weak recursion of v2 ended with "no recursive improvement"; the registered main one is running and unread.

## 3. Evidence, starts and finding the graph are not the limit at 2048 rows

- Labels chosen by the disagreement of four learners: -.005 [-.016, .006] and +.003 [-.004, .011] over labels by chance (`qry0`); 8192 rows instead of 2048: +.031.
- With the mechanism's own formula (privileged, `frm1`), a start at the true numbers ends where a start by chance ends for *select* and *order*; for *waves* it reaches .200 instead of .424.
- With the right graphs handed over (privileged, `lim0`): right over wrong +.001 [-.014, .015]; longer training for the ordinary loop -.000 [-.013, .012]. Without *order*, whose labels were partly random (section 1): -.003 [-.009, .002] on the other 48 problems.
- **Consequence:** no new investigator work at 2048 rows. The work moved to 8 to 128 rows, where a learned reader and the graphs solved exactly differ by a lot.

- **At few rows too** (privileged, `few0`, 192 new targets, exact solver): the true graphs beside the library of 154 add .000 at 32 and 128 rows, four times as many chance graphs +.002 and +.005. With random numbers inside, the true wiring is no better set of features than the library has. The best graph of the library for each problem, chosen with 128 private answers and solved again, would save .0145 [.005, .025] at 32 rows: little, and only an upper bound.

## 4. Open

- Few rows: does a reader carry over to new mechanisms if it practises on random programs? (`rdA3`, `rdB3`, round 24, running)
- Does practice teach the core to revise a broken prior from paid replies? (`rv1`, `rv1b`, round 27, F93 and F94, running; then the CPU worker's packet V1)
