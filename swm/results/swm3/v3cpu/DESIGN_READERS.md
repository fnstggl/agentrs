# Memory pays when evidence is judged sharply: the exact chance of the labels under a recalled number (`readers.py`, `sharp.py`; written 08:35 UTC 2026-12-30, practice running, nothing registered)

## The six questions

1. **What exactly is missing?** In the formulas of physics the learner's own memory leads the strongest conventional learner by .05 to .12 (`DESIGN_FORMULAS.md`), but memories of alien computations and nets nobody taught do nearly as well (own over alien +.013 to +.065), and a person's primitives do better. Yet with the asked formula *in* memory the right one had only .24, .68, .80 of the belief at 16, 32, 64 labels. The memory has the answer and the labels do not find it. Told the true number, the ordinary reader loses .62, .47, .31 at 16, 32, 64 labels where .22 is the floor: a label is used badly even when nothing has to be found.
2. **Two explanations.** *(a) The likelihood is the missing computation:* a smooth surface over the number, fitted by squares, is a blunt judge; the exact chance of the labels singles out the right computation with far fewer of them, and then *what is in memory* decides. *(b) The library is the limit:* more or richer computations are needed; a sharper judge helps every memory alike.
3. **What each foretells.** (a) the lead of the own memory over alien, untaught and a person's primitives grows by the change of the reader alone; (b) it stays, and a richer library lowers the loss under the old reader.
4. **Mechanism.** The classes lie along the recalled number one after another, each on one stretch with blurred borders; borders, order, names and blur are summed out exactly (all subsets of classes from the left, 24 places for a border, six blurs). The usual blur and the usual edits are counted over the life. Nothing is fitted to the labels. A hypothesis: a stored computation, columns for its inputs or none, perhaps a share of one more column added.
5. **Controls.** The same reader, search and trust with alien computations, untaught nets, a person's sixteen primitives; the same memory with the smooth reader; the true formulas (privileged). **The conventional rival gets what the reader knows:** a fifth part, small nets with one ordered number before the classes, and a trust learned in the same life.
6. **Falsifier.** The lead of the own memory over alien and untaught ones is no larger with the sharp reader than with the smooth one.

**What is built in by me and not learned:** that classes are stretches of one number, the kinds of edits, the search. In this world that is true, so it is a gift to every arm that has it, and all but the smooth one have it. Learned: the computations, their use, the blur, the trust.
**A gift removed first:** until now I cut the classes into equal sizes. With curves remembered from other problems a told number then lost .245 at 16 labels, which says more about my cutting than about physics. From here on the sizes are drawn anew for every problem (`cuts="varied"`, none under a twelfth).

## Room, true number told (41 formulas of volume I, sizes varied)

| labels | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| ordinary reader | 1.014 | .838 | .621 | .467 | .310 | .268 |
| stretches summed out exactly | .630 | .438 | .311 | .262 | .237 | .223 |

(b) was tried by controlled replacement (10 formulas, smooth reader, equals taken out): true formulas .665 and .497 at 32 and 64 labels, a person's primitives .671 and .524, both together .667 and .498, a person's primitives inside each other (407 more) .718 and .513, everything .717 and .500. A richer library does not lower the loss. The habit of reuse gave nothing either (-.003 to +.001, three lives).

## Practice on volume I (09:18 UTC 2026-12-30)

**Screen** (21 formulas, 41 computations in memory, forecasts of the memory alone, loss at 16, 32, 64 labels): conventional 1.052, .926, .755; own .740, .532, .446; own without equals .902, .599, .509; alien .874, .713, .630; untaught .898, .690, .577; a person's primitives .791, .614, .532; own with the smooth reader 1.272, .812, .571.
**Lives** (three, formulas 11 to 41, every formula met once, 28 of 31 without an equal in memory, trust learned in the life; lead at 16, 32, 64, 128 labels):

| own memory over | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| conventional learner (five parts) | +.181 [.128, .234] | +.234 [.181, .288] | +.194 [.154, .233] | +.104 [.080, .127] |
| alien memory | +.013 [-.014, .039] | +.050 [.024, .076] | +.046 [.029, .064] | +.041 [.029, .053] |
| untaught nets | +.023 [.002, .043] | +.053 [.030, .076] | +.051 [.032, .069] | +.038 [.024, .052] |
| the same memory, smooth reader | +.148 [.103, .192] | +.188 [.143, .232] | +.085 [.062, .108] | +.006 [-.010, .021] |
| its first ten formulas | +.022 [.009, .035] | +.034 [.013, .055] | +.033 [.014, .052] | +.030 [.019, .042] |
| **a person's primitives** | -.044 [-.092, .003] | **-.034 [-.056, -.011]** | -.019 [-.039, .001] | -.011 |

**Read honestly.** Most of the lead over the conventional learner is the reader and the form, which I built and which works with nets nobody taught. What the learner *found* is worth about .05, growing with the book, and is still less than what a person writes down in sixteen lines; the true formulas are .03 to .05 better than the found ones, so the found ones are not exact enough. **Positive learning with declining relative performance** after 32 labels over the conventional learner.
**One encounter** (second pass, first 7 formulas only): own .882, .592, .496, .431 at 16, 32, 64, 128 labels, conventional 1.011, .898, .768, .641, alien 1.014, .837, .712, .623.
**Dropped:** counting how computations and blurs were used (-.003 to +.005, six lives).
**Ranges moved** (every input on a range of its own; found computations need other units; 16 formulas, memory alone): own .680, .469, .404, without equals .706, .513, .433, alien .788, .544, .447, conventional .928, .777, .660: the lead over alien is smaller.

## Registration (`book1`, written 09:18 UTC 2026-12-30, before the salt is made; the salt is secret and made after this commit)

**Question.** In a book of physics nobody here wrote, do computations the learner itself found in earlier formulas make later formulas cheaper to learn, also formulas without an equal in the past, and is the judging of evidence what decided it?
**Lives.** `formulas_life.py live SALT`: lives 0 to 2 through all three volumes, 74 formulas in the order of the book, each met once (forecast from its first 16, 24, 32, 64, 128 labels, then lived with 1,024 labels, then its number is found and stored), then each once more as another problem, when nothing is learned any more. Class sizes drawn anew for every problem, ranges as in the public list. Life 3: the same with moved ranges, read apart, always reported, no statement.
**Units:** the 33 formulas of volumes II and III, averaged over the three lives, 95% t interval. No learner with a memory has seen them; the conventional learner has (`DESIGN_FORMULAS.md`).
**Statements** (every lower bound above zero):
1. *The memory pays:* own memory over the strongest conventional learner (five parts, among them nets with one ordered number), both with a trust learned in the same life, at 16, 32, 64, 128 labels.
2. *What was found, not the form:* over a memory of alien computations and over nets nobody taught, same reader, search and trust, at 32, 64, 128.
3. *Without an equal:* with every formula that orders rows like the asked one (likeness above .99) taken out of memory, over the conventional learner, alien and untaught at 32 and 64.
4. *It grows:* over the memory of the first ten formulas at 32 and 64.
5. *The reader decides:* the same memory with the sharp reader over the smooth one at 16, 32, 64.
6. *Once is enough:* the second time, over the conventional learner at 16, 32, 64, 128, and at 32 labels fewer than a third of the labels the conventional learner needs for the same loss (lower bound of the factor above 3).
**Always reported:** a person's primitives and the true formulas as memory, a memory found with 256 labels a formula, the change of the lead between sizes (declining relative performance is said), what the reader does to the worth of what was found (own over alien, sharp less smooth: the falsifier of the design), every formula, likeness to the nearest one, the whole bill in labels.
**Expected:** 1 +.18, +.22, +.18, +.10; 2 +.04 to +.06; 3 +.03 to +.05; 4 +.03; 5 +.15, +.18, +.08; 6 +.13 to +.30; a person's primitives a little better than the own memory at few labels.
**What it would not show:** learning of the form (stretches, edits, search are mine), inputs whose ranges move, answers that are not cuts of one number, lower total cost.

### After the registration, before any score was read (09:32 UTC 2026-12-30)

- **Start.** Salt made 09:22:34 after commit b85fd7501, frozen clone of that commit. The first start at 09:22 died at the first problem in all four lives: the clone lacked four files with the settings of the tuned mixture (`runs/{crowd,classic}_mech_{32,128}.json`, made on 2026-12-28, not in git). Copied in unchanged, started again at 09:23 with the same salt; no score had been written. sha256 of the salt file begins 951501f3c5a4328c.
- **A review I had not read.** R000098 (F147, published 08:54) asks to part familiar orderings from new ones *before* the joint test. My poll had not fetched the supervisor's branch since 04:59 (a call with a short waiting time was ended before its first fetch), so `book1` was registered and started without it. The run goes on as registered; its statements do not change.
- **Added to the reading, no statement:** order families (`formulas.families`: likeness above .99 up to the order of the inputs and reversal, chains joined). Of the 33 formulas six have their ordering in volume I: II.34.2, II.34.11, II.38.3 and II.4.23 exactly, III.15.14 and II.10.9 nearly. **27 formulas are left, each a family of its own.** Told: own and own without equals over conventional, alien, untaught and a person's primitives, on the 27 and on the six.
- **Rule for the words, written now:** "computations not met before are learned with fewer labels" is said only if the own memory leads conventional, alien and untaught at 32 *and* 64 labels on the 27, every lower bound above zero. Otherwise the result is called recall of known orderings, or form, or reader.
- **What this run cannot answer** (F147 as well): one graph locked at 16 labels and refitted, its new part cut and restored, a restart with the same work, bought labels. These are practised on volume I first and belong to the joint test.

### Two faults of the running learner, found before any score was read (09:46 UTC 2026-12-30)

1. **R000099 (F150):** from 64 labels on only the best 40 computations are looked at again (24 at 128), but the list was shared by the arms of one memory. "Own, no equal", "own, volume I" and "own, first ten" could bring computations into the list of "own" that its own cap had left out. "Own" therefore looks at more than the alien memory does at 64 and 128 labels.
2. **Found by me while checking 1, and worse:** a computation left out at 64 labels keeps its score from 32. Scores fall with every label, so at 128 labels the ones left out stand *above* the best. With 64 or more computations in memory all 24 places go to them. Shown on a scripted case in the frozen code: a, best at every number of labels, is missing at 128.

**What they touch in `book1`:** nothing at 16, 24 and 32 labels. At 64 fault 1 (in favour of "own"; alien has no other arms). At 128 both; fault 2 hurts every growing memory (own, alien, untaught, true formulas, 256 labels) in volumes II and III and all of them in the second pass, not a person's sixteen. Practice on volume I could not show it: never more than 41 computations.
**Decision, scores unread:** the run goes on as registered and is reported as registered, with this note. Statements 1, 2 and 6 name 128 labels and are read as they stand; if one fails only at 128, the fault is named as a possible reason and nothing is upgraded. No reading at 128 labels from this run is called clean, and none at 64 between own and alien without the sensitivity check.
**Repair** (`book.Belief`): every arm has its own shortlist, starts, random draws and count of work; what was left out ranks behind everything looked at with more labels. Two tests, both fail on the frozen code. The clean reading is BOOK1: new draws of the same 33 formulas, repaired learner, frozen before the scores of `book1` are read.

**Size of the two faults** (10:32 UTC 2026-12-30, 13 formulas of volume I, new draws, frozen against repaired code, `dev/list_faults_sensitivity.npz`; scores of `book1` still unread): the shared list (F150) changes the loss of "own" by less than .0005 at 64 and 128 labels with 41 computations. The stale scores cost **.154 [.048, .260] at 128 labels** with 82 computations and nothing with 41; at 64 the repaired code is .011 [-.006, .029] better (other random draws). So in `book1` readings at 128 labels are spoiled for every growing memory in volumes II and III, those at 64 are not.
