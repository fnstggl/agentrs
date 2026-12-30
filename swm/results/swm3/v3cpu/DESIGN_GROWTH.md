# Does each discovery make the next one cheaper? (`growth.py`; written 12:46 UTC 2026-12-30, before anything was run)

## The six questions

1. **What is missing?** V106 shows that a language learned from 31 own finds beats the same from alien finds. It does not show that the learner *gets better with every discovery*, nor that it is the discoveries: more practice on a few laws might bend the curves as well (AR31-02 asks for equal practice, memory and cost).
2. **Two explanations.** *(a) Discoveries add up:* each new law shows another use of the shared scales, bends and habits; the more different laws, the cheaper the next. *(b) A few examples are enough:* the logarithm is found from the first multiplications, all later finds are redundant; the gain is a constant.
3. **What each foretells for new families.** (a) loss falls from 4 to 8 to 16 to 28 own finds, and 28 finds of 28 laws beat 28 finds of 4 laws. (b) own is flat after 4 to 8, and "again" does as well.
4. **Mechanism.** Unchanged: `chains.learned` (describe on imagined rows, bend the shared curves, count). Same random start for all arms of a life, same rounds, same search afterwards.
5. **Controls.** Alien finds in the same number, with as many inputs (a language that fits other things); the same first four laws in seven draws each (equal labels, equal finds, equal work); untaught curves; a person's language. Whole families are left out of a life before they are asked.
6. **Cheapest falsifier.** 28 own finds are not better than 4 (lower bound above zero at 32 labels), or not better than 28 finds of four laws. Then explanation (b): no growth is claimed and more discoveries of this kind are not worth their labels.

**Four lives, volume I, a quarter of the families asked in each.** Reading by families. Mixture first, one graph locked at 16 beside it. One practice draw first; if the falsifier does not strike, a registered run on formulas of volumes II and III with languages from volume I, a new salt and at least two orders of life.

**My expectation:** own falls between 4 and 16 and is flat after; over "again" +.03 to +.06 at 32 labels; chance that the falsifier strikes: one in three.

**Not recursion** (added 13:37 UTC 2026-12-30, review R000105 agrees): this varies the experience of one fixed procedure. It cannot support AR31-02, which needs descendants made by a changed procedure, on fresh tasks, at equal practice, memory and cost.

**Two controls more** (added 16:03 UTC 2026-12-30, while the finds are being made and before any formula is asked; from the independent check of BOOK1): *counted* = a person's curves, how usual every choice is learned from the same own finds. The person's language had flat counts so far, the learner's had learned ones: not equal terms. *Flat* = the learner's curves with flat counts. If "counted" does as well as own, the invented curves add nothing over written ones and what experience gives is habit; if "flat" does as well as own, the habit adds nothing. **Expectation:** counted ahead of person by .02 to .04, own level with counted.

## Outcome of the practice run (read once, 17:59 UTC 2026-12-30, `GROWTH_p1.json`; 41 formulas, 38 families)

**The falsifier strikes: no growth is claimed.** 28 own finds over 4: +.017 [-.005, .040], **+.003 [-.047, .054]**, +.018 [-.015, .050] at 16, 32, 64 labels; over 28 finds of the same four laws: +.004, **-.002 [-.038, .035]**, +.018 [-.024, .060]. Explanation (b): the logarithm and a few bends are found from the first problems, everything after is nearly redundant. One graph locked and read at 64: the same picture (+.018 [-.016, .051], +.026 [-.018, .070]).

**What experience is worth here** (28 finds, 64 labels): over plain columns +.082 [.025, .140], one graph +.068 [.010, .126]; over alien +.042 [-.002, .085], one graph +.054 [.011, .097]; nothing over plain columns at 16 and 32 (-.002, +.009). A person's language: level at every number of labels (+.006 at 64), with its counts learned as well (+.006). Counts on the learner's curves (own over flat): +.023 [.002, .045] at 64.

**My expectation was wrong in the one point that mattered** (over "again" +.03 to +.06 at 32: it is zero). Part B of `DESIGN_ELSEWHERE.md` runs as registered; for its B3 I now expect failure (1 in 5 instead of 4 in 10). No statement or bound is changed.
