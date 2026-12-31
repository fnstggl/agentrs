# A language learned from paid labels alone (`direct.py`; written 17:21 UTC 2026-12-30, before any comparison was read; one life is being trained to see whether the climb works at all)

## The six questions

1. **What is missing?** A discovery is expensive. The learner pays 1,024 labels a problem to fit a net, and only then describes the net in its language. So experience helps later problems, but the *finds themselves never become cheaper*, and the evidence of all problems is never used together. The told form also shows that the shared curves are imprecise (a product of powers is told at .55 instead of .30, V108).
2. **Two explanations.** *(a) The cost is the net's:* it has to build a function from nothing every time. Shared curves are few numbers; the labels of many problems together determine them, 128 a problem are enough. *(b) The cost is real:* with 128 labels and curves nobody has learned, the search finds wrong expressions, the climb then fits the curves to these, and the error confirms itself.
3. **What each foretells.** (a) from 128 labels a problem the language is as good as from 1,024, on formulas of families the life never met. (b) it is clearly worse, near plain columns, and *more rounds do not help*.
4. **Mechanism.** In turns: search by the exact chance of every problem's labels; the shared curves uphill on the exact chance of all labels together (borders, names, blur of every problem summed out; two neighbouring places of the table in proportion, so that there is a slope); count the choices. No net, no imagined answers, no formula. Same random start as the find route.
5. **Controls.** *Equal labels:* the find route with nets on the same 128 labels a problem. *More labels:* the find route with 1,024 (`growth.py`, own at 28 finds). *Other experience:* the same climb on 28 alien problems. *No experience:* plain columns. A person's language beside them.
6. **Cheapest falsifier.** Direct at 128 loses more than .03 at 64 labels against the find route at 1,024, or is not better than the find route at 128. Then explanation (b), and discovery is not cheaper this way.

**Where:** the four lives of `growth_p1` (volume I, practice), the same asked problems, families never met; intervals over families. **If it holds:** the closed test is `elsewhere.py` with a new salt.

**My expectation:** direct at 128 level with the find route at 1,024 within .02 (6 in 10), ahead of the find route at 128 by .05 or more (8 in 10). Main risk: cold start.

## Changed before any comparison was run (17:59 UTC 2026-12-30)

`growth_p1` shows that **four finds are as good as 28**. Four finds cost 4,096 labels, 28 problems of 128 cost 3,584: *the equal-label rival is own at 4 finds*, not only the nets on 128 labels, and "eight times cheaper than 28 finds" would be an empty sentence. New arm **direct at 32 labels a problem** (896 labels in all); the alien arm is left out (its lesson is known, +.04). Seen until now: the training curve of one life and, on its ten asked formulas, direct 128 level with own 28 (.402 and .401 at 64 labels).

**Claim that remains possible:** a language as good as from four full finds for *a quarter* of their labels. **Falsifier:** direct at 896 labels is worse than own at 4 finds by .03 or more at 64 labels, or not better than plain columns there. **Expectation:** direct 128 level with own 4 (7 in 10); direct 32 within .03 of it (4 in 10).

## Outcome (practice, read once, 21:54 UTC 2026-12-30, `DIRECT_p1.json`, 41 formulas, 38 families, families left out of the language they are asked in)

| loss at 16, 32, 64 labels | labels paid for the language | |
| --- | --- | --- |
| **direct, 32 labels a problem** | **896** | .903, .742, .585 |
| direct, 128 labels a problem | 3,584 | .901, .743, .575 |
| short (the find route on nets of 128 labels) | 3,584 | .977, .814, .645 |
| own, 4 full finds | 4,096 | .930, .764, .606 |
| own, 28 full finds | 28,672 | .913, .761, .588 |
| plain columns | 0 | .911, .770, .670 |

**The falsifier does not strike:** direct 32 over own at four finds +.027, +.022, **+.021 [-.016, .057]**, over plain columns +.008, +.028, **+.085 [.024, .147]**; in one locked graph over own 4 +.036 [.001, .071], +.004, +.013, over plain columns +.016, +.024, +.063 [-.003, .130]. The old route on the same few labels does not work (+.060 [.018, .103] behind at 64). 128 instead of 32 labels a problem add nothing sure (+.010 [-.011, .030]).
**What it says:** many problems with few labels each are a better school than few problems known well: 28 times 32 labels for the price of less than one find. The net in between was the waste.
**Limits:** practice on volume I; the curve route was chosen after a look at one of the four lives; 28 different laws were needed for it (four laws of 32 labels not tried); climbing costs about 20 minutes of one core a life.

# School: how much does each further problem teach, when every label is counted? (`school.py`, written 21:57 UTC 2026-12-30, before it ran)

**Question.** V109 says more finds do not help, but a find cost 1,024 labels and four of them already hold what this language can hold. With 32 labels a problem the first four know little: here, if anywhere, *a learner can be seen to get better at learning with every problem it lives*. **Arms:** the first 4, 8, 16, 28 problems of a life at 32 labels (128, 256, 512, 896 labels in all); 28 problems at 16 labels (448); *again:* the first four laws in seven draws each (896); *alien:* 28 functions no book holds (896). Same asked problems, families left out.
**Two explanations.** (a) Every problem adds evidence on what laws share: the loss falls with each doubling, different laws teach more than four laws often, alien ones do not teach it. (b) Climbing finds the logarithm at once or not at all: a step, no slope; *again* is as good.
**Falsifier of (a):** loss saved by every doubling (4 to 28 problems) at 64 labels has a lower bound not above 0. **Expectation:** +.025 a doubling at 64, +.01 at 32; 28 over *again* +.03; over *alien* +.05; 28 at 16 labels as good as 16 at 32. Holds with 7 in 10. **If it holds:** the closed test is a life in which nothing is given and every label is counted.

## Outcome of the school (read 00:08 UTC 2026-12-31, `SCHOOL_p1.json`, 41 problems, 38 families)

| Language from | labels paid | loss at 16, 32, 64 | over plain columns at 64 |
| --- | --- | --- | --- |
| nothing (plain columns) | 0 | .911, .770, .670 | |
| 4 problems, 32 labels | **128** | .910, .762, .593 | +.077 [.009, .145] |
| 8 | 256 | .902, .763, .596 | +.075 [.004, .145] |
| 16 | 512 | .922, .737, .579 | +.092 [.020, .163] |
| 28 | 896 | .903, .742, .585 | +.085 [.024, .147] |
| 28 at 16 labels | 448 | .922, .807, .637 | +.034 [-.030, .097] |
| *again:* 4 laws, 7 draws each | 896 | .900, .766, .632 | +.039 [-.012, .089] |
| *alien:* 28 functions no book holds | 896 | .936, .776, .613 | +.058 [.003, .112] |
| 28 finds of 1,024 labels | 28,672 | .913, .761, .588 | |

**The falsifier of (a) strikes:** every doubling of the problems, 4 to 28, saves +.005 [-.007, .016] at 64 labels and +.009 [-.004, .023] at 32. Experience is **a step, not a slope**: four problems of 32 labels teach what 28 full discoveries teach. Over *alien* +.028 [-.009, .064] at 64, +.033 [.007, .060] at 32; over *again* +.047 [-.011, .105], not shown. Problems with 16 labels teach less than half as many with 32 (+.052 [.012, .091] at 64).
**I was wrong** on size (+.025 a doubling expected) and on "28 at 16 labels as good as 16 at 32".
**Two thirds of the step do not need laws of physics at all:** the alien school gets +.058 of +.085. What is learned is mostly that numbers are bent before they are added.
