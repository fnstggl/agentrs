# An operation on two inner parts that is on no list (`planes.py`; written 19:51 UTC 2026-12-30, before the run on all practice laws)

## The six questions

1. **What is missing?** After the correction the learner stands at .47 at 128 labels where the true value gives .28. A third of what is left sits in laws that *multiply by something that can be negative* (`n k T log(b/a)`, `g m n (1/r - 1/t)`, `r f sin t`): no sum of bent sums can say that, and a free function of 4 to 6 columns needs more labels than there are. **Controlled replacement (nine laws, four numbers of labels):** told only the two inner sums p and q, never how they are joined, a free smooth function h(p, q) reaches .47, .07, .21, .11, .67, .35, .14, .29, .96 at 64 labels against .78, .31, .41, .26, .79, 1.03, .28, .66, 1.22. So the parts are what matters, and the missing thing is a *way of joining*.
2. **Two explanations of why the learner does not have it.** (a) It cannot say it: give it a free operation on two parts and it finds the parts itself. (b) It cannot find it: with few labels thousands of pairs of parts explain the labels equally well, and a free operation only adds to the confusion.
3. **What each foretells.** (a) a gain that starts at 64 to 128 labels and stands in the signed laws; (b) a loss at 16 to 64 labels, no gain at 128.
4. **Mechanism.** *Act one, within a problem:* pairs of sums of scaled columns are searched with a quick closed evidence (a Gaussian process on the marks of the classes); the best 12 planes with a free smooth function on them compete with the learner's corrected theories under the exact chance of the labels, both groups weighed by their annealed evidence (sequential Monte Carlo, checked against brute force) and by what they were worth before any label.
   *Act two, over a life:* the function found on a plane is kept as an operation. A later problem may put it on *its* parts at once: a table with nothing free, found with few labels. **This is where earlier discoveries would make later ones cheaper**: with the operation known the loss at 64 labels is .13, .07, .15, .10 instead of .47, .07, .21, .11.
5. **Controls.** Act one: corrected theories alone (same labels, same sampler). Act two: operations from alien lives, the first operation only, the free function without memory.
6. **Cheapest falsifier.** Act one: *both* over *sums alone* at 128 labels, 41 practice laws, lower bound not above 0; or more than .02 lost at 16 or 32. Then (b).

**Seen before this was written:** four of the 41 laws (I.44.4, I.13.12, I.18.12, I.6.2b), on which the evidence of a group and the cut were repaired: at 128 labels both .43, .22, .19, .60 against .67, .23, .39, .75; at 32 nothing sure. The run therefore also reports the other 37 alone.

**My expectation:** both over sums 0 at 16 and 32, +.01 at 64, +.04 at 128, without the four +.02; holds at 128 with 8 in 10.

## Outcome of act one (read once, 20:38 UTC 2026-12-30, `PLANES_p1.json`)

| labels | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- |
| both over corrected sums, 41 laws (38 families) | -.005 [-.023, .015] | +.020 [-.031, .071] | +.025 [-.012, .062] | **+.029 [.004, .055]** |
| without the four laws seen before | -.003 | +.017 | +.029 [-.011, .069] | +.018 [-.005, .042] |

**The falsifier does not strike, but narrowly, and not at all without the four laws on which the evidence was repaired: INCONCLUSIVE for laws not looked at.** The mean is small because five laws carry it (.15 to .36 each at 128) and thirty others gain nothing. Free functions on planes alone are no better than the sums (.477 and .473). Choosing between the groups is not the limit at 128 (loss .433 over problems, the better of the two in hindsight .429), at 16 and 32 labels it costs .05 and .03. My expectation (+.04; without the four +.02) was about right.

**What it means:** a free operation is dear, as explanation (b) said: at 32 and 64 labels it does not find what it would need. The next act tests whether an operation that need not be learned anew is cheaper.

# Act two: operations found once and kept (`joins.py`, `join_life.py`; written 20:10 UTC 2026-12-30, while the first of four lives was at its eighth problem and no later law had been asked)

**Seen before this was written:** from *one* lived law (I.13.12, 256 labels) the fit on the plane the learner found itself gives an operation that orders rows like `exp(p) q` (rank likeness .991; a sum .71; *corrected 21:17 UTC 2026-12-30: the signed part alone already .965, so this number says little; what counts is the use in another law*). Handed to I.44.4 at 64 labels: .40, against .78 for corrected sums and .76 for a free function there.

**A life.** 28 problems of volume I in random order, 256 labels each. Every problem is first forecast with what is held; then
1. *propose:* the two best planes of the quick search, one operation J(p, q) = a_1(p) b_1(q) + a_2(p) b_2(q) fitted to 192 labels on the exact chance;
2. *validate:* 64 labels nothing has seen; the operation is **kept** if it foretells them better by .05 a label than the corrected sums *and* than every operation held;
3. *retrieve, apply:* if one held already does better than the sums by .05, it is counted once more and
4. *revised* on all problems it served (at most eight).

**The later laws:** 33 of volumes II and III under a new salt, 16 to 128 labels. Arms: *sums* (corrected), *free* (and free functions on planes), **kept** (and the operations of the own life), *alien* (operations of a life among functions no book holds, same rules), *cut* (own life without the operation used most), *signed* (the signed product, told by me: a bound). Groups weigh alike before any label; the evidence decides.

**Two explanations.** (a) Joining is something laws share: what one law taught is worth labels in others. Then kept over free is above 0 at 32 and 64 labels, over alien too, the cut takes it away, and at 128 it shrinks because the free function catches up. (b) Operations are peculiar to their laws: kept = free, alien = kept.

**Falsifier:** kept over free, mean of 32 and 64 labels, lower bound not above 0. **My expectation:** 1 to 4 operations a life, one of them like the signed product in three of four lives; kept over free +.02 at 32, +.03 at 64, +.01 at 128; holds with 5 in 10 (33 laws, perhaps six of them need the operation).

## Outcome of act two (read once, 21:49 UTC 2026-12-30, `JOINS_p1.json`, 33 later laws, 31 families)

**The falsifier strikes.** Kept over free -.003, +.003 [-.007, .012], +.005 [-.011, .021], -.011 at 16, 32, 64, 128 labels; over alien memories the same, the cut changes nothing. Stages: 112 problems lived, 224 operations proposed, 8 kept (2, 2, 1, 3 a life), **none served a second time**; like a signed product in two of four lives (expected three).

**Why, by replacement:** the operation *told* by me gains no more (+.004 [-.017, .025], +.002 [-.003, .008] over free). So neither finding nor keeping was the limit here: hardly any of these laws need it once free functions and corrected sums are there. The gain on I.44.4 (.78 to .40) was real and rare. *A memory can only pay as often as what it holds comes back.*

**Besides:** free over sums again of the same size on these laws: +.021 [.005, .037], +.036 [-.011, .082], +.025 [-.017, .066], +.021 [-.006, .047].

**Consequence:** no further round of this kind on these laws. One closed look at sources where differences are frequent (Part D of `DESIGN_ELSEWHERE.md`), nothing tuned before it.
