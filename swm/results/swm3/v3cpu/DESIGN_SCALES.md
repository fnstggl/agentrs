# Abstraction from one's own discoveries: which scale an input belongs on (`sums.py`; written 10:23 UTC 2026-12-30, first screen running on volume I, 8 of 41 formulas seen)

## The six questions

1. **What exactly is missing?** The memory holds *wholes*: a computation of four inputs helps only a problem with the same four-input computation. In practice (41 formulas, families left out) one recalled computation, locked at 16 labels, leads alien memory by +.069 [-.041, .178] and +.037 [-.003, .078] (read with 16 and 32 labels) and loses to a person's sixteen small primitives by .069 and .042. The learner has found 40 computations and not noticed what they have in common.
2. **Two explanations.** *(a) Missing abstraction:* the finds share parts that fit any number of inputs; taken apart, they give a small language in which most new formulas are short. *(b) Missing evidence:* at 16 to 32 labels nothing but the few most common simple forms can be told apart; then any small language does, learned or not.
3. **What each foretells.** (a) scales, weights and lengths learned from one's own finds beat the same form with plain columns, with random scales and with scales learned from alien computations; more with more labels. (b) plain columns do as well.
4. **Mechanism.** `split`: is a stored computation f(x) = G(sum of w_i s_i(x_i))? One free curve per input, G free, judged on fresh rows of its own imagination (no labels are used). `Language`: all shapes met are put into three groups, and scales, weights and lengths are counted. `Sums`: beam search over sums of any length by the exact chance of the labels with that prior.
5. **Controls.** Same search and reader with: plain columns; plain columns with the learned weights and lengths; the learned scales without the learned counts; scales learned in the same way from alien computations; random rising scales; a person's (logarithm, plain, square, reciprocal). And whole recall on the same problems.
6. **Cheapest falsifier.** On volume I, families left out, the learned language does not beat plain columns *and* the alien language (lower bounds above zero) at 32 or 64 labels in the mixture. Then (b), and no further round on scales.

**What is built in by me:** that a number may be a sum of one-input scales, and that it is read as stretches. **What is learned:** the scales, how usual each is, weights, lengths.
**Seen first, and worth its own line:** of the learner's 41 finds 23 are told to more than .95 by a sum on scales; the scale it needs for 71% of the inputs has a likeness of .998 to the logarithm (.987 to the plain column). Nobody gave it a logarithm: it met formulas that multiply. This says that the abstraction is *there*, not that it helps.

**A correction:** I first compared sums chosen anew at 32 and 64 labels with a recalled computation locked at 16. That is no fair pair. Only locked with locked and chosen with chosen are compared below.
