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

## What came out, and the second part: sums inside sums (11:20 UTC 2026-12-30, practice, volume I, 41 formulas, families left out)

**First screen (`dev/scales_screen.npz`), loss of the mixture at 16/32/64 labels:** own scales and counts .799/.591/.514; plain columns .790/.658/.575; plain columns with own weights and lengths .796/.649/.576; own scales without counts .830/.624/.529; alien .856/.662/.599; random scales .850/.672/.603; a person's four .847/.659/.561.
- **Own over plain +.067 [.012, .122] at 32 and +.061 [.025, .097] at 64, over alien +.071 [.028, .115] and +.084 [.048, .120]; at 16 nothing (-.009 [-.069, .050]).** The falsifier did not strike: what the learner took out of its own finds makes new formulas cheaper from 32 labels on. Practice, not registered; one graph locked at 16: +.008 and +.009 over plain, not shown.
- **What limits it now (`gap.py`):** the reader told the true number loses .254 at 64 labels on the 22 formulas that are sums, own sums .357 there (+.10); on the 11 that are no sum .195 against .852 (+.66). By the contract's table: missing *representation* for those, choice among sums for the others.
**Second part (`chains.py`):** an inner sum may be bent and go into another sum, or stand beside the same pattern on other columns; every bent sum of two columns is a starting point. With a person's scales and bends .811/.611/.494. A screen of whole computations and sums under one belief was stopped after six formulas because this is stronger and thirty times cheaper.
**To be learned from own finds, nothing written by a person:** scales, bends, and how usual every choice is, by turns: describe each stored computation in the present language (labels it gives itself on imagined rows), move the shared curves to say all of them better, count. Start: random curves. *Built in by me: that there are sums, bends and repetition, and the reader.*
**Two explanations of any gain over sums:** (a) the learned language: then own beats alien *and* untaught curves of the same number; (b) the form alone: then random curves do as well. **Falsifier:** own not better than random curves and alien (lower bounds above zero, families left out) at 32 or 64 labels.

## Outcome of the second part (12:31 UTC 2026-12-30, `dev/languages_screen.npz`; ledger V106)

| Language (families left out, 4 folds) | mixture 16 / 32 / 64 | one expression locked at 16, read with 16 / 32 / 64 |
| --- | --- | --- |
| own finds | .784 / .589 / .496 | .865 / .770 / .732 |
| alien finds | .846 / .649 / .544 | .954 / .822 / .782 |
| untaught curves | .995 / .819 / .684 | 1.101 / 1.002 / .948 |
| a person's | .810 / .606 / .495 | .906 / .813 / .766 |
| own finds, whole expressions as words too | .782 / .606 / .506 | .895 / .786 / .743 |

The falsifier did not strike (own over alien and over untaught, lower bounds above zero at 32 and 64). `WIRE2` and equal practice are not covered by this.

## What answers BOOK1 (fixed 12:31 UTC 2026-12-30, before anything of BOOK1 was computed and before a score of `book1` was read)

`book_answer.py`, every asked problem by itself. *Memory:* one computation found in each of the 41 lived problems (1,024 labels, `BK.store` as before); as many alien ones with as many inputs. *Language:* learned from them (`CH.learned`, starts 10 and 11, kept is the one that says its own finds better, no label). *Trust* between the language and six conventional parts (the sixth, new: sums of plain columns under the same exact reader) from the lived problems, each foretold with a language that has not met it. *Arms:* own; own with whole expressions as words; alien; a person's language; untaught curves (the same search: equal work); conventional. *One graph:* `one:own` locked at 16 by the whole belief, its text and curves in the file; cut: every learned curve a straight line; restored from the text.

**By the agreed rule** (27 new families, one graph, at 16 *and* 32 labels: over alien, over a person's, over the untaught search, lost on the cut, restored to the bit; credit for transfer only). **My expectation:** over untaught yes; over alien likely above zero on average, lower bound above zero at both sizes one chance in three; over a person's **no** (level in practice), so **no credit by the rule**, chance one in eight. Mixtures: over alien yes at 32 and 64. For formulas that were lived once "own, words" ahead of "own".
