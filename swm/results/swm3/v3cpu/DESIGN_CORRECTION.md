# A theory and a correction of its own systematic error (`correction.py`; written 18:11 UTC 2026-12-30, before any of it was run)

## The six questions

1. **What is missing?** Every lead of the learner falls after 24 to 128 labels, and at 64 labels it stands at .59 where the true value gives .31. *Controlled replacement (`dev/COLUMNS_p1.json`):* told which columns matter it saves +.053 [.014, .093] at 16 labels, +.032 [-.012, .076] at 32, and nothing at 64 and 128 (+.002, -.000); so finding places faster is no lever for later labels. The gap is in laws whose form the language does not hold. There the best theory is wrong in the *same* way in the same region, and the reader has only one word for it: blur, independent from row to row. Further labels say where the theory fails, and nothing in the learner can hear it.
2. **Two explanations.** *(a) The residual is learnable:* theory plus a smooth function of its columns takes what further labels say; a residual is easier than the whole. *(b) It is not:* 128 labels in 3 to 6 columns do not determine a smooth function either; mixing the theory with a flexible learner (what the trust does now) is already all there is.
3. **What each foretells.** (a) a gain over *either theory or smooth function*, small at 16, growing to 128, in the laws the language cannot say, none in the others. (b) no gain over *either .. or*.
4. **Mechanism.** The number a class is read from is (theory + s g) / sqrt(1 + s^2), g a Gaussian process on the columns of the theory. Which theory (search as before), size s of the error, its length, g itself: all uncertain, drawn together by elliptical slice sampling and exact choice of the discrete parts, always with the exact chance of the labels (borders, names, blur summed out). s = 0 is the theory alone, theory left out is the smooth function alone.
5. **Controls.** *Either .. or:* the same parts, same sampler, but never their sum: **the rival that decides** (checked later: it falls back to the theory alone; averages of the two are stronger rivals, see "Mend"). *Theory alone. No experience:* plain columns as theories, with the correction. *Null:* laws the language can say: harm below .02.
6. **Cheapest falsifier.** Sum over either-or: lower bound not above zero at 64 or 128 labels. Then (b), and the correction is dropped.

**Where:** the 41 practice problems of `growth_p1` (volume I, families left out, own language of 28 finds), 16 to 128 labels. **If it holds:** a closed set that is not yet drawn, and how large errors usually are would be learned over a life.

**My expectation:** over either-or 0 at 16, +.01 at 32, +.03 at 64, +.04 at 128; holds at 128 with 6 in 10. Experience (own over plain columns, both corrected) shrinks at 128, because a correction also repairs poor theories.

## Outcome in practice (read once, 19:17 UTC 2026-12-30, `CORRECT_p1.json`, 41 problems, 38 families): the falsifier does not strike

| labels | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- |
| **sum over either .. or, own language** | .000 [-.011, .011] | +.006 [-.003, .014] | **+.019 [.005, .033]** | **+.031 [.017, .046]** |
| the same with plain columns | .000 | +.014 [.000, .028] | +.031 [.016, .046] | +.046 [.024, .067] |
| experience left, both corrected (own over plain) | -.005 | -.004 | +.037 [-.008, .081] | +.070 [.012, .128] |

It grows from 16 to 128 by +.031 [.014, .049]. Foretold were 0, +.01, +.03, +.04. As expected experience is worth less with the correction (+.122 without, +.070 with it at 128). No harm at 16. The gain is there too in the better half of the theories (+.025 [.010, .040] at 128; the split uses a result).

**What this says about the question of the contract** (`dev/CORRECT_lead_p1.json`; even mixture of the six conventional parts, no trust): plain columns with the exact reader lead by +.105 at 32 and +.023 at 128 labels, *a lead that falls by -.082 [-.134, -.030]*; with the correction the fall is -.022 [-.075, .032]; own language with the correction +.124, +.185, +.177 at 32, 64, 128 (change +.053 [-.033, .139]). So a good part of "positive learning with declining relative performance" was **misfit of the theory that the learner could only hear as blur**.

**Mine, not the learner's:** that an error is smooth, its sizes, the sampler. The learner brings the language and decides by the labels how much of it to believe. Other ways to add a residual were compared by the independent check: a closed-form ridge does as well (see "Mend"). Closed test: Part C of `DESIGN_ELSEWHERE.md`.

# Mend: the same idea in closed form (written 23:11 UTC 2026-12-30, before `mended.py` ran; prompted by `VERIFY_else1.md`)

**What the check of the program found:** (1) *either .. or* is a weak rival, in truth the theory alone (the free function got weight on 5 of 41 problems), because the twelve theories were picked with the same labels and are not charged for it. (2) Averages of theory and free function without any sum already take half to three quarters of the gain. (3) **A closed-form ridge, "theory plus smooth error of its columns", is level with the sampler at 128 labels (-.009 [-.032, .013]) at a thirtieth of its cost.** (4) Controls hold: on foreign columns, with rows exchanged, or with the true value as the theory the correction gains nothing.
**Question.** Is the closed form good enough at *few* labels to replace the sampler, on found theories and on plain columns? It was looked at only at 64 and 128 and one setting. **Mine differs:** all settings averaged by marginal likelihood instead of the best one; an *either* that weighs plain and mended theories by the chance of the same labels; 48 theories as well as 12. **Rivals without a sum:** average and geometric average of the theory and a free function (closed form too).
**Expectation:** *either* within .01 of the sampled sum at 16 to 128, better than the theory alone at 64 and 128 by .02 to .03, no harm at 16. **It replaces the sampler in the life if** its mean loss at 32 and 64 is at most .005 above it. **Dropped if** worse by more, or worse than the theory alone at 32. Many arms are tried here: what is chosen counts only after the life with new problems.

## Outcome of Mend (practice, 41 problems, 38 families, read 23:20 UTC 2026-12-30; `MEND_p1.json`)

| Own language, loss at 16, 32, 64, 128 labels | | seconds at 128 |
| --- | --- | --- |
| theory alone | .923, .768, .589, .504 | .7 with all others |
| *either* plain or mended, 12 theories (the arm named beforehand) | .922, .755, .571, .461 | |
| half plain, half mended, 48 theories | **.902, .734, .559, .468** | 1.4 |
| average of theory and a free function on its columns, never summed, 48 theories | .910, .744, .556, .467 | 1.4 |
| sampled sum | .906, .751, .563, .472 | 13 |

**By the rule written before:** *either* is .006 behind the sampled sum in the mean of 32 and 64, the line was .005: **it does not replace the sampler.** *Half and half* with 48 theories does as well as the sampler everywhere (+.004, +.017, +.004, +.003), but was picked from 14 arms after seeing them.
**The explanation I had wanted to exclude stands in practice:** an average of the theory with a free function *on the columns the theory names* is level with every sum (-.001 [-.005, .004] at 128). What counts is a flexible learner beside the theory that looks at the right columns; that the theory's own error is modelled adds nothing shown here. V110's "told apart" is therefore too strong a name for the mechanism.
**Consequence:** in the life (`DESIGN_ONE_LIFE.md`) theory, mended theory and free function are three parts whose weights the learner learns from paid labels; the sum against the same parts without it is registered there on new problems.
