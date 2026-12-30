# A theory and a correction of its own systematic error (`correction.py`; written 18:11 UTC 2026-12-30, before any of it was run)

## The six questions

1. **What is missing?** Every lead of the learner falls after 24 to 128 labels, and at 64 labels it stands at .59 where the true value gives .31. *Controlled replacement (`dev/COLUMNS_p1.json`):* told which columns matter it saves +.053 [.014, .093] at 16 labels, +.032 [-.012, .076] at 32, and nothing at 64 and 128 (+.002, -.000); so finding places faster is no lever for later labels. The gap is in laws whose form the language does not hold. There the best theory is wrong in the *same* way in the same region, and the reader has only one word for it: blur, independent from row to row. Further labels say where the theory fails, and nothing in the learner can hear it.
2. **Two explanations.** *(a) The residual is learnable:* theory plus a smooth function of its columns takes what further labels say; a residual is easier than the whole. *(b) It is not:* 128 labels in 3 to 6 columns do not determine a smooth function either; mixing the theory with a flexible learner (what the trust does now) is already all there is.
3. **What each foretells.** (a) a gain over *either theory or smooth function*, small at 16, growing to 128, in the laws the language cannot say, none in the others. (b) no gain over *either .. or*.
4. **Mechanism.** The number a class is read from is (theory + s g) / sqrt(1 + s^2), g a Gaussian process on the columns of the theory. Which theory (search as before), size s of the error, its length, g itself: all uncertain, drawn together by elliptical slice sampling and exact choice of the discrete parts, always with the exact chance of the labels (borders, names, blur summed out). s = 0 is the theory alone, theory left out is the smooth function alone.
5. **Controls.** *Either .. or:* the same parts, same sampler, but never their sum: **the rival that decides.** *Theory alone. No experience:* plain columns as theories, with the correction. *Null:* laws the language can say: harm below .02.
6. **Cheapest falsifier.** Sum over either-or: lower bound not above zero at 64 or 128 labels. Then (b), and the correction is dropped.

**Where:** the 41 practice problems of `growth_p1` (volume I, families left out, own language of 28 finds), 16 to 128 labels. **If it holds:** a closed set that is not yet drawn, and how large errors usually are would be learned over a life.

**My expectation:** over either-or 0 at 16, +.01 at 32, +.03 at 64, +.04 at 128; holds at 128 with 6 in 10. Experience (own over plain columns, both corrected) shrinks at 128, because a correction also repairs poor theories.
