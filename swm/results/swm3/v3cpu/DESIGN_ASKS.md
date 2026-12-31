# Do a learner's own theories ask better questions?

Written 23:38 UTC 2026-12-30, before anything ran. Program `experiments/swm3/v3cpu/asking.py`, chooser `src/swm2/v3cpu/asks.py`. Practice: the 41 problems and languages of `growth_p1`.

## Six questions

1. **What blocks a better learner?** Further labels are worth too little. Rows come by chance: most of them the held theories already foretell alike, so their labels decide nothing. At 128 labels the learner stands .12 above what the true value would give, at 16 labels .44 (told by me, 50 laws).
2. **Mechanism.** The theories held after the labels so far, plain and mended, form a committee. The next label is bought where it tells most about *which member is right* (mutual information), with imagined answers in between so that a purchase of eight does not ask the same thing eight times.
3. **Two explanations of a gain.** (a) Theories written in a language of past finds disagree where it matters: their questions are better, for any reader. (b) Any committee or a plain spread over the inputs asks as well (V78: rows chosen by any model's disagreement helped a little, the reusable word added nothing).
4. **What tells them apart.** Ways of asking: chance, spread, own theories, theories over plain columns, the six conventional learners as a committee. Every reader (own, plain columns, conventional, own and conventional) reads the rows of every way.
5. **What would make me drop it?** Own reader, 64 labels: own questions over chance not above 0; or own questions not above both spread and conventional ones in the mean.
6. **What follows?** If it holds: the integrated life lets the learner buy its rows, and whether *questions* get better over a life becomes the test the researcher needs. If only (b): asking helps, experience does not make questions better; use the cheapest way. If nothing: random rows are enough here, and evidence is limited by how much a label can say.

**Differs from V78:** there one hidden operation with a told pair, 24 bought rows and one model; here whole theories compete, up to 112 rows are bought and the readers are crossed.
**My expectation** (own reader): own over chance +.03 at 32, +.05 at 64, +.04 at 128; over spread +.03, over conventional questions +.02 at 64; the conventional reader gains less from own questions (+.02). Own over chance holds with 7 in 10; own over conventional questions with 5 in 10.
**Mine, not the learner's:** the rule for choosing. The learner brings the theories. Asked rows are no fair sample: the readers use no frequencies of classes in the rows (borders and blur only), except the conventional ones, for which this may cost something.

## Outcome (practice, 41 problems, 38 families, read 01:11 UTC 2026-12-31; `ASKS_p1.json`)

Own reader, loss at 32, 64, 128 labels (all start with the same 16 rows, .897):

| Rows bought by | 32 | 64 | 128 | saved over chance |
| --- | --- | --- | --- | --- |
| chance | .730 | .550 | .463 | |
| spread | .709 | .518 | .457 | +.021 [-.056, .098], +.032 [.009, .056], +.006 |
| **own theories** | **.660** | **.516** | **.447** | **+.070 [.018, .122], +.034 [.006, .062], +.016 [.003, .028]** |
| theories over plain columns | .683 | .534 | .460 | +.047, +.016, +.003 |
| conventional committee | .671 | .524 | .456 | +.059 [-.004, .123], +.026 [.001, .052], +.007 |

- **Asking helps the one who asks:** 16 bought labels are worth about 27 by chance at 32 labels. Expected +.03, +.05, +.04: right in kind, the gain comes earlier and fades.
- **Experience does not make the questions better in anything seen here:** own over conventional questions +.011 [-.028, .050], +.008 [-.015, .031], +.008; over plain columns' +.023 [-.034, .080], +.018; over spread at 64 +.002 [-.015, .019]. In the mean own questions are ahead everywhere, so the falsifier does not strike by its letter; no interval is above 0, so explanation (a) is **not shown** and (b) stands.
- **Questions belong to their asker:** rows chosen by own theories *harm* the conventional reader (-.035 [-.053, -.017] at 64, -.023 at 128). Labels bought by one learner must not be used to compare it with another.
- Own asking and reading over conventional asking and reading +.138 [.096, .181], +.138, +.109 at 32, 64, 128 labels; with rows by chance +.113, +.137, +.123.

**Decision.** Own questions go into the integrated learner as a tool, without a claim that they get better with experience.
