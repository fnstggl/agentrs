# Two independent checks of ELSE1, Parts A to C, and of the correction program

Made by two separate agents that had not seen the work before; texts as handed in (paths into the scratch folder left as they are). What was cut because of them: ledger V109 to V111, H47 to H49, `DESIGN_CORRECTION.md` ("Mend").

---

# Independent check of ELSE1, Parts A, B, C (results) — 2026-12-30, 23:40 UTC

Own code (`contrasts.py`, `depend.py`, `other.py`, `alike2.py`, `last.py`, `pool.py` in this folder); no judge function used. Nothing of `else1_joined` was opened.
Loss differences, positive is better, [95% over 50 laws]. "Exploratory" = not registered, my own cut.

## 1. Numbers: they agree
- All 17 registered contrasts, both Holm corrections, medians, laws ahead, harm at 16, every mean loss and every lead over the conventional learner: largest difference to `ELSE1_judged.json` 5e-5 (rounding).
- Holm over all 17 instead of 10 and 7 changes no side: P1 .012, P2 .029, P3 .020, B1 .020 and .009, B2 < .001, C1, C2, C3, C5 < .002, C4 over alien .029; B3 .13 and .52, B4 over plain .13.
- **Wording that does not follow from the numbers:** "right in 9 of 12": 10 statements hold, 2 fail. "B4 holds": its first contrast is .099 after Holm.

## 2. Integrity: no fault found
- Salt has the registered sha256; problems, order, labels, answers and lives redrawn from it equal both files bit for bit. The public file holds 128 labels a problem and none of the asked ones; no asked row repeats a labelled one.
- All forecasts are proper chances (sums within 1e-7, nothing missing, no mass on classes that do not exist). The joined Part A file equals its 100 single files.
- **Replayed from public file and languages, two problems, all three parts: identical to the last bit**, Part A by the clone at `46ddc2f73`. (`correction.py` was edited at 19:55 while Part C ran; the edited version gives the same bits.)
- Order in time: laws committed 16:56 (unchanged since), salt 17:00:54, design with its hash 17:01:08, first answer 17:02:19; Part B committed 17:13, first answer 17:52; Part C committed 19:20, first answer 19:30, last 21:40; judged 21:53. Judge programs were committed with the registrations and not changed. 28 of 28 language digests match.
- Learner frozen before: the curves inside the Part A answer equal those in `BOOK1_cpu.npz`, whose fingerprint was committed at 15:38, 78 minutes before the laws. Receipt and code digest are those of `46ddc2f73`.
- Not provable from files: that nothing was read early (the private file lay on the same machine), and all clocks are the author's. Commits were pushed within 3 s, so the push times at GitHub are an outside witness.

## 3. Is the test what it claims?
**"Orderings met nowhere else" is true only by its own narrow rule** (same number of inputs, inputs exchanged, rank likeness at most .99).
- *Equilibrium heat* is exactly I.12.2 (a b / (d r^2)) with one input measured backwards. Against formulas of fewer inputs, *activity* .995, *orbit speed* .994, *outflow* .992; same size, *annuity* .991; *hill* and *vapour pressure* .992 to each other (1,000 fresh rows).
- Likeness of a law to its nearest formula: median .97; above .95 for 38 of 50, above .98 for 16. But a plain weighted sum of the columns also reaches .95 in 41 and .98 in 26 of 50: nearly all laws are smooth and close to monotone, and likeness .95 says little either way.
- Exact products of powers: 5; within .99 of one: 21.

**The main results do not hang on this:**
| Laws left | P1 | P3 | B2 | C1 at 64 / 128 | C3 |
| --- | --- | --- | --- | --- | --- |
| all 50 | .052 [.021, .083] | .037 [.014, .061] | .040 [.026, .055] | .018 [.010, .025] / .027 [.017, .036] | .085 [.061, .108] |
| none > .98 like physics (34) | .060 [.016, .105] | .041 [.007, .074] | .040 [.020, .061] | .021 [.012, .031] / .030 [.017, .043] | .086 [.053, .120] |
| none > .95 like physics (12) | .082 [-.049, .214] | .065 [-.034, .165] | .044 [.001, .088] | .028 [.004, .052] / .037 [.009, .066] | .094 [.004, .184] |
| none > .99 like physics or another law, inputs may be turned (37) | .057 [.016, .099] | .044 [.012, .075] | .036 [.020, .052] | .019 [.012, .026] / .028 [.017, .039] | .088 [.058, .117] |
| none > .95 like another law (20) | .074 [-.000, .148] | .056 [.000, .111] | .037 [.012, .062] | .015 [.005, .024] / .031 [.012, .049] | .083 [.031, .136] |
| none > .99 like a product (29) | .053 [-.000, .105] | .040 [.000, .080] | .039 [.019, .058] | .020 [.009, .031] / .033 [.018, .048] | .084 [.047, .121] |
| one field left out, range of means | .042 to .058 | .031 to .044 | .033 to .044 | .014 to .021 / .024 to .029 | .082 to .091 |
| lowest lower bound of these | .013 | .008 | .019 | .008 / .014 | .055 |
| without the 5 largest gains | .025 [.010, ..] | .017 [.006, ..] | .028 [.018, ..] | .011 [.007, ..] / .017 [.012, ..] | .066 [.050, ..] |
| share of the gain in 5 laws | 57% | 60% | 37% | 42% / 41% | 30% |
- The gain does not rise with likeness to physics (rank correlation -.25 to .15).
- **Clip at 1e-4: never touched**, the lowest chance given to a right class is .007. Cuts at .01, .03, .1 and the mean chance of the right class give the same signs, all intervals above 0.
- Fields: economics (5 laws) shows nothing in P1 and P3 (-.002, .002), geometry nothing in P3 (-.012); statistics (4 laws) carries much of P1 (.166) and P2 (.138).
- *Fragile:* P2 (without 5 laws .015 [-.001, ..]; 32 of 50 ahead, sign test .065); B4 over plain columns (77% in 5 laws; without them .010 [-.006, ..]); B3 28 over 4; C4 over alien (without chemistry the lower bound is 0).

## 4. Other units
| | median [bootstrap] | ahead, sign test | bootstrap mean | clusters of like laws (34) | 7 fields as units | 4 lives as units |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | .038 [.016, .046] | 36, .003 | [.026, .085] | [.021, .084] | [.023, .082] | one language only |
| P3 | .025 [.011, .037] | 38, < .001 | [.017, .062] | [.013, .062] | [.012, .062] | one language each |
| B2 | .031 [.023, .042] | 43, < .001 | [.027, .055] | [.029, .052] | [.020, .061] | [.007, .074] |
| B4 plain / alien | .020 / .032 | 32, .065 / 42, < .001 | [.009, .075] / [.022, .058] | [.003, .073] / [.024, .057] | [.015, .061] / [.015, .066] | [.008, .068] / [-.004, .084] |
| C1 64 / 128 | .006 / .014 | 40 / 48, < .001 | [.011, .025] / [.018, .036] | [.010, .025] / [.016, .037] | [.007, .028] / [.017, .036] | [.007, .028] / [.015, .038] |
| C3 | .073 [.049, .087] | 46, < .001 | [.064, .109] | [.061, .108] | [.067, .103] | [.035, .135] |

## 5. What makes the claims weaker than worded (all exploratory)
**(a) Experience.**
- What transfers is worth as much as a list of scales and bends written by hand: frozen own over *person* +.001 [-.015, .016] at 64, -.003 at 128; own over a person's curves with learned counts +.015 [-.009, .039] at 64. No arm learned from textbook laws of another field: "smooth textbook formulas" is shown, "physics" as such is not.
- Over plain columns: -.006 [-.034, .023], +.020 [-.011, .052], +.052, +.059 at 16, 32, 64, 128: nothing shown below 64. The lead over alien at 16 and 32 (+.046, +.044) is wholly and about half the harm of the alien language (-.052 [-.083, -.021], -.024 [-.058, .010] against plain columns). Quote it only from 64 on.
- Over plain columns the gain sits in the 24 laws that are not within .98 of a weighted sum: +.091 [.028, .153]; in the 26 others +.016 [-.009, .040].
- Corrected plain columns, no experience, equal the experienced theory at 64 (+.000 [-.021, .022]) and beat it at 128 (+.020 [.002, .038]).

**(b) Growing lead over the six conventional parts.**
- Corrected own -.041 [-.075, -.007], +.041, +.073, +.085. 32 to 128 +.044 [.018, .069] holds. **64 to 128: +.012 [-.001, .025], not shown** (without 5 laws +.002). The rise from 16 to 32 is recovery from being worse.
- **The growth is not experience:** corrected plain columns grow by +.039 [.017, .060]; the difference in growth is +.005 [-.015, .025]; 89% of the lead at 128 is there without experience.
- **Here there was no falling lead to repair for the own language:** without correction it also grew from 32 to 128, +.030 [.006, .054]; the correction adds +.014 [.000, .027]. Only plain columns went from flat (-.009 [-.029, .011]) to growing.
- The conventional learner is no strong rival on these laws: one uncorrected weighted sum of plain columns equals it from 32 labels on (+.005, +.000, -.004). Corrected plain columns are the rival to beat; over them corrected own leads by -.006, +.004, +.021 [.002, .039], +.009 [-.004, .022].

**(c) Sum against either .. or.** The registered rival is weak: its evidence gives the function 8% and 4% of the weight at 64 and 128, so it is nearly the theory alone (+.003 over it), though at 128 the function alone does at least as well (+.010 [-.005, .026] over the theory). I ran the missing arm, *function alone* on the theories' columns (100 problems, same sampler; first looked at after 55 problems, then completed; the full set is given):
| own language | theory | either | function alone | half theory, half function | sum | sum over function | sum over half and half |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | .441 | .437 | .468 | .435 | .420 | +.048 [.028, .068] | +.015 [.006, .024] |
| 128 | .393 | .391 | .383 | .374 | .364 | +.019 [.009, .029] | +.010 [.003, .017] |
- So the statement stands against stronger rivals, but smaller: about +.010 at 128, not +.027. Over the better of the two in hindsight +.005 [-.001, .012].
- Function alone on the columns found by *plain* theories, no experience and no theory in the forecast, already leads the conventional learner by +.059 [.039, .079] at 128.

**(d) More finds.** The registered null is one contrast at 64: 28 laws over 28 finds of four laws +.004 [-.009, .018]. That is "not shown", not "none".
- 28 over 4: +.039 [.015, .064], +.025 [.007, .043], +.015 [.001, .030], -.001 at 16, 32, 64, 128. Per doubling of finds +.014 [.006, .022], +.009 [.003, .015], +.006 [.001, .011], .000: the first three survive Holm among these four.
- Different laws over repeated ones: +.031 [.008, .055] at 32; mean of all four numbers of labels +.014 [.003, .025]. "Which laws were met does not matter" is not supported.
- 28 over 16: +.001 [-.009, .010] in the mean of all labels: that is where it stops.

**(e) One graph** (searched and locked anew at every number of labels, as the design says).
- Over plain columns at 64 +.038 [.003, .072], Holm .099, median .020, 77% from 5 laws; growth 16 to 128 +.046 [-.004, .095] not shown. Over alien it is solid.
- It loses .031 [.020, .042] to its own mixture, is behind the conventional learner at 16 (-.131 [-.180, -.082]), not shown ahead at 64 (+.021 [-.010, .052]), ahead at 128 (+.041 [.017, .064]).

**(f) Scope.** One list, one author of list and learner; one own and one alien language in Part A; four lives in B and C, on related formulas. The intervals speak for laws like these 50, less for other lives. Contrasts between lives as units: B2 and B4 over alien are widest (section 4).

## 6. Claims one by one
| Claim | Strongest sentence the data support | Cut |
| --- | --- | --- |
| "experience of physics transfers to laws of other sources" | *A language of scales and bends taken from the learner's own finds in volume I lowers the loss on 50 smooth textbook laws of seven other fields at 64 and 128 labels, by .05 to .06 against plain columns and .02 to .04 against a language from random smooth functions; about as much as one written by hand.* | "physics" as the cause; "+.046, +.044 over alien" at 16 and 32 as a gain; any gain over plain columns at 128 once both are corrected |
| "the lead over the conventional learner grows with labels" | *With a learned correction the lead over the six conventional parts grows from 32 to 128 labels (+.041 to +.085), and it does so as well without experience (+.037 to +.075); before 32 it is negative, after 64 further growth is not shown.* | growth as an effect of experience; "the correction stops the fall of the lead" for the own language; "grows from 16 to 128" without the bad start |
| "a sum of theory and learned correction beats having either" | *Holds, the most solid result: 48 of 50 laws at 128, every cut of the laws; also over the function alone and over an equal average of the two (+.010 to +.015).* | +.027 as the worth of the sum: the rival was nearly the theory alone; the small harm at 16 (-.008 [-.015, -.001]) belongs beside it |
| "more finds do not help" | *From 4 to 28 finds the loss falls a little at 16 to 64 labels, not at 128; beyond 16 finds nothing is seen; that different laws teach more than repeated ones was not shown at 64.* | the sentence itself, "four are as good as 28", and "which laws were met does not matter" |
| "one locked graph" | *One graph locked at 64 labels is better with own than with alien finds (+.040 [.021, .059]); over plain columns it is suggestive only.* | "holds" for B4 without the Holm value; any lead of one graph over the conventional learner at 64; anything about keeping a graph |

---

# Check of the program `correction.py` (commit d6166b627) and of the comparison sum over either .. or

Independent verifier, 21:55 to 23:12 UTC 2026-12-30. Practice problems only (`growth.lives("p1")`, languages of `growth_p1`); nothing of `else1_joined` or of the private data was opened.
Brackets are 95% intervals (over 12 problems, or over 38 families where 41 problems are named); positive = the stored sum loses less. Programs and all results: this folder (`mine.py`, `t1*.py`, `leak.py`, `main.py`, `rest3.py`, `longer.py`, `an.py`, `an3.py`).
Rule for the problems, written before any rival ran (`RULE.md`): the 41 asked problems ordered by sha256 of "verify-else1|name", the first 14; time allowed 12 (11 families). The cheap rivals were afterwards run on all 41 (38 families), **a widening decided after the first 5 to 12 were seen**.

## 1. Faults and limits, the weightiest first

**1.1 "Either .. or" is a weak rival: in truth it is the theory alone.** The theories are the best twelve of about 180,000 expressions looked at *with the same labels*, but their prior is normalised among these twelve, so choosing them costs nothing (what they were worth before any label: median about e^-18). The free function is therefore behind by a median of 7.5 nats (10% to 90%: 25.8 behind to .1 ahead) and ahead on 5 of 41 problems at 128 labels. In the registered Part C its share is 3.8% at 128 labels. C1 mostly says *sum over theory alone*.

**1.2 Stronger rivals take half or all of the gain** (all 41 problems, 38 families, 128 labels; the stored sum .4717, stored either .5030):

| Rival | loss at 128 | sum better by | median |
| --- | --- | --- | --- |
| either .. or, stored | .5030 | **+.031 [.017, .046]** | +.014 |
| either .. or, evidence computed properly (1.3) | .4962 | +.025 [.010, .039] | +.011 |
| half theory, half free function (chances averaged) | .4872 | +.016 [.006, .026] | +.008 |
| the same, geometric average | .4794 | **+.008 [-.001, .016]** | +.004 |
| best weight per problem, told by the answers (not a rival, a bound) | .4731 | +.001 [-.008, .011] | .000 |
| ridge or theory, weighed by evidence | .4622 | **-.009 [-.032, .013]** | +.007 |
| half ridge, half theory | .4685 | -.003 [-.019, .013] | +.005 |

*Ridge:* closed form, theory's number (linear) plus a smooth function of its columns, targets = middles of the classes in the order of the theory, own label left out for labelled rows, then the same exact reader; .2 to .4 s for twelve theories. At 64 labels (41 problems, sum .5626, either .5814): ridge or theory +.010 [-.014, .034], half ridge half theory -.002 [-.014, .010].
The ridge wins big on a few problems (.27, .26) and loses a little on most: without the three largest differences on each side the sum is ahead by +.004 [-.005, .014]. So: **level, not beaten.** The ridge is itself "theory plus learned smooth error"; it speaks for the idea and against any special merit of this sampler. The averages never add the two and still take half to three quarters of the gain.

**1.3 Mixing of the sampler.** A chain that is at the theory alone can hardly reach the free function (its white numbers are fresh draws from the prior), so the shares of "either" are fixed during warming up. I computed the evidence of both parts separately (theory exactly, free function by sequential Monte Carlo) and mixed them exactly:
- First 12 problems: exact minus stored either -.0005 [-.002, .001] at 64, -.0006 [-.002, .001] at 128. Twice the steps with a fresh seed: the same.
- All 41 at 128: exact either is better than the stored one by +.007 [-.002, .015]. **So at most about a fifth of the practice gain is bad mixing, not the gain itself.** The practice run gave "either" half the likelihoods of "sum" (about 9,000 to 18,000, one problem counted) and half the prior mass each to theory and function where "sum" gives a third; Part C repaired the first (18,800 to 17,800 in my count).
- The *sum* is the one that hangs: spread (standard deviation) between two runs on one problem .011 at 64 and 128 labels, of "either" .003 to .004. One problem gave .468, .495, .501 and, four times longer, .404. The mean of three runs of the sum is .004 [-.001, .009] worse than the stored one at 128 (12 problems).
- Sum over either at 128 on these 12: stored +.022 [.010, .034], fresh seeds +.017 [.002, .032], my exact either over a sum with resampling +.013 [.0001, .025]; seven problems with four times the warming up and twice the steps +.031 [.001, .062]. **The sign is robust, the size moves by about a third.** At 64 on 12 problems +.019 [-.005, .042], fresh seeds +.017 [-.007, .040].

**1.4 Paying for the search does not rescue "either".** With the price of the twelve theories charged, "either" loses by +.023 [.012, .034] at 128 (41 problems), and the sum treated the same way is ahead of it by only +.004 [.001, .007] at 128 and -.012 [-.040, .016] at 64 (12 problems). The weight between theory and free function is thus not calibrated in either arm; fixed halves of theory and free function lose less than either paid version in the mean. (My price is not charged to the free function for its choice of columns; with 4 nats for that "either" at 128 is .430 instead of .437.)

## 2. What stands

**2.1 The program is what the text says.** My own model, written from the text (every order of the classes written out; kernel centred by a matrix; forecasts as the chance of the labels together with one more).
- Reader: equal to writing out all borders and orders to 7 digits (k = 2, 3); my likelihood equals the program's for k = 4.
- 10 labels, 3 theories, brute force from the prior (25,000 to 30,000 draws, two runs) against 128 chains (two seeds):

| Kind | share alone / both / free, mine | program | largest difference of forecasts, mine to program |
| --- | --- | --- | --- |
| theory | theories .443 .553 .004 | .445 .552 .003 | .002 |
| either | .971 / 0 / .029 | .978 / 0 / .023 | .006 |
| sum | .713 / .264 / .024 | .717 / .263 / .021 | .010 (my own two runs differ by .023) |

- 24 labels (k = 5), either: free share .002 mine, program .000 to .016 over six seeds, .007 with 128 chains; forecasts differ by at most .033. **Sum at 24 labels: not finished in time.**
- 48 labels (k = 3), either: 1.000 mine and program. Sum: theory alone .43 mine; six seeds .41 to .58, 128 chains .57, four times the steps .40. Single forecasts differ by up to .09 with 16 chains, .03 with four times the steps. Mine is one run with 400 particles, so part of this is my own error. No fault, but 16 chains are few.

**2.2 No leak found** (2 problems, 64 labels, theories searched anew each time): all labels after the 64th changed, all other asked rows changed, rows 256 to 511 changed: forecasts identical to the last digit (difference 0). Control: one of the 64 labels changed moves them by .27 and .37. *To be said in the text:* units of the columns come from the first 256 rows, so rows 65 to 256 are used **without labels** in every arm.

**2.3 It is error of the theory in its place, not extra smoothing** (12 problems; gain of the sum over the theory alone):

| Where the correction lives | 64 labels | 128 labels |
| --- | --- | --- |
| the theory's own columns | +.019 [-.004, .043] | **+.024 [.013, .035]** |
| as many columns that do not matter | +.001 [-.005, .008] | .000 [-.001, .001] |
| own columns, rows exchanged at random | -.003 [-.007, .001] | +.001 [-.001, .002] |
| the true value as the only theory | -.001 [-.003, .002] | .000 [.000, .000] |

The share of "both" falls from .44 to .11 when the rows are exchanged and to .08 for the true value. This control is clean at 128; at 64 the gain itself is not shown on 12 problems.
But the correction closes only a **tenth (64) to a seventh (128)** of the distance from the theory to the true value (.496 to .293; .441 to .286).

**2.4 Rivals that do not help** (12 problems, 128 labels, sum ahead by): 48 instead of 12 theories, exact either +.020 [.009, .031]; longer search (keep 24, 12 rounds) +.022 [.010, .033]; wider blur up to 2.5 and slips .02, .1, .25 +.024 [.013, .035]; free function that also sees the theory's number, or the theory, by evidence +.021 [.010, .033], half and half +.009 [-.012, .030]; boosting on numbers and columns +.124 [.072, .177], half with the theory +.013 [-.011, .036].

## 3. Cost (one thread, machine overloaded, 128 labels, 12 problems)
| | seconds | exact likelihoods of whole label sets |
| --- | --- | --- |
| search | 5.6 | about 180,000 expressions looked at, at most 400 a round weighed exactly |
| sum | 13.0 | 17,800 |
| either, twice the steps | 12.7 | 18,800 |
| free function alone, my resampling | 9.5 | 12,200 |
| ridge, twelve theories | .4 | 156 decompositions of one n x n matrix |

"Ten times the time of the search" (ledger V110) is not what I see: 2 to 3 times.

## 4. Which wording should be cut
- *"sum over either .. or, the same parts never summed: the rival that decides"* (DESIGN_CORRECTION, V110, H48, RESEARCH_STATE): say "over the theory alone, to which either .. or falls back". It does not decide between explanations (a) and (b): *"mixing the theory with a flexible learner is already all there is"* is **not excluded**; a plain average takes half to three quarters of the gain in practice.
- *"told apart from its own error"*: supported as "a smooth error in the theory's own columns is learnable and is not mere smoothing" (2.3). Not supported: that this sampler, or uncertainty about size and length, is needed; a closed-form ridge is level. "Not compared: other ways to add a residual" has to be replaced by this result.
- *"a good part of the falling lead was misfit heard as blur"*: part of it, by the control in 2.3; the correction closes a tenth to a seventh of the distance to the true value, and it was not tested whether an average with the free function stops the fall as well.
- *"ten times the time of the search"*: 2 to 3 times here.
- *"equal numbers of likelihoods"* is right for Part C, wrong for the practice table.

## 5. Not done
Sum at 24 labels against my program; own sampler above 48 labels; the averages and the ridge on the 50 laws of Part C (that would now be a comparison after the reading and needs new problems); 16 and 32 labels; plain columns.
Many rivals were tried at once and no correction for that was made; the ridge has one setting, fixed before its results were seen.
