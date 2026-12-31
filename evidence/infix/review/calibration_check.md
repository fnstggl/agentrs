# Exact recovery in at most 29 purchases

The [buyer](calibrate.py) uses only the stated prior and one final integer per legal expression. Use `identify(ask, all_keys=False)` to infer the last missing function by its multiplicity. The default `all_keys=True` directly measures all 21 buttons as a separate control. The return value is `((style, keys), reverse, tape)`. Each `keys[b]` is 7 times the recovered level plus the function. Immediate evaluation ignores levels, so its returned ranks are canonical placeholders. The tape contains the submitted token lists and original replies.

| Policy | Immediate | Priority or Pending | Maximum packed ratings | Maximum settings |
| --- | ---: | ---: | ---: | ---: |
| All 21 functions measured | 24 | 30 | 91 | 152 |
| Last function inferred | 23 | 29 | 89 | 149 |

Each purchase consumes one reset and one reply. Settings count both ratings and buttons. All rank tests have five operations. Both policies start with the literal 1 and then button zero between 1 and 5.

## Construction and proof

The literal fixes output reversal. The seven responses to the isolated test are 1, 5, 6, 0, 4, 3 and 2 in operation order. This divides the physical buttons into seven triples. Sorting each triple by button index defines three local positions without assigning any precedence. The optional shortcut uses the fact that exactly one function still has only two buttons after 20 such tests.

I searched for short experiments on these abstract positions, retained the successful templates, and checked them separately by evaluating their complete finite tables. A template alternates a rating digit and a position digit, beginning and ending with a rating. Positions 0, 1 and 2 refer to the unknown triple in sorted order. Positions 3, 4 and 5 refer to levels 0, 1 and 2 of a previously decoded triple.

Use only the subtraction triple for two expressions. The first template is `32504000412`. Its unreversed result chooses the second template.

| First reply | Second template |
| ---: | --- |
| 0 | `60320101302` |
| 1 | `51300052011` |
| 3 | `62410041523` |

The ordered pairs of replies are as follows, with level assignments in lexicographic order from 012 to 210.

| Style | Pairs |
| --- | --- |
| Priority | 04, 01, 02, 30, 14, 33 |
| Pending | 06, 05, 03, 35, 15, 36 |
| Immediate | 00 |

This identifies the execution rule, and for either structural rule the rank of every subtraction key. Stop on immediate. Otherwise ask one question per remaining function. The table in the buyer uses subtraction to identify capped sum, capped sum to identify minimum, subtraction to identify absolute gap, absolute gap to identify maximum, then subtraction to identify floor mean and agreement. For each step and each rule the six possible assignments give six distinct replies. The [checker](calibration_check.py) verifies these 72 local transitions and all 13 initial states.

Each step mentions only one unknown triple and one fully decoded reference. Replacing reference positions by their actual physical buttons leaves the same operation and rank at each position. No other triple can change the answer. Induction therefore covers all 2 × 6⁷ + 1 = 559,873 predictive possibilities after the functions are known. The recovered program evaluates every length, including every longer goal expression. Exact structural recovery is sufficient to force perfect predictive accuracy under the stipulated noiseless source and a correct interpreter.

## Lower bound for worst-case exact identification

For different functions f and g, test the ordered expression a f b g c. The checker enumerates all 343 triples of ratings and compares g(f(a,b),c) with f(a,g(b,c)). Every one of the 42 ordered mixed-function pairs has at least 55 distinguishing triples. The [receipt](calibration_check.json) contains the full witness counts.

A button's function is already identifiable with one operation. To see that its rank is also a predictive distinction in the structural laws, use it on the left and compare successively against the three buttons for one different function on the right. Count which comparisons group on the right. The counts by left level are 2, 1, 0 in Priority and 3, 1, 0 in Pending. The extra case is the level-zero tie. Hence the presence of a count of three identifies Pending, and each button's count identifies its level after the rule is known. Immediate always groups left. This proves distinctness without relying on same-function associativity.

These witnesses can be extended to any prescribed larger length. Maximum, capped sum, truncated subtraction and absolute gap all satisfy f(a,0)=a. Each dictionary thus has 12 eligible buttons. Any two dictionaries share at least three such physical buttons. Append a shared button with operand zero. Before placing it on the pending stack, a precedence evaluator performs some initial segment of the reductions that would have finished the original expression. At the new end it first applies the appended operation, which preserves the current rating. The remaining reductions then finish the original calculation. This argument permits an empty or full initial segment, either tie rule and any relationship between the appended key and the pending levels. Applying it repeatedly covers all four goal lengths.

For a fixed reversal there are 2 × 21! distinct structural functions and 21! / 6⁷ distinct immediate functions. The compulsory literal provides no information when reversal is fixed. The structural count alone is 102,181,884,343,418,880,000, greater than 7²³ = 27,368,747,340,080,916,343. Even an adaptive tree needs at least 24 informative purchases plus the literal. After full primitive calibration at least seven further purchases are necessary since 7⁶ < 559,873. These bounds concern guaranteed exact identification across the public prior. They do not bound average accuracy, preclude lucky predictions on a finite goal sample, or prove optimality of 29.

## Hidden-state witnesses and checks

Use the identity dictionary. With subtraction at level zero and capped sum at level two, both 2 − 5 and 0 + 0 show zero. Appending + 3 produces 0 and 3 under either structural law while the running evaluator gives 3 in both histories. Similarly 6 − 5 and 1 + 0 show one. Appending − 4 gives 5 and 0 under Pending, and 0 and 0 under Priority or immediate evaluation. Each contrast uses two separately reset completed expressions. The receipt includes their packed prefixes and continuations.

Run from the evidence directory.

```sh
python -B -m unittest infix.review.test_calibrate
python -B -m infix.review.calibration_check | cmp - infix/review/calibration_check.json
```

The 768 synthetic complete trials exercise 64 invented dictionaries with all three styles, both output conventions and both policies. The universal argument comes from the exhaustive local tables and relabeling, independent of those trials. No development dictionaries, grading expressions or learned models were used. This analysis checks black-box identification. Compilation and deployed interpreter correctness require separate verification.
