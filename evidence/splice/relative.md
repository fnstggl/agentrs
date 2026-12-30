# Two ways to freeze a relative response

**Engineering result only. D09 remains open.** Both programs compute the
same relation on the reversal regression. One groups past histories by
how they will respond. The other remembers the current answers to a set
of future experiments. Neither learns how to search from experience.
The signed output interface is a supplied change available to every
future competitor. It leaves the [earlier decision](decision.md) intact.

## What changes after the 25th observation?

From the original 16 words the [flat compiler](../lab/polarity.py)
receives four feasible responders. Up to renaming, two behaviors remain.
All early words use one of two signed parameters. The new reading selects
the second one. Its sign inverts the reply on six later goals, with the
same learned bit also controlling seven replies in the other direction.
The program has eight control states. The [independent reader](review/polarity_check.md)
checked every future word under either outcome by reachable-pair traversal.

| Export after cold fit at 32 | Lower branch, hits of 64 | Higher branch, hits of 64 |
| --- | ---: | ---: |
| Signed |64|64|
| Invert every orientation in the previously unmeasured class |64|64|
| Erase polarity in that class |58|58|
| Unsigned, four parameters |58|64|
| Fresh first consistent machine |64|64|

An initial test incorrectly expected unsigned fitting to miss on both
branches. For one branch a default zero on a still unmeasured class
happens to be right. Also, flipping a whole class and fitting again is
a symmetry for a strict vote, but changes the cold prediction where no
votes exist. The successful fresh control precludes a claim of advantage.

## Space depends on which computation is allowed

The [future-test compiler](../lab/continuations.py) constructed 22 of
31 requested programs. The [audit](compact.py) checked 193,191 local
equations for every reachable component separately and 90,112 reloaded
program steps. The 32 walks of length 128 per success check execution.
They are not independent evidence about learning. All 2,080 unordered
two-state pairs with repetition matched the flat relation on all words.

| Input | Minimum explicit joint states | Signed bits | Future registers | D01 nodes |
| --- | ---: | ---: | ---: | ---: |
| Regression |8|2|18|83|
| Addressed 5 |160|6|10|40|
| Addressed 15 |491520|16|30|100|
| Broadcast 5 |160|16|16|76|
| Reverse 6 |6|1|31|130|
| Reverse 7 |7|1|63|refused|

For size n the three reverse events cycle the states, exchange the
first two or collapse the last onto its neighbor. The cycle conjugates
the swap into adjacent exchanges, giving all permutations. By renaming
the collapse we can merge any chosen pair in either direction, reducing
each fiber to one representative before a final permutation. Thus we
can realize all functions, in particular every subset as the preimage
of state zero. The 2^n subsets give 2^(n−1)−1 nonconstant tests modulo
negation. Each distinct nonconstant test must be present in an
event-selected copy, flip or literal machine. Following the output wire
backwards for the entire test leaves exactly one such source. This
lower bound does not apply to arbitrary D01 programs.

Addressed 16 and broadcast sizes 6, 7, 8, 12, 15 and 16 hit slot 17.
Reverse 7 and 8 hit register 33. The flat diagnostic has a separate
256-state limit. The [second implementation](review/suffix_check.md)
also checks a two-event reverse witness and an explicit addressed
control. At size 15 this control uses 16 registers, 62 nodes and 1,055
bytes against 30, 100 and 1,668. It exploits a numerical address.
The compiler's work counter there is 43,245 source cells and component
lookups. It excludes normalization, comparing vectors, allocation,
code generation and auditing. No efficiency ranking follows.

Run from the evidence directory

```sh
python -m unittest splice.test_polarity splice.review.test_polarity_check splice.test_closure splice.review.test_suffix_check
python -m splice.reversal | cmp - splice/reversal.json
python -m splice.review.polarity_check | cmp - splice/review/polarity_check.json
python -m splice.compact | cmp - splice/compact.json
python -m splice.review.suffix_check | cmp - splice/review/suffix_check.json
```

The next question is whether a learner can locate an incorrect
prediction and acquire the missing distinction with only paid terminal
measurements. The prior [fixed sample method](../lab/predictive.py)
already closes empirical tests on a single instrument. Require direct
competition with that strategy and conventional fresh induction.
