# Learning page groups from breaks

There are 28! / (7!⁴ 4!) = 19,688,264,481,600 equally likely partitions per grouped law. Block one always opens without a break. Two blocks with heights summing to 9 through 12 expose group inequality for either rule. This recovers every group given enough comparisons. A marker instead gives a directed relation depending only on the second style. The display convention is visible on a clean opening.

## A useful comparison path and its blind spot

With heights 1,8,1,8,1,8, reports 2, 3 and 5 are adjacent inequality tests. Reports 4 and 6 are the same test if the previous block broke, otherwise forced breaks. All adjacent sums exceed eight. Changing group therefore always starts a new page, so the two reference rules coincide on this schedule forever. The same partition and either rule produce identical noisy distributions. On fresh blocks A1, B1, B3 with A and B in distinct groups the third block breaks under Header alone. Two blocks cannot separate the rules.

For an extra diagnostic try A6 B3 A4 A1 A1 B7. The clean strings for same group, different Neighbor and different Header are 001001, 010010 and 010101. The minimum distance of three tolerates one inversion after polarity calibration. A dynamic program retaining each attainable distance triple per joint page state proves this optimal among two-style six-block scripts. Given unequal groups, A1 B1 A3 A4 B2 B1 maximizes the distance between rules at four.

## A finite bound, with feedback

Even with polarity known, after 16 purchases exact identification of a uniformly drawn grouped rule and partition has success at most **.74615**. Disclosing the rule raises this upper bound to **.79073** for partition recovery. This is an average over layouts and noise. It holds for adaptive orders with unlimited computation.

1. The two openings give no structural information. In each free order only the last five bits carry information. Propagate all attainable used heights with and without a gap after every sample. Each gap vector is attainable for fresh distinct styles, assigning each new style from two groups according to the desired comparison. Repeated styles can restrict the choices. Among 8⁶ height words there are 823 clean report alphabets, with maximum size 20. Every alphabet embeds in one of five listed in `SHAPES` via permutations and complements of the five bits. The program checks all embeddings. The noise respects these isometries.
2. For each covering alphabet, let P be the binary symmetric channel at .05 and choose an auxiliary Q mixing its rows. The weights are positive integers. Numerical fitting picks them for a tighter bound, but any such weights give a valid inequality. In a null experiment use Q in the appropriate coordinates, conditional on each chosen order and observed past. Copy uninformative replies unchanged in law. Under this null the device index is independent of the transcript, so any decoder succeeds with probability at most 1/M for M equiprobable possibilities.
3. Write L for the likelihood ratio of the actual experiment against the null. At any threshold t, success is at most t/M plus the actual expectation of max(0,1−t/L). For t a power of two start the score at −log₂ t. Each report adds log₂(P/Q). Use terminal value max(0,1−2⁻ˢ) at score s. Backward induction upper-bounds the expectation by taking the largest conditional mean over every covering alphabet and clean row at each step. This relaxation even allows row choices depending on the hidden layout and likelihood ratio.
4. Round each log increment upwards in units of 1/256 using integer power comparisons. Round the terminal and continuation values up in billionths. Clamp scores above 12 to the upper value one, and below the minimum score that could reach zero even with all remaining increments maximal to zero. The receipt gives integer bound numerators and denominators. At 32 the simpler uniform-null test using the Hamming ball with a fractional final shell still gives an error floor about 2.87×10⁻¹¹ for both laws pooled. This offers little practical restriction.

## Forecasts versus structure

A wrong program can easily exceed .90. These are exact population calculations, weighting all 23 scored positions. For each of the two formatters propagate used lines and the reference group, plus the previous style's pair of groups for persistence. Sum integer transition multiplicities over fresh heights and style categories. The transition denominator is 224 for independent blocks and 1,120 for persistent blocks.

| Change from the correct program | Independent | Persistent |
|---|---:|---:|
| Exchange two styles between groups, Neighbor | .95035 | .97345 |
| Exchange two styles between groups, Header | .95169 | .97291 |
| Correct partition, other rule | .95781 | .97575 |

A weak rigorous quality bound also survives a late reversal refit. With known rule, distinct balanced partitions differ on at least 48 ordered style pairs. At least two original groups split, each losing at least six unordered co-memberships, with as many new ones gained. At block two a differing pair changes the answer for 26 of 64 height pairs. At every later tick the preceding two heights can force a break immediately before the test. Exactly 40 of 512 height triples force that break and expose the next inequality. Average the two style processes, multiplying by .7 for an independent second style. This gives pairwise forecast distance at least

    d = .7 × 48/784 × (26/64 + 22 × 40/512) / 23 = .0039596.

Complementing either forecast cannot reduce this bound, since at block two alone the remaining 38 of 64 height pairs guarantee agreement. Decode the frozen graph by the nearest partition under expected Hamming distance modulo complementation. A wrong decoded partition requires at least d/2 error for either display orientation by the triangle inequality. Thus the 16-order known-rule converse gives mean loss at least .000414 even after additional evidence selects the orientation. This rules out population perfection only.

## Exact reduced experiment

On 12 styles in four triples, enumerate all 15,400 partitions, both rules and both display directions. Weight each signed hypothesis by 19 per match, sum integer evidence, and use the first maximum with forward orientation then Neighbor winning ties. Four synthetic layouts share their noise across schedules and rules. In the alternating experiment each free order takes six distinct random styles. The diagnostic replaces the first three free orders with the balanced two-style probe on three disjoint pairs. Independent uniform orders are a separate schedule.

At 16, the alternating orders isolate the true partition in all four examples, but each has both clean law aliases. The tie choice scores about .963 on Header. The three diagnostics recover both rules in each example. Uniform orders leave 2 to 83 clean aliases at 16, then one at 32. These examples illustrate schedule dependence, without a success-rate inference for 28 styles. Each JSON row gives clean alias count, best paid errors, number tied, true signed posterior mass, indicators of correct partition and full rule, then independent and persistent hits out of 2,944 each. Each schedule costs 320 moves at 16 or 640 at 32.

Run from the evidence root in one CPU thread. The recorded computation used 8.66 CPU seconds and 92,432 KiB peak including exhaustive reduced analyses. No deployment solver timing is claimed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest pages.review.test_ability
python -B -m pages.review.ability
```
