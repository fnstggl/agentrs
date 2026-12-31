# Independent check of privileged quadratic projections

This is an evaluator-only reconstruction. The procedure consumes fixed
release specifications and never sends coefficients or answers to the
learner. It checks all 80 Uniform and Design records. The 48 single-contact
controls have no projection diagnostic. All 32 structural records include
four privileged references at both paid depths, giving 256 checks of fitted
sign, hits and known-sign hits. Those archives contain counts only. The
reader also verifies all 320 live and cut deployment masks bit for bit
including controls. It scores the integer specifications directly and
checks their byte commitments. It does not execute the compiler, recover
unquantized estimates or measure the original clocks.

## Finite calculation

Split the five physical layers at the 12th bit. In the first block enumerate
every path to the boundary, and in the second every path from the boundary
to any terminal. An upward subset union computes the possible boundary
tracks on all 2¹² and 2¹⁸ assignments respectively. Track set s on the
left and t on the right give output +1 exactly when their intersection
is nonempty. Apply a signed Walsh transform to each indicator of each
boundary set, using high half minus low half for the positive bit. A left
row, the 8 by 8 output table and a right row contract to a signed sum
over the full 2³⁰ assignments. Integer arithmetic covers the intercept,
all 30 main effects and all 435 physical pair terms. The receipt records
their numerators, pairs in lexicographic physical order.

Only 30 of the 60 time-labelled positions participate at a noninitial tick.
The rest have zero coefficients. Staged uses the earlier frame for exactly
the first 12 edges. The references force its first answer from reset. The
held set includes persistent inputs, so independent-input coefficients
do not optimize this evaluation distribution. Moreover these are squared
projection coefficients. They supply no upper bound for classification
after thresholding and do not represent a legal discovery result.

## Results

The 24 largest magnitudes have three tie groups of 6, 6 and 12 terms.
Ranks 24 and 25 have numerators 45,921,150 and 43,608,186. The selected
set is unique despite internal ties. Its energy is .073931 of the full
.215435 pair energy. The table gives term counts out of 192 per row,
followed by known-sign hits out of 32,768 per structural cell. The
sign column counts correct nonzero signs. Located keeps the learned
support with true coefficients. Top uses the true 24 highest magnitudes.

| Buyer | Rule | Nonzero truth | Sign | Top overlap | Main | Located | Top | Dense |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | Through | 154 | 95 | 15 | 24538 | 24710 | 25808 | 28094 |
| Uniform | Staged | 101 | 76 | 13 | 25157 | 25294 | 26293 | 28480 |
| Design | Through | 139 | 79 | 13 | 24538 | 24705 | 25808 | 28094 |
| Design | Staged | 81 | 67 | 10 | 25157 | 25287 | 26293 | 28480 |

All disagreements between the fitted and known flips occur at Design
Through 32. Main and Located choose the wrong flip for 692205 and 692206.
Live and Cut both do so for 692203 and 692205. The Cut-only disagreement
on 692206 is particularly consequential.

* At 16, Live and Cut both disagree with 72 of 128 paid readings before
  inversion. At 32 the respective counts are 129 and 128 out of 256. A
  tie selects direct, so only Live uses the true flip of one.
* Their unflipped goal bits differ in 64 positions. Under the true flip,
  Live gains 35 hits and loses 29. It scores 2910 to 2904, a gain of 6.
  Under the fitted flips it scores 2910 to 1192. Of that 1718-hit gap,
  1712 arises from applying the opposite flip to Cut. At a common direct
  flip the effect reverses to −6.
* Across all eight Design Through installations at 32, the fitted difference
  is +1733 hits. A shared correct flip per installation gives −11. The
  operational score is valid under its refitting rule. It does not isolate
  the contribution of the pair terms with calibration held fixed.

The diagnostics compare exact integer scores and half-threshold ties.
Reported squared magnitudes use relative tolerance 1e−13 and absolute
tolerance 1e−15 for floating-point summation. Other counts and stored
coefficient vectors matched exactly.

```sh
python -B -m unittest conduit.review.test_projection_check
python -B -m conduit.review.projection_check | cmp - conduit/review/projection_check.json
```
