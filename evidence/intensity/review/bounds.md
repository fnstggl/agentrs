# What a sign-blind path loses

These are population calculations for new inputs with the eight development
devices held fixed. Equal weights go to 16 ticks per order and to each regime.
The evaluator grants the true calibration, tick and regime to each predictor.
No design or solver receives this information.

| True rule | Restricted prediction class | Mean accuracy ceiling | Range across devices |
|---|---|---:|---:|
| Motion | Unchanged by independently reversing any frame | 66.06% | 63.15–68.57% |
| Window | Arbitrary function of current frame at the given tick and regime | 59.31% | 52.10–65.71% |

The first class includes arbitrary heads on Window features. A history of
squared projections still discards the relevant signs. The second includes
all memoryless two-projection fits. These ceilings do not limit unrestricted
frozen graphs, or realized performance on one finite goal sample.

## Short witnesses

Set u to twelve fours, v to alternating 4 and −4, and delays to 1 and 2.
The frames 64, 256, 3841, 1024 give p of 0, 16, −16, 32 with q always zero.
Repeat each two-frame pattern to form a legal eight-frame order.

* Patterns [256,256] and [256,3841] have identical Window features.
  The true Motion outputs differ by 1024 times the first gain after tick one.
* Patterns [256,64] and [256,1024] have identical Motion features.
  The true Window outputs differ by the same amount after tick one.

Every separation exceeds 320, so even refitting an arbitrary common head
cannot satisfy both readings. For a balanced pair extended to 16 frames the
best accuracy is at most 17/32. These pairs are explicit witnesses, with
their own distribution. The population results above integrate the full
goal law.

Motion and Window have equal noiseless outputs for the first min(d,e)
frames from reset. When the earlier path is nonzero, repeating a frame
aligned to its projection as the first and the first delayed input
separates them at min(d,e)+1. The cross term has nonzero amplitude and
the other delay has not arrived yet. For the example, tick two is
shortest. The first two orders have no such comparison. A discretionary
separator requires three purchases including anchors, or 54 moves.

There are also genuine aliases. Reversing either whole axis leaves both
rules unchanged. A singleton unit vector on any coordinate has identical
squared response on every legal frame, so Window cannot identify its
coordinate even from noiseless exhaustive queries. Window also permits
exchanging both paths and their gains and lags. Each encoded path is
bounded by 192 squared, hence both fit in the specified base-40000 output.

## A finite price obstruction for identification

Choose legal axes equal to the first two coordinate vectors, lags 1 and
2, and identical coefficients in an equal-prior Window versus Motion test.
Reveal these nuisance parameters to the buyer. The first two orders have
identical distributions. For every subsequent order, the Euclidean distance
of the two mean vectors is bounded by

    D = sqrt((2a)^2 + 6 (2a+2c)^2) <= 13.5

using gain magnitudes a and c. The difference is zero on tick one, at
most 2a on two and at most 2a+2c on each remaining tick. The order
[4,4,2,2,4,4,2,2] realizes every bound at once by making the products of
the two lagged paths have opposite signs.

One fresh scalar observation of mean ±D/2 and standard deviation 160 can
simulate any legal order conditionally on the paid history. Given the order's
mean difference vector delta, multiply the scalar by delta/D, add the
midpoint of the two means and independent Gaussian noise of covariance
160² times (I − delta deltaᵀ/D²). This is positive semidefinite. Repeating
the construction simulates adaptive policies too. Repeating the maximizing
order and projecting along its difference attains the corresponding test.
The optimal success is the standard normal CDF at sqrt(n−2) D/320, at
most 56.28% for 16 orders and 59.14% for 32. This weak pair concerns
identity. Its small outputs can easily fall within the accuracy tolerance.
It cannot establish a general performance deficit on the pilot.

## Population derivation

Relabel paths by near and far delay d < e. In the persistent regime, an
interval of length m has no redraw with probability (7/10)^m. On that
event squared projections at the ends agree and the relative sign has
mean (1/7)^m. With any redraw the earlier unsigned pattern is independent
uniform and its relative sign is fair. The same calculation in the uniform
regime always uses the redraw branch. Disjoint intervals have independent
sign innovations, even conditional on all the unsigned patterns and
redraw indicators. Signs are defined modulo reversal of the entire frame.

For Motion let the near sign product be U and the additional sign product
between the two delays be V. The far sign product is UV. Conditional on
the above information, U and V are independent with nonnegative means
alpha and beta. A lag is dangerous if the gain magnitude times the product
of the absolute projections at present and delayed times exceeds 80.
Its two sign outcomes differ by more than 320 holding the other fixed.

* If the far lag is dangerous, reveal U. Correctness then requires the
  right V and error is at least (1−beta)/2.
* If only the near lag is dangerous, reveal UV. Optimally guessing U has
  average success (1+max(alpha,beta))/2. This follows by taking the larger
  of the two masses for each product sign. When only one lag is available,
  the corresponding error lower bound is (1−alpha)/2.

The code counts these disjoint events using the exact joint histogram
of both absolute projections over 4,096 frames. It conditions on the two
intervals having no redraw or some redraw, then averages the error lower
bounds over their probabilities. It uses no estimated projection or
sampled future label.

For Window the current contribution is known. With only the near lag
available its delayed contribution is either a copy of the current squared
value or an independent draw. With both available the two intervals give
four possibilities. Both are copies, only the near one is a copy with a
fresh far value, both delayed values share a fresh frame, or both are
independent. For each current frame the best forecast covers the largest
mass in a closed width-320 interval over those possible delayed sums.
The code sorts outcomes using the exact rational values of the saved
binary64 gains. It treats the noiseless formula as real arithmetic.

From the evidence directory run

    python -B -m intensity.review.limits
    python -B -m intensity.review.restricted
    python -B -m unittest intensity.review.test_intensity_review

The first module uses only constructed cases. The second uses the eight
draws in ascending group order and never samples their goals. Tiny cases
enumerate every path of three two-coordinate frames and compare against
the bounds. Integer-gain histograms independently recover the continuous
interval calculation on the constructed case.
