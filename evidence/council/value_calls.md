# Fixed deployment calls for the learned buyer

Use a paired-difference regression for every method and each of
100, 1,000 and 10,000 paired trials. Divide feature differences by
the population standard deviation across both actions in all training
devices at that dose, floored at 1e−8. Fit without intercept since
the two actions share their pre-intervention state. Use NumPy
default_rng(8100000+h).permutation(n) for scrambled credit and
sum-of-squares ridge .01 as declared. Preserve generated orders and
return differences. Compare the same 256 validation rows per history.

All buyers first use both public openings. For each purchase index
i from 2 through 31 use the next getrandbits(64) of Random(382612)
as menu seed. A separate Random(382613) chooses uniform indices
for Zero. Deploy Zero, Two100, Two1000, Two, One, Scrambled, Blind
and Uncertainty on all 40 cases. The unmarked regressions have
10,000 trials. All but Blind use the fixed 1,000-practice
exception model. This dose measures **additional investigation**
experience. Blind never uses a bit to choose its orders. Its log
omits a response forecast, as distinct from a calibrated blind
prediction. Record candidate menu, probabilities on the actual
display scale, utilities, policy logit transformed to a probability,
chosen index and evidence hash before observing the next reply.
Measure a separate reset execution of Two reusing paid outcomes.

At each prefix on the Two histories, recompute all six rankings
with only the openings and neutral padding (withhold later
evidence but keep the actual exposure counts and length) and
with the post-opening replies of the next cyclic group in the
same evaluation case. Assess the menu as well as the chosen word.
Also compare masking all post-opening outcomes by repeating
the two opening measurements alternately on the actual words.
These are sensitivity diagnostics on known prefixes. They cannot
predict what a host would have answered on alternative words.

For every purchase policy run the primary Both generator with
unchanged 16 lock, 32 recalibration, same-prior fresh 32, and
ordinary competition including projected, point and conditional MAP
at both prefixes. On Two also run the entire original and revised
all-bank evaluations, the anchor challenger, starting graph and
true-structure ceiling. Keep raw deployment eligibility. The
previous four schedules remain independent competitors in the
acquisition comparison. Log physical, setup and per-path costs.
No resampling after outcome inspection.
