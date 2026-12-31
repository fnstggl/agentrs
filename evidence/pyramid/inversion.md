# Exact membership tests and general fitting

For any fixed tree the running sum of Carry outputs equals the
Drop result on the wire-wise sums since reset, by induction up
the tree. Each node rounds the sum of its children's cumulative
outputs down after dividing by three. Thus an arbitrary nonnegative
sequence of differential readings can aim at specified cumulative
perturbations. At each stage in a star the common offset is three
times the frame count. Use the difference of the next desired
perturbation from the previous one plus three. All actual readings
are in 0 through 6, since the negative role is fixed in a purchase
and the other perturbations are all nonnegative. Drop can take each
frame directly.

Drop carries a deficit of one from a single negative deviation of one
all the way to the root. A unit increase at another wire cancels that
deficit exactly when both wires share the first divider. A negative
and a positive deviation of three survive the first layer as minus
and plus one if they do not already cancel. The equivalent test at
the second layer checks joint membership in a group of nine. Constants
are invariants of either meter starting at reset.

The diagnostic at wire zero tells Tap by its absence of a dip. Carry
responds to the dip and subsequent increase with 2,4. Flat and Drop
produce 2,3. A Flat meter must accept all of the next twelve pair
tests as matches, which cannot be consistent with the nine-slot
block size. The equal-size star pass therefore distinguishes them.
At most 7+5 purchases resolve the two large stars, then 2+2 within
each of three blocks. With the openings and diagnostic, 27 purchases
suffice on every legal tree. All intervening decisions reconstruct
the partial stars from their own ordered measurements. Unseen slots
are assigned in ascending order. A separate full-data method can
also start afresh on the complete prefix.

During synthetic testing the original implementation of the Flat
control waited for the end of the star to check excess size, but
committed to the non-tree result at the first incomplete star with
too many matches. On reconstructing through seven orders it tried
to interpret the first padding order as a comparison. Both display
orientations reproduced this error. Now the size test follows each
whole batch. No pilot orders were collected until the twenty synthetic
tree pairs, controls, all Tap assignments and D01 checks passed.

## Ordinary pooled baselines

Use the same implementation on every buyer. Include the original,
best of 26 taps, natural-order Drop and Carry and best of this fixed
library, honoring the published tie order. Use the calibration sign
indicated by zero for structural search. Compare an independent
permutation search from the ordered log at 16 and a second from all
32 with the new evidence. Run both an ordinary and a wider search at
each cap. Use 20 and 80 random restarts per law, 500 proposed swaps
per start with simulated annealing and a final pass over the 351
pairs, keeping improving changes. Each run includes the two tree
laws. Keep Flat and the best tap on ties. Search uses integer counts
of incorrect displayed readings, a fixed random tape for each budget,
and no host order or labels. Report actual considered, accepted and
duplicate swaps. Include best legal direct reconstruction wherever
available and apply the star inverse in a fresh process for the
Stars purchases. Keep the factor introduced by stronger search
separate from the accuracy of the buying procedure. No learned
superiority inference if an exact conventional solver succeeds.

Score the refits from the actual bytes under the public protocol.
Compare against the full goal projection of the Flat feature, a
privileged exact tree or appropriate control, an inverted-output
sentinel and first versus subsequent readings. Actual programs use
one-dimensional integer fields at the frame boundary. Figures do
not count nonterminal token outputs as answers. The table stores
only counts, commitments and compressed structural artifacts.
Keep diagnostic programming and measurement errors separate from
structural superiority.
