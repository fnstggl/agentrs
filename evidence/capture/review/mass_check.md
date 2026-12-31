# Counting the ordered source draws independently

The [reader](mass_check.py) uses Python and NumPy. It reads the original acquisitions for the four buyers, recomputes each compatible support from the input and response arrays alone, and then inspects the corresponding receipt. From the evidence directory, after extracting or reproducing the acquisitions, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest capture.review.test_mass_check
python -B -m capture.review.mass_check capture/.cache | cmp - capture/review/mass_check.json
```

## Counting argument

For each possible sign, multiply the replies by that sign to recover the requested maximum. Enumerate the ordered expressions on the measured rows. Group identical vectors by exact equality and retain their multiplicities. At every tick a nonzero maximum must be a payload from this reset. Any strict rise over the preceding maximum must be a current write, since both registers were bounded by the old maximum. The preceding maximum at reset is zero. These two requirements filter unordered payload pairs.

For each remaining pair and law, first keep a pair of masks of possible trigger indices for each ordered register state. On a transition, intersect each mask with the exact strict comparison or its complement. Keep only next states with the required maximum. At a merge, take separate unions for the two masks. Every actual pair survives this relaxation by induction, but combining two separate projections can allow spurious pairs.

To resolve this dependence, fix one surviving trigger at a time on the smaller side and replay all logs. Each state now has one bit set per surviving choice of the second trigger. The first write decision is deterministic at that state. The second mask splits by the other comparison. After enforcing the exact maximum, unions at a common state preserve precisely the possible second-trigger choices. At each reset merge those masks into the single initial state, retaining the same trigger identities throughout. Every surviving bit gives one feasible class pair. This pass has no search cap.

Restore the two trigger and two payload multiplicities. When payload classes differ, their two orders have identical support under register exchange, so double this count. Equal payload classes already include both trigger orders. For the canonical check group the resulting ordered cells up to exchange. The raw count uses one feasible signed column per match. With N = (3,840 × 120)² ordered structural draws per law and sign, a single structural draw has mass 1, either fixed orientation on column zero has mass 2N and each signed alternative route has mass N/5. This denominator corresponds to the balanced prior for one device. An all-zero response invokes the positive orientation convention and requires separate treatment for a posterior claim. No measured prefix had such a tie.

## Why the signature check is sufficient here

Per unordered triple of columns, a trigger has at most 51 arithmetic forms. Two additive operations give at most seven sign patterns. A pair of extrema gives the two equal-operator flattenings and six mixed forms. With one additive and one extremum node, each of the two root families contributes 18 forms from three choices of the single column, two extrema and three signed additive arrangements. Across 20 triples the upper limit is 1,020. For each of 15 column pairs a payload has at most five forms, counting the two subtraction orders separately.

Every measured prefix attains both upper limits on the actual input rows. Thus grouping by measured vectors exactly separates all these arithmetic classes here. The membership check stops if the limits are missed. It maps each retained expression back to these classes, validates connections and sign, rejects duplicates and checks individual masses, canonical count and shortlist coverage. The ordered-count argument itself only requires equality on the measured input. Different arithmetic controllers can still have identical visible behavior.

## Scope of the receipt

The [receipt](mass_check.json) includes 640 principal prefixes and 240 additional active prefixes. Its hash binds each prefix identifier and input-response digest to the recomputed sign counts, total count, prior mass and sign flag. Across the 880 checks the reader recovered 2,315 canonical entries and matched all 1,049 retained entries. Five capped shortlists omit classes despite complete counting. The sole prefix with both laws compatible was paired group 7 Copy at 16, with 74,368 Guard and 56,352 Copy draws at negative orientation. The 32 active structural cases total 4,096 ordered draws at each of 16, 24 and 32. Those counts cannot grow as observations are added and were unchanged for each case.

Work fields sum the numbers of expression signatures, surviving payload pairs before either law, law-specific pairs passing the relaxation, and first-trigger signatures replayed. These are reader operations. No native solver, panel generator, hidden case identifier or fresh goal enters reconstruction. The check covers mass and membership in the acquisition records. It does not verify delivery order, complete future behavior, subsequent selection decisions, historical timing or the applicability of the marginal prior to a decision informed by sibling cases.
