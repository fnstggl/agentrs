# Resolver deployment and intervention readback

All 160 paired buyer histories, both commitments, 13 arms and all grades
reconstruct. This covers 4,160 exported programs and 798,720 held predictions.
The largest graph uses 96 nodes and 12 cells. There are no cap failures.

The term reader takes saved practice weights and proposed terms as inputs.
It reconstructs the history assignment, ranking of proposal classes, public
random pair and inventory of reachable term indices. It checks recorded edit
sequences, choice of the lower-loss restart, charged counts, event prefixes,
response commitments, and the conditional probability of the realized next
bit by ratios of successive evidence values. The first bit has probability
one half and determines the one-bit head. Probabilities agree within 3e−15.
This checks consistency with the recorded evidence. Training, independent
prior inference and every underlying optimizer proposal are separate checks.

A different implementation assembles each D01 graph from term pairs and
checks its exact bytes and digest. On each token the reference first decides
whether the old address was vacant, equal to this key or different. The
address and flag updates use that same decision. The reference evaluates
each vote from an empty state on all 32 bought inputs and 128 long orders.
It agrees with execution via the separate reader used in the pilot. Every
grade, eligibility test and quality, including the frozen graph at 32, agrees.

## Causal contrast

The active list is precisely the selected dynamic slots that can write an
address when vacant. The sham toggles rewriting a key only if the same key
is already there. It is an identity on the full register state. The cut
leaves the initial address at −1 forever and still permits writing a flag.
For clauses 9 and 25 it therefore reads the last accepted flag. The comparison
tests the role of first-key memory, with the choice of this language and
surgery supplied. It does not isolate the source of those learned weights.

Every sham and restoration agrees on the full trace. Restoring the changed
bits returns the identical serialized program. The cut changes 6,324 of
8,192 long outputs across the changed laws at 16 and 6,505 of 8,192 at the
fresh 32 fit. These are paired evaluations, sharing installations and goals
across buyers. Each receipt's intervention rows give the number of selected
dynamic slots, the number affected, changed paid outputs and changed long
outputs, in that order. Both counts are given for each 16 and 32 commitment.
The sham and cut keep cell and operation counts fixed.

## Report check

The rollup reader independently reconstructs all 420 score cells from
32 archives, matching buyer and history identifiers, deadlines, censoring,
four-history clusters, live differences and 87,570 comparisons. Recorded
resource aggregation is checked without remeasuring clocks. The simultaneous
radius of 2.745 is wider than the full one-sided quality range. The two
random arms have distinct risks on all 320 profiles. The name `random`
denotes the search arm and `random_pair` the random pair of learned-language
clauses. The reader checks them separately in the tables, diagnostic losses
and contrasts.

For each comparison of two register programs, a separate integer recurrence
counts words over all 20 tokens using the pair of old addresses and pair of
old binary values. It weights lengths 12 through 18 equally and shares the
computation across common permutations of the masks. This recovers every
reported distance to the conventional posterior mean using the marginal
already checked in the pilot. The maximum absolute discrepancy was below
1.3e−15. These are diagnostic expectations, with no new acquisition or
held evaluation supplied to any estimator.

## Reproduction

From the evidence directory use the same single-threaded environment as the
pilot. The first two commands print `terms_read.json` and `terms_fixed.json`.
The rollup reads these stored receipts along with the pilot receipts.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m resolver.review.terms_read resolver info challenge
python -B -m resolver.review.terms_read resolver coverage passive
python -B -m resolver.review.rollup_read
python -B -m unittest resolver.review.test_terms_read
```
