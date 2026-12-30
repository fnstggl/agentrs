# Exact linkage limits

These calculations use the public law and the ordinary independent
inspection distribution. No development groups or measured labels
enter. The two externally certified calibration fixtures set the code.
They are excluded from the likelihood.

## Full information

For a fixed true wiring let V be a channel's calculated level and B
its observed value. Write n_b/16 for the probability of level b under
an independent event. The numerators for direct, range and peak are
(4,4,4,4), (4,6,4,2) and (1,3,5,7). Each follows by enumerating the
sixteen input pairs. Because the wirings are permutations, channels
use disjoint independent inputs. They are independent conditional on
the link status, including after integrating the substitutions. The
prior link probability is one half. Conditional odds of a link are

```text
(2/5)^9 × product over V_j=B_j of (1+24/n_{B_j}).
```

On a disagreement add zero. On an agreement add the weight for B.
Report linked exactly when the sum reaches the cutoff. All three
decisions are exact over the nine-channel domain.

| Law | Hit weights for levels 0,1,2,3 | Cutoff | Max sum | Bayes accuracy | Best using hit count alone |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct | 1,1,1,1 | 5 | 9 | 0.926132 | 0.926132 |
| Range | 6,5,6,8 | 26 | 72 | 0.920401 | 0.919157 |
| Peak | 21,15,12,10 | 56 | 189 | 0.907737 | 0.899005 |

For each multiset of at most nine agreements the reader compares
2^9 times the product of n+24 with 5^9 times the product of n.
There are 10, 220 and 715 cases after merging equal frequencies.
No exact likelihood tie occurs. These integer weights preserve
decisions. Posterior probabilities and likelihood rankings can change.

The largest hit weight is minimal among integer additive rules with
zero disagreement weight and one common threshold. Each level alone
can cross the threshold with enough repeated agreements, so every
weight must be positive. Equal-frequency levels may share a weight
by replacing all of them with one representative. We can require
weights nonincreasing in n. Swapping an inverted pair of weights
can only threaten a positive case with more low-odds hits, or a
negative case with more high-odds hits. In either event swapping the
counts preserves the required label and gives exactly the new score
under the old weights. Exhausting smaller sorted vectors then proves
the stated minimum.

The linked and unrelated channel masses for a hit at b have common
denominator 1,280 and numerators n_b(48+2n_b) and 5 n_b². All misses
share one likelihood ratio. Summing the larger of the two full
nine-channel masses per histogram, including its multinomial
multiplicity, and dividing by two gives exact accuracy. A second
calculation convolves the integer score distributions. The tests
separately enumerate the event, unrelated event, substitute event
and reporting choice for one channel. The oracle still cannot identify
every latent link. The values are population expectations and do
not bound individual empirical samples.

## Missing source controls

Supply the correct X alignment and all X and B values while hiding Y
for range or H for peak. Other independent nuisance columns cannot help.
At X = x, let d be the number of dropped levels giving output b.
The conditional linked and unrelated probabilities for B=b have
numerators 12d+2n_b and 5n_b over 80. The joint X,B denominator is
320. Integrating independently per channel is valid because the
dropped indices are also a permutation. The same histogram calculation
gives limits for arbitrary predictors of these visible values.

| Law | All aligned X and B | Only aligned X equals B |
| --- | ---: | ---: |
| Direct | 0.926132 | 0.926132 |
| Range | 0.648759 | 0.552062 |
| Peak | 0.795917 | 0.764390 |

The `omitted` tables in [limits.json](limits.json) give integer
scores indexed by x then b. Sum all nine entries and compare to the
inclusive cutoff. Direct enumeration verifies all 715 reduced
likelihood histograms for range and 11,440 for peak. The reduced
range case has one tie histogram, assigned linked. The peak case
has none.

The starting feature vector keeps only X_i=B_i at the same index.
For a fixed known permutation p, conditional on X the chance of a
positive equality bit has numerator A[s,t] = 12d(t,s)+2n_s over 80,
where s=X_i and t=X_p[i]. A negative bit uses 80−A. Around a cycle,
summing over the four possible values at each position gives the
trace of the product of those matrices, divided by 320 to the cycle
length. Independent cycles multiply. The unrelated bit probability
is 1/4. The reader sums the two-class decision over all 512 patterns
and all 30 cycle shapes. A shape with m_j cycles of length j represents
9! divided by the product of j^m_j m_j! permutations.

With the actual permutation revealed but only these comparison bits
usable on a fresh pair, the uniform prior average optima are 0.666697
direct, 0.514666 range and 0.584522 peak. The `no_wiring_one_pair`
entry also averages over the unknown permutation before making a
decision, using exchangeability of same-count patterns. That weaker
entry assumes no other evidence from the same machine.

## Explicit collisions

Set every X to 1 and every B to 2. All nine starting comparisons are
false under every wiring. Hold H at 1. Switching Y from 1 to 3 changes
the range decision from unrelated to linked. Hold Y at 1. Switching
H from 1 to 2 does the same for peak. The first member of each pair
has no calculated hits and odds 512/1,953,125. The second has nine
hits and odds strictly above one. All reports have positive probability.
The two different decisions are certified by conditional probabilities,
without sampling a noisy adjudication. A rewired direct example rotates
X=(0,1,0,1,0,1,0,1,2) by one. The rotated B and the all-three B both
give nine false starting comparisons, but only the rotated one agrees
with the actual calculation.

Run from the evidence directory.

```sh
python -B -m unittest reconcile.test_limits
python -B -m reconcile.limits | cmp - reconcile/limits.json
```
