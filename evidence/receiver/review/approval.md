# Direct acquisition and direct agreement

This independent conventional benchmark uses paid terminal replies,
the public guard language and the same prior as [the cold solver](solver.md).
It has no goal simulator in the decision path. It accepts no model
checkpoint, hidden policy, group ID or task seed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p receiver/.cache
export RECEIVER_LIB="$PWD/receiver/.cache/libreceiver.so"
export RECEIVER_APPROVAL_LIB="$PWD/receiver/.cache/libapproval.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/solver.cpp -o "$RECEIVER_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/approval.cpp -o "$RECEIVER_APPROVAL_LIB"
python -B -m unittest receiver.review.test_approval
```

Use `receiver.review.approval.Posterior` with the original append and
propose interface. The openings identify orientation and Route.
For purchases 3 through 16 the buyer maximizes binary entropy over
unseen **direct** questions. For total compatible prior mass M and
mass v voting one, minimize |M−2v| then canonical code. Complementing
all votes preserves the optimum. Linear mass stays in the denominator
while compatible. Route uses the first unused direct code. The
`direct_only` flag marks this phase. At 17 through 32 delegate to the
original entropy buyer over all remaining codes. The implementation
charges the full solver vote computation on both direct and fork codes
even in the restricted phase. `ranked_queries` counts the final eligible
comparisons, with the original Route shortcut.

## A separate cold decision on any common tape

`approval.fit(x,y)` returns a legal model and stats. After commissioning,
use Route when identified. While no unsigned change is required the
compatible fixed-orientation linear control retains at least half of
the posterior mass and maximizes binary agreement pointwise. Both
branches are marked `engineering`. Otherwise the structural prior has
equal mass per compatible triple. The reader reuses the original
solver's grammar, exact compatible sets and vote counts.

Choose a **single compatible triple** minimizing posterior expected
Hamming loss over all 256 direct replies. Among all direct-optimal
triples minimize posterior expected Hamming loss over all 8,192 forks.
Break remaining ties by Latch then lexicographically smaller approval
and eligibility guards. This differs from drawing a program, voting on
the goal set or scoring possible queries for information gain.

For any question the zero answer earns M−v units of agreement and the
one answer earns v. Start all forks with the zero credit, then add
2v−M exactly when the model replies one. In a fixed proposal-flag
block, x is the initial context, z the replacement and y its reversal.
When A(x) is true, add the increment if A(y) is false. Otherwise the
contributing pairs are the Cartesian product of initial denials with
D(x) true and approved replacements with A(z) true. Recheck additionally
requires D(z). The first terms are constant for a fixed A. In Latch the
second term can be summed by row before trying D. Recheck iterates the
set bits of its compatible accepted replacements separately for each
entry. All compatible D choices of every direct winner are scored.
Signed 64-bit totals suffice since even 8,192 × 2 × 26,880² is below
2⁴⁴. Dividing agreement totals by the appropriate question count and
by M gives the two posterior expected agreement fractions. These losses
weight distinct canonical contexts uniformly. They do not optimize
longer unseen-history scores.

## Accounting and limits

The standard solver fields track complete conditioning and votes. For a
structural decision the extra `work` fields have the following meanings.

* `direct_scored` counts distinct approvals evaluated on 256 contexts.
  `direct_ties` counts best approvals, `direct_models` the number of full
  triples with those approvals. `fork_ties` counts joint best triples.
  `direct_agreement` and `fork_agreement` are integer optima.
* `mask_words` counts extra 64-bit support positions scanned.
  `side_visits` counts approval occurrences across both passes.
  `fork_slices` counts best approval and mode occurrences, each using
  one 8,192-position loop. `early_terms` and `latch_terms` count added
  increments during these loops.
* `fork_candidates` must equal `direct_models`. Each visits eight
  proposal-flag blocks. `retry_entries` counts eligible rows visited
  in blocks with an accepting replacement. `recheck_terms` counts the
  individual Recheck acceptance increments. `tie_breaks` counts equal
  incumbent comparisons, including incumbents later superseded.
* CPU duration includes the wrapper and any first native initialization.
  Each native library has its own static grammar. The ranking library
  additionally packs 26,880 × 256 guard outcomes once per process.
  Its scan counters exclude that setup. Search has no truncation. A
  weak or repeated transcript can leave very many tied approvals and
  force an expensive scan of their full continuations.

Synthetic tests enumerate all guards, verify signed acquisition splits,
check delegation, and compare the selected triple, agreement sums and
ties to full response matrices on six small conditioned fixtures. These
tests use invented guards only. They establish no application score.
