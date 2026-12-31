# The cost of a shared receiver prefix

This is an internal check of a finite development panel. The reader's
author contributed to the conventional solver. The reader uses the
standard library only and inspects no solver predictions or hit counts.
It independently recreates the patches, policies, signed responses and
goal labels from the public design. It checks each archived commitment,
label digest, prefix and lock reference, equality of the records available
at the prefix, and equality of locked entries inside each collision class.

From the evidence directory run

```sh
python -m receiver.review.prefix_limit
python -m unittest receiver.review.test_prefix_limit
```

## Assumptions and bound

Fix the buyer, prior, training state, random tape and work cap. A
deterministic procedure can use its observed history. It receives no
case identity, generator index, later answers or task-dependent side
information. Cases with identical signed tapes through the lock have
one common raw function on goal words. At the later budget the only
per-case change allowed is one global reversal. Under these assumptions
the collision bound applies to any frozen program, including a learned
one. Different training states correlated with case identity or a
different shared prefix invalidate that inference. With independent
identically distributed algorithm randomness and matched histories
one can couple the draws to get an expectation bound. The pathwise
statement uses identical randomness.

For two cases sharing all goal inputs, let d count label differences
among n goals. Equal reversals force at least d errors across the two
predictions, opposite reversals at least n−d. Even freely chosen reversals
leave at least min(d,n−d). More generally group all cases by identical
signed prefix. Within each group, choose one reversal per case and
count the smaller of the two label frequencies at each distinct goal
word after applying those reversals. Minimize the sum over choices of
reversal, fixing one to zero by symmetry. A frozen function cannot
beat this relaxed lower bound. Identical positions in two unrelated
goal sequences carry no constraint unless the input words coincide.

Here that bound is tight in hindsight under the actual reversal rule.
Assign one member's true program to the entire prefix class. The checker
refits the reversal by paid error with identity on ties, and attains the
bound with the same assignment at lock and at 32. For every pair still
colliding at 16, using either true graph on the other signed tape changes
at most seven paid answers through 32. Hence either representative keeps
its matching reversal. A subset-sum calculation assigns these pair losses
between the laws. This gives an existence witness with privileged knowledge.
No algorithm receives that assignment or a lookup of the correct graph.
Compilation of the registered reference graphs is assumed here.

| Buyer | Lock | Equal twin prefixes | Forced misses across both laws | Smallest possible larger law loss |
|---|---:|---:|---:|---:|
| Entropy | 16 | 12 | 78 | 39 |
| Entropy | 32 | 0 | 0 | 0 |
| Fixed | 16 | 16 | 123 | 62 |
| Fixed | 32 | 5 | 25 | 13 |

The structural denominator is 8,192 answers across two laws, 4,096
per law. Control groups add no forced losses. Entropy's 16-lock
losses by template are 17, 5, 19 and 37. The receipt gives each
pair's disagreements and first purchase with different answers.
The worst-law column concerns simultaneous performance. Either law
alone can have zero forced errors by assigning it the representative.

Any external comparator below 78 combined misses is unreachable with
that frozen entropy prefix. For example, to beat 58 misses a different
schedule must eliminate at least 21 net units of prefix collision loss.
Even the largest unresolved pair contributes only 13. Every pair on this
panel admits a distinguishing four-delivery fork, checked by counting
D-only initial contexts times A-only retry contexts for each proposed
metadata value. Existence of these privileged probes supplies no
learner with the right question. This is a same-prefix obstruction and
does not preclude a new buyer or a fresh graph at 32.
