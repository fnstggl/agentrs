# Independent preflight and retry behavior audit

From the evidence root, run

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest receiver.review.test_preflight_check
OPENBLAS_NUM_THREADS=1 python -B -m receiver.review.preflight_check
```

The reader checks the current source manifest and compares the scientific
rows with the preserved initial execution. It regenerates each guard,
input, commissioning question, first distinguishing pair and retry probe.
The compiler is shared. An independent D01 evaluator follows the display
and write dependencies, checking the large lookup tables against public
input fields and metadata comparisons. A separate recurrence stores
committed, pending and rejected identities as bit sets. Each step compares
all ten state cells and the output. Host traces are additional comparisons.

The [receipt](preflight_check.json) covers 80 cases, 400 purchased replies,
800 deliveries including 80 retries, 800 identity and 800 parent choices,
4,000 metadata bits and 800 submitted value bits. The reference matched all
20,480 longer goals. The installed graph scored 4,096 each on Keep and
Invert, 2,087 on Route, 3,129 on Latch and 3,216 on Recheck. The maximum
recorded program used ten cells, 119 nodes and static charge 20,899.
The tests include both port openings, the purchase cap, legal and illegal
single-token codes, immutable retries, missing parents, rejected IDs and
invalid guards. Historical time and peak memory are outside this check.

All 32,768 forks were checked for each law in each group. Every structural
pair disagrees somewhere. Between 544 and 1,996 forks separate each pair.
A privileged witness can use this fact. A buyer without the hidden guards
must discover such a question independently.

## Why one retry can hide a later disagreement

For a fixed proposal q let A and D be the sets of current metadata that
pass approval and eligibility. Define P = D ∖ A. This is the set of
contexts in which a stale first delivery becomes pending. A pending
retry commits on B = A for Latch and B = A ∩ D for Recheck.
A direct purchase reveals A. On an initial denial the fork reveals the
product P × B. If this is empty, the patch cannot commit by retry.
If nonempty, the product identifies both sets. Its parent is a former
committed revision and can never become current again.

At most four deliveries allow one effective retry. The first event can
commit or have a missing parent. A stale pending delivery needs a prior
commit, and a changed context needs another commit. Repeating at the
same context changes nothing. The direct and fork signatures therefore
determine all responses within the purchase budget per word.

For an active product the intermediate noncommitting retry retains
eligibility on the complement of A under Latch and exactly P under
Recheck. Any difference between these sets can be exposed by entering
P, retrying after such a context, and retrying once more after reaching
B. Use IDs 1, 2, 3, 2, 4, 2 with parents 0, 0, 1, 3. Conversely, equal
approval, effective retry products and survival sets force equal
observable transitions by induction, treating a patch with an empty
retry product as permanently denied on its first denial.

The synthetic example in the receipt changes one literal between A and
D. If the proposal is final then D is contained in A, so P is empty.
Otherwise A is contained in D. The two laws match on all 32,768 forks.
On [488, 897, 1440, 897, 1984, 897] the pending patch loses eligibility
at its first retry. Latch eventually displays one, Recheck zero.

## Independent count

The reader enumerates 26,880 distinct truth functions from all matchings
of six features and all literal signs. Holding q fixed leaves five freely
varying features and three fixed proposal flags. Equality of author and
section can vary independently because the current metadata is free.
For the purpose of counting signatures, signed permutations within the
five and within the three preserve the candidate language and relabel
each product bijectively. The numbers of free-free, mixed and fixed-fixed
pairs determine the orbit of A. The reader uses one representative
of each of the five orbits, enumerates every D, then weights by orbit
size. Distinct A are already separated by direct questions.

At fixed sign there are 1,429,657,920 structural response classes on paid
words and 1,433,058,240 across continuations. On identical ordered A,D
pairs the two laws agree for 3,660,480 settings on paid words and 260,160
on all continuations. These counts concern exact behavior, with no
inference about expected hit rates or selection performance.
