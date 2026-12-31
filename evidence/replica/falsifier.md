# Testing applicability across deliveries

D09 mechanism screen. The [form transfer check](../prefill/review/reuse_check.md)
found false acceptances when recipient data did not test an
imported dependency. Consider a replicated document mark. A
correction seen on one branch might not have seen another branch.
Both versions can be blank when inspected. The next late delivery
is an active test of whether that agreement survives.

Each locally created operation is Set or Clear, with immutable
origin 0…2 and a three-entry inclusive vector clock with components
0…3. Positive local tick. Each source sees all its previous events,
and each observed event brings all its own predecessors. The
sender can be delayed, duplicated or omitted from delivery. The
reference stores the complete delivered set, with duplicates
harmless in the two changed cases. Its policies are

* Installed. Follow the last delivery.
* Set wins. A delivered Set survives if no delivered Clear has
  observed it.
* Clear wins. A delivered Set survives if it has observed every
  delivered Clear.

The only output is whether a Set survives, possibly complemented.
Refit only the sign. A purchase is a fresh document and one
terminal reply, charging the operation, origin and three clock
entries per delivery. Which operation follows the other in the
delivery order does not tell us whether it was observed at creation.

First try a strong direct solution. One single Set diagnoses the
sign. A Set and a concurrent Clear in both delivery orders separate
the three behaviors. No larger screening budget is required if
a corresponding compiler solves the family. Check all 19 partial
orders on three single-tick authors, all eight operation assignments
and every nonempty delivery string through length four, including
omissions and repeats. Also generate a fixed multi-tick stress
test with 256 causal histories of nine events, up to three ticks
per author, 16 deliveries each, seed 18096350. Retain a witness
per change where equal displayed bits have different continuations.
The ordered delivery and longer context test the actual D01
program. Exact identification is an immediate veto on training
for superiority. No tuning of an already solved rule.
