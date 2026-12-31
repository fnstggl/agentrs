# Which links does an imported record workflow follow?

D09 development only. On the [queue](../backlog/decision.md)
a missed constant in the 16-order graph could never be
recovered by the sign head. Here the changing data needed
by a program arrive **during execution**. The invariant is
an operation on records. It can be sent to a new instance
without copying a donor's address values. The earlier
[ledger](../bookflow/plan.md) tracked temporal joins and
sums. Here a workflow repeatedly dereferences the result
of its previous lookup. All data are locally simulated.

## Protocol

A page contains four records numbered 0..3. Each has six
fields numbered 0..5. Each field points to one record on
that page, including possible self references, merges or
cycles. A page also has a root r in 0..3. Submit two pages
together. The response comprises two terminal destinations
for two separate runs. Run zero uses the shown roots. Run
one uses each root plus one modulo four. Clear all program
state between runs. No intermediate destinations, branch
labels or access to goal construction.

Buy one reset, two root tokens, 48 field values and two
terminal reads per trial. Cost 53 moves. All 50 input
values precede either answer. Pay 848 moves at 16 and
1,696 at 32. Trials zero and one have six identity columns
on each page, both roots zero on trial zero, one on trial
one. Other pages are unrestricted. A fixed head adds a
single offset modulo four at the end. Fit it by maximizing
the number of matching paid destinations, smaller on ties.
No change to the frozen graph is allowed at 32. Also
rebuild every fit from scratch at 32.

* Keep returns the final page root. Code adds one to it.
* Alias follows a single unknown field from the final root.
* Restart applies one ordered list of 18 fields to the
  last page starting at its own root. Intermediate results
  index the next record. It needs a chain of dependencies.
* Thread uses the same walk on each page, starting the
  next page at the previous destination. Ignore later roots.
  This requires state across changing pages.

Offset is zero on Keep and one on Code. On the other three
it is shared within group. A word is sampled independently
of the data fields. The opening pair is identical on these
three laws. On a page with every field sending all records
to 2 followed by an identity page of root zero, Restart
and Thread give different destinations regardless of the
word. On a single final page changing a referenced field
can change the outcome for the same root. Test a concrete
collision on both true programs before using the source.

## Data and output

For g from 974400 through 974407, use default_rng(g).
Draw integers(6,size=18) for the ordered field list, then
integers(6) for Alias and integers(4) for the offset.
Draw fresh goals with default_rng(g+100000). Use 256
independent four-page histories, one requested start per
history. Draw all 256 by 4 roots by integers(4), then all
256 by 4 by 6 by 4 pointers by integers(4). Replace the
first 128 histories' columns by independent permutations
using argsort over a random array of shape (128,4,6,4).
The other half keep arbitrary references. Grade the final
destination. Keep the two strata separate as well as the
mean fraction correct. Exact target 1.0. A useful 1/16
gain over no growth means sixteen additional correct
destinations in 256. Preserve all failures. Use the same
history-level allocation and harm limits as the queue.
Reserve +1000 for recipients and +2000 for delayed changes.

Export a single D01 computation with its constant field
choices, page inputs and optional delayed register. Count
all read values before any compression. A machine may
store one four-entry column as four base-four digits.
The only table needed for dereferencing reads one digit
at a dynamic index. It is shared arithmetic with no word
or workflow answers. The public host uses separate record
objects. No record table is learned by identifier. Buyer
and each full fit with a head have five seconds of one CPU
and 512 MiB. Price all rejections and misses. A miss scores
zero. The goal simulator is never part of the decision path.

## Headroom before learning

There are 6^18 possible walks and two contexts. Compare
uniform arbitrary references with permutation pages and a
deliberate isolating schedule. Include memoryless, Alias,
a fixed list library, random lists and conventional pooled
inference. On permutation pages a buyer can set all earlier
links to identity on selected requests to isolate the common
walk. Challenge the learner with a solver that joins prefixes
and suffixes on the observed endpoints. Charge both tables,
verification on all paid responses and bridge work. Retain
stronger feasible rivals and genuine ties. For a multiplicity
claim verify distinct behaviors, not merely different strings.

If conventional induction reaches one on all structural cases
at a required deadline, retain the solver and retire this
screen. Otherwise locate unresolved choices, including
collisions from composed many-to-one lookups. Only train
after showing headroom. Then test whether the consequences
of substitutions in shorter link lists teach proposals of
ordered references and state handoff on longer lists. Neither
word labels nor intermediate traces may enter that practice.
