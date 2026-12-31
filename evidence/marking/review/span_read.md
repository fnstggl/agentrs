# Fixed schedules and the value of a later observation

The independent scan matched all 120 histories, 240 ordered solution sets and
2,400 score records. The three fixed schedules include 48 dynamic rows.
On **45 of 48**, the expected score of the lexicographically first compatible
assignment after the later orders exceeds the best conditional expected score
of any frozen predictor, even allowing a freely chosen per-device display flip.
This is a finite conditional result. It does not bound one realized score,
active schedules, or a system that changes its predictor.

| Schedule | Rows selected by observed law | Lock ceiling | Later First | Later unrestricted | Strict |
|---|---|---:|---:|---:|---:|
| Uniform | Sequence | 90.96% | 97.50% | 98.04% | 8/8 |
| Uniform | Concurrent | 95.67% | 99.33% | 99.45% | 6/8 |
| Persistent | Sequence | 89.12% | 92.47% | 94.42% | 7/8 |
| Persistent | Concurrent | 91.66% | 96.11% | 96.96% | 8/8 |
| Cover | Sequence | 89.69% | 96.80% | 97.49% | 8/8 |
| Cover | Concurrent | 91.53% | 99.23% | 99.32% | 8/8 |

Each cell averages eight per-prefix expectations. Only the grouping uses the
observed law. The solver conditions jointly on both dynamics, with no case
identifier or other history. The prior is the declared independent draw,
treating the schedule and fresh inputs as fixed and exogenous. There is no
inversion of pseudorandom seeds. One identical prefix appears twice, giving
47 distinct histories. The table is descriptive, with no independence claim.
On Uniform Concurrent groups 527400 and 527402 one functional class survives
at lock. On Persistent Sequence 527407, the later First makes 2,069 expected
error units out of 46,080 against the lock optimum of 2,066. A later unrestricted
vote makes 1,778 there.

## Independent enumeration and equivalence

The reader draws every installation, fixed word, response and goal from the
specification. At time t write F for the first span before this line. On a line
update F to A or (F and not B). The second span updates similarly from C
in Concurrent, and from C and the old F in Sequence. Marks use the old spans
and current E. The scanner packs words into separate bytes and computes this
recurrence by doubling the propagation distance. Fresh goals use 32-bit lanes.
A separate Python recurrence checks the chosen programs.

The zero opening determines polarity. All ones separates single flags from
both span grammars. A matching flag zero has weight 25 relative to each
other matching column, since Keep or Invert contributes 24 times the mass
of one signed Rewire. Rewire in 527400 is the flag-zero alias. Each static
row has one distinct compatible column at lock.

Each dynamic form has 79,833,600 ordered assignments. Compute all 12P4
four-flag spans. A valid second span on C alone must cover every positive
mark. For Concurrent the first must cover every positive too. For Sequence
each mark must have at least one earlier line with F active. The scan tries
every disjoint retained pair and each remaining E, requiring exact agreement
on **all** positions. Full survivor sets are sorted by topology then the
nine hexadecimal digits. Seals cover every ordered spelling, including both
orders of each Concurrent pair. The observed maximum of 101,817 fits within
the reader's buffer. Exceeding that buffer fails the check.

The only dynamic symmetry exchanges the two Concurrent spans. To see this,
pad short tests to eight lines and read their earlier outputs.

* A positive Sequence at line three requires exactly A on line one, C on
  line two and E on line three. Varying the lines identifies those three
  predicates. With A on one, neither A nor C on two, C on three and E on
  four, the fourth mark tests absence of B on two. With A on one, C on
  two, no C on three and E on four, it tests absence of D on three.
* A positive Concurrent at line two identifies E and the conjunction of
  two positive and two negative literals on one. Give line two one of
  those positive bits alone and put E on three. There is no cancellation
  on two, so the mark on three reveals the opposite start on one. This
  identifies the pairing. Start only A on one and only C on two. The
  mark on three with E reveals absence of B on two. Reverse the starts
  to identify D. Disjoint flags permit all these tests. A positive
  second mark also separates the two topologies.

Thus a dynamic support has Sequence count plus half Concurrent count
distinct behaviors. Persistent 527405 is a finite collision. Both forms
give identical replies for the first 16 orders. A legal separating order
is [144,4095,0,0,0,0,0,0]. Its second mark differs. The fixed design itself
first distinguishes them at order 18. This witness is a calculation on the
models and was never added to a paid history.

## Conditioning and the sign certificate

For a dynamic prefix let N be the number of matching ordered assignments.
Each has equal mass. Let T be 3,072 evaluated positions, q the minority
count at a position and L the sum of q over positions. Any common binary
prediction incurs at least L errors summed over the entire support. A
positionwise majority attains it. The exact risk denominator is NT.
Split this same population by **all** possible ordered 128 late reply bits.
Within each resulting branch sum the losses of its first assignment, its
best single compatible assignment on these inputs, and its unrestricted
vote. Divide those totals by the same NT. This automatically weights
branches by their prior mass. The observed branch seal must match the
independent 32-order scan. Across the 48 rows the scan considered 313,537
assignments and 44,395 distinct branches counting each row separately.

A frozen program may refit a polarity. A consistent dynamic program has
128 perfect early positions plus at least the first position of each
later order, so refitting cannot flip its sign. For **any** fixed binary
string one can grant a stronger intervention, an arbitrary choice of
polarity for every possible assignment. Let K be the set of flipped rows.
By complementing the common prediction we may take k = |K| at most N/2.
For one position let a be the number of initially minority rows in K.
Even if the common prediction is reoptimized after choosing K, its minimum
change in error at that position is

    d = min(k - 2a, N - 2q - k + 2a)
    N d >= k(N - 4q) - 2a(N - 2q).

For the two arguments the slack is respectively 4q(k−a) and
(N−2k)(N−2q) + 4a(N−q), both nonnegative. Let R_i be the sum of Hamming
distances between candidate i and all N candidates. At a position the
contribution to R_i is q plus N−2q if i is a minority row. Summing gives

    N times the change in total loss >= sum over i in K of (NT - 2L - 2R_i).

All 48 rows at lock have 2(L + max R_i) below NT. The smallest fractional
margin is 0.212. No choice of those flips improves the fixed majority.
This certificate assumes one global polarity per installation. The
comparison uses the mathematical First rule on all possible branches,
without a runtime guarantee on unobserved histories. The vote and
full-support medoid are diagnostics on fixed evaluation inputs. The paid
competitors instead use the five quantiles and the separate synthetic proxy.

## Reproduction and limits

From the evidence directory with NumPy and a C++17 compiler, run

    mkdir -p work/.cache/marking
    g++ -std=c++17 -O3 -fPIC -shared marking/review/span_scan.cpp -o work/.cache/marking/span_check.so
    python -B -m unittest marking.review.test_span_read
    python -B -m marking.review.span_read --rows work/.cache/marking/rows.json.gz

The default command reads all fixed archives. Use --standalone to generate
the same histories directly without comparing them. Each optional row
contains schedule, group, law, 16-order receipt, 32-order receipt. The
work vector counts retained first spans, retained last spans, disjoint
pairs, Sequence end tests, Concurrent end tests and the retained Cartesian
product. Posterior losses are integer numerators, including signed_floor,
a lower bound on errors. The summary's conditional averages convert them
to accuracies. The separate hits use the actual targets, with 24,576
positions per law and schedule. The complete_receipts hash covers canonical
uncompressed row data. Six tests include every 8-bit start and cancellation
pair, malformed assignments, truncated support, direct branch enumeration
and exhaustive signs on a fixture. A run took 4.75 CPU seconds in total
and 119,236 KiB peak. This review cost is separate from the billed trials.

The reader imports no producer implementation. It checks commitments,
prices, all fit trees and quantile choices, sign training errors, prediction
hashes, error tallies, stored resource limits, readout charges and artifact
identity across budgets. It trusts the recorded clocks and sizes and
does not execute the serialized bytecode. No adaptive acquisition,
training or confirmation is covered.
