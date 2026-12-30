# Terminal evidence and recursive state merging

`edsm.fit(alphabet, rows, limit=16)` accepts reset words of 1–32 events
and integer terminal bits. The result carries a flat state-major table
and statistics. State zero is reset. No output map is exported.
The caller must fit its own readout. The implementation uses the Python
standard library and a local fixed random stream.

## Method

Build the prefix tree on sorted unique words. Only observed endpoints
carry bits. Reset is the first red state. Each unexplained direct
successor of a red state is blue. Folding a blue state onto a red state
forces their successors for each shared event to agree. Continue this
closure recursively, including along cycles. Reject conflicting bits or
the identification of two red states. Trial folds are undone exactly.
Count each identification of two labelled components as one agreement.
A forced identification of a labelled and an unlabelled component
transmits the evidence without earning an agreement.

First follow a greedy red/blue path. Promote a blue state with no feasible
fold. Otherwise prefer the most agreements, fewer feasible destinations,
more compressed prefixes, and higher prefix traffic. For a given blue state
rank red destinations by agreements, compression and earlier promotion.

Then search increasing size bounds, keeping the greedy incumbent. Try the
most constrained blue state first, with agreement as a tie breaker. Branch
on every feasible fold in score order and on a fresh state if room remains.
This covers any consistent deterministic machine within the bound. Its
realization maps the tree prefixes into actual states. The selected blue
state maps to an existing distinct red representative or an unused state.
The corresponding branch preserves that map because determinism requires
all the forced equalities. When the frontier empties all observed prefixes
have destinations. Missing cells can take arbitrary destinations in the
current machine. Discard a larger incumbent as soon as a smaller fit is
found. This argument justifies excluding **completed failed size bounds**
only. It supplies no uniqueness result.

Keep distinct partial tables at the smallest size reached, numbered by
breadth-first discovery. Give each one equal voting mass. For tables with
unobserved transitions, draw between 2 and 16 independent uniform fillings,
splitting its mass equally. Choose a candidate maximizing agreement with
the resulting votes on 128 internally generated unlabelled words, equally
spread over lengths 1 through 8. This tie breaker uses only terminal bits
within the fitted state and global empirical majority for unseen states,
ties zero. These probes require no oracle calls. The vote is a heuristic.
It has no claim to posterior calibration. Every returned table is checked
by replaying every paid row and rejecting mixed terminal labels per state.

## Bounds and checks

Each phase has at most 8,400 closure attempts including failed trials and
replayed folds. Stop when 96 distinct partial tables accumulate at one
size. Statistics distinguish closure and pool cutoffs. They also report
tentative unions, committed branch actions across the search, and the
largest fully excluded size. A successful table can survive a cutoff.
A null table reports a contradiction, bounded infeasibility, or exhaustion
without an incumbent. Costs can grow rapidly for long common horizons.
The intended setting has three events and at most sixteen states.

From the evidence directory run

```sh
python -m unittest splice.test_edsm
python -m splice.edsm_smoke | cmp - splice/edsm_smoke.json
```

The tests compare sizes to direct transition-table enumeration on every
partial labelling of six binary words through length two, then on longer
cases. They also cover deep continuations without labelled prefixes,
contradictory duplicates, cutoffs and order invariance.

The smoke uses nine random reachable machines with nonconstant readouts,
three at each nominal size 3–5. These counts are used only to generate
data. For each machine take the first 16 or 32 labels of 32 distinct
words, then grade the same 128 further distinct words. Repeat with all
words of length eight. The two horizon settings share machines. Each cell
below covers nine calls. All 36 fits interpolate. Seventeen improve on
the greedy state count. These are small debugging fixtures, with no
population or deployment claim.

| Lengths | Paid | Correct / 1,152 | Closure caps | Pool caps | Minimum size established |
|---|---:|---:|---:|---:|---:|
| 1–8 | 16 | 869 | 0 | 2 | 9 |
| 1–8 | 32 | 1,083 | 0 | 1 | 9 |
| 8 | 16 | 876 | 4 | 0 | 9 |
| 8 | 32 | 1,004 | 6 | 0 | 7 |

The 36 calls used 147,192 closure attempts and 1,439,700 tentative or
committed unions in total. One full smoke run took about 2.14 CPU seconds
including generation and scoring. Timing varies by host.
