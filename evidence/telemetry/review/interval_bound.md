# A finite optimum for the 32-trace Rival tape

This retrospective check uses the registered cold Stable choice,
calibration on its 32 paid traces, and each fixed 3,072-frame goal
sample. It covers all 40 sites including 16 changed sites. Distinct
choices are indexed by an unordered set of one to 32 legal pairs and
one of the two update laws. There are 422,835,442,968,612,463,229,733,245,920
choices.

Run these commands from the evidence root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest telemetry.review.test_interval_bound
python -B -m telemetry.review.interval_bound
```

The second prints [the receipt](interval_bound.json). The checker reuses
the review source reader and typed integer interpreter. It checks case
order, public worlds, goals, observed responses, bills, graph dataflow,
eligibility and every output commitment. Integer likelihood products
give the fresh head. The proof compares exact rational losses, with
a 2e−12 tolerance only for published floating-point numbers. It does
not redo acquisition ranks, search, or historical timing.

Every stored cold Stable graph equals its generating structure. To
compare a different graph, grant it any two real readout values, even
chosen on the goals. A new program with the same structure and the
same prescribed fit gives identical predictions.

## Disjoint witnesses

Let y be the clean target bit sequence, and consider both y and its
complement as desired candidate emissions. For a proposed write rule
the desired emissions force the reference. At step j in Adjacent the
difference mask is fixed from the inputs alone. In Posted use the
last earlier desired event i or the zero initial reference. Agreement
on the inclusive window [i,j] forces the mask at j even if the
candidate previously made errors. Start at zero when no such i exists.
For Adjacent use [j,j].

* With the true law and orientation, any extra pair forces an error
  in every window ending in a quiet mask that contains it. A proper
  subset must miss a true pair, forcing an error in each window where
  that pair alone accounts for an event.
* For the other law or either complemented target, a desired event on
  fewer than two changed channels is impossible. A desired event on
  a subset of a desired quiet mask is also impossible, by monotonicity.
  Count the interval spanning both windows as one witness.

Within each trace, greedily pack disjoint witnesses in increasing order
of right endpoint. Count different proposed edges separately and take
a minimum. Summing overlapping witnesses could charge the same mistake
more than once. The resulting minimum h bounds the number of frame
errors from below in either orientation for every distinct choice.

## Free readout

There are n quiet and m event positions. If x are false positives
and y false negatives, the least possible sum of squares in units of
the squared true price gap is

    (n−x)y/(n−x+y) + (m−y)x/(m−y+x).

An empty bin contributes zero. Each term is concave, since
ab/(a+b) is the infimum over t of a t² + b(1−t)². Trim h to
min(h,n,m). The constraints h ≤ x+y ≤ n+m−h cut a hexagon from
the count rectangle. A concave minimum lies at a vertex. The possible
vertex losses are hn/(h+n), hm/(h+m), and nm/(n+m), so the least is
h min(n,m)/(h+min(n,m)). This includes constants and readout reversal.
The tests exhaust all small two-bin tables and all pairs of nonempty
graphs and write rules on three channels across every length-three word.

## Consequence

Every different choice makes at least nine errors in both orientations.
The highest of their per-case Q ceilings is 0.998140482. The smallest
guaranteed margin over them is 0.1307826 Q points on Posted 360504.
No alternative in this grammar can improve on the same tape and head
rule. Other acquisition policies can change the calibration even for
identical graphs. On these fixed goals, reaching Q=1 everywhere would
gain at most 0.012011 points on average for Adjacent and 0.026557 for
Posted. This gives no optimum for 16 traces, a different grammar,
other groups, or population prediction.
