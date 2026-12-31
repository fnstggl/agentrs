# Acquisition and search on the aggregate port

First collect all 32 trials from each fixed buyer. Orders
three and four use [1,1,255] and [2,2,255]. A static rule
returns the same tally twice. A persistent rule returns
unanimous votes for 0 then 1 before the rotation. The
other orders are constructed using
default_rng([475912+d,g−1013200]) with d = 0,1,2.

* Plain draws three independent integers in [1,255].
* Pairs cycles through a random permutation of all 28
  unordered pairs in lexicographic order. The last mask
  is that pair. The two earlier masks are independent
  integers in [1,255]. Redraw the schedule after order 32.
* Wide draws the first two masks as in Plain and the
  third by choice without replacement of integers(2,6)
  distinct items among all eight.

Preserve **all** five buyers. Include the independent
prefix-set experiment and the active compatible-profile
strategy, their own replays, a fresh pooled fit on the
same paid evidence, and adaptive alternatives as they
become available. Do not grant access to an individual's
private response. Selection can exploit the known law of
the simulations. Retain useful general procedures when
specialists apply to only one law.

## Base comparisons

Use initial ascending rankings, a common-ranking solver
searching all 40,320 static orders, and a library of 2,048
independent profiles of six rankings in both modes. Compare
a fresh random bank of the same size. Draw each index in
lexicographic order using default_rng(815201) and, for the
random bank, default_rng(517107+n) at prefix n. Fit these
with the rotation fixed by the first paid reading. In
selection prefer lower aggregate L1, then a common ranking
and earlier offers. Refit the deployed shift independently
on all n replies. Count all proposals including ties.

Use the known two-law separation where present. Start
eight searches at the strongest eight profiles in the
library for that mode. In order, replace each of the six
positions with the best response among all rankings.
Keep the current order on ties, else take the first optimum.
Stop a run after an exact fit, an unchanged sweep or four
sweeps. Retain a direct common fit on ties. Include all
failures and preserve maximum scores and proposal digests.
The ranking language, preference prior, choice operations
and update rules are supplied knowledge. Distinguish the
performance of the final inference method from the effect
of changing offers. Report results on known and unknown
preferences, critical ambiguities and the cost to rebuild.
