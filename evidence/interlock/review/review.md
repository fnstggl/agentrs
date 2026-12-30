# Independent internal pilot check

From evidence/ run `python interlock/review/reader.py | cmp - interlock/review/result.json` with
pipefail, and `python interlock/review/test_reader.py`. All Python 3 standard library.
The reader separately tabulates all 8,106 candidates by bit-parallel
evaluation. A candidate's finite description consists of the current
response and next register on each one-frame input in each reachable
state. Reset fixes the state names. The initial state can reach the other
and their responses differ. All 8,106 finite descriptions are distinct.
Both output labels occur at commissioning, fixing head orientation for
any compatible graph. The reader reconstructs every purchased sequence,
choice, forecast, response and candidate count, as well as cold, frozen,
reference and starting accuracy at all three reported checkpoints.

Each array for a changed case in result.json gives the fresh correct count
out of 128, number of compatible candidates, smallest and largest correct
counts among survivors, plus two post-hoc controls. The controls select a
single consistent program minimizing total pairwise Hamming distance on
128 unlabeled random twelve-frame trajectories (seed 857). The second
prefers programs using contact zero as final contact before comparing
distances. That preference is a supplied prior, appropriate only if offered
equally. Neither control receives judge words.

| Buyer | Fresh at 16 | Medoid at 16 | Preferred medoid at 16 | Fresh at 32 |
|---|---:|---:|---:|---:|
| Blind | 513 | 701 | 832 | 1,024 |
| Adaptive | 541 | 643 | 885 | 1,024 |

Each total includes 1,024 decisions over eight changed instances across
two groups. The 16-trace logs admit 15 to 105 compatible programs with
different future scores. At 32 all adaptive cases are singletons. Even
when the blind path is not identified, the first compatible graph happens
to saturate every 32-trace comparison. These transcripts give zero possible
improvement over that distinct solver at 32. This is a pilot limitation,
not an impossibility theorem for new buyers. First-menu actions include
a pair matching the terminal frame with opposite outcomes and a feasible
separator between device orientations for both changes in each group.

The 32 pilot runs total 1,024 reset traces and 25,451,040 charged induction
forecasts. Post-hoc controls and verification are separate. Reader cost
about 6.3 CPU seconds locally. Eleven planted corruptions failed. This does
not certify timing, graph serialization or training. Plotting observations
as independent units would overstate precision. Both control sides in a
pilot group repeat the same tape and law. Group-keyed public randomness
could identify wiring given generator access. Use the separate tape
assignment in 060883ad for development. The modulo-30 wire selection
cannot provide arbitrarily many independent sources. No panel approval.
