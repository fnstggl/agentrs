# Consistency improved structure synthesis. Retention failed.

[Locked plan](spool_plan.md) · [Algorithm](lab/spool.py) · [Full results](spool_result.json) · [Failure witnesses](spool_counter.json) · [Checks](lab/spool_verify.py)

At most five delayed slots. An update copies an old slot or writes a constant. A candidate need not be a shift register. On observing output y after prefix h and key a, if the visible slot copies slot i on a, then i after h must have contained y. Apply this implication recursively, even when the hidden slot has never been read directly. Two demanded values for the same slot after the same prefix refute the candidate immediately. This is an engineered constraint solver. Its small practice sample changes the preference over assignments. The directions, number of slots, connections and which histories share an output are inferred. Neither the probe score nor the solver itself was learned.

## Results on fresh devices

Each group has 32 synthetic cases under eight practice histories. Percent of correct final displays at length 14, computed over every word and judged independently after a fresh output fit. Each 16-word episode has 128 key presses and 144 readings. The solver comparisons all use the same live observations. The two unrestricted searches use the same maximum 1,440 nodes and 126 partial solutions with the same seed. Work per node differs. The original solver is the first buffer pilot, not the old workflow benchmark.

| Reader | Short | Long | Splice |
|---|---:|---:|---:|
| Initial backward traversal | 76.10 | 69.95 | 70.51 |
| Enforce consistent hidden values | 98.55 | 91.59 | 91.54 |
| Same constraint, shallow-first cold restart | 100 | 96.00 | 94.27 |
| Live with tested challengers | 100 | 95.44 | 94.21 |
| Remove all carried candidates, same transcript | 100 | 95.50 | 94.21 |
| Small exhaustive frozen library | 79.81 | 79.61 | 82.38 |
| Cut a visible link to latent storage | 80.38 | 79.10 | 78.83 |
| Live after discarding output sharing | 96.49 | 80.30 | 83.59 |
| Full new search after 32 | 100 | 99.57 | 98.89 |

The first two rows isolate propagation under a common search cap. Paired 95% intervals on accuracy gains were [16.07,28.31], [18.67,24.92] and [16.05,25.67] points. With the stricter unshared refit the respective lower bounds remain +14.87, +5.20 and +10.52 points. This is an exploratory algorithm comparison, with eight history groups and few distinct tasks up to renaming. No independence claim for the three effects. Practice controllers have little diversity. Controller recipes, targets and tests are in the same project.

The primary retention test failed on both harder groups. Dropping carried candidates changed the winning wiring only once in 64. Even where a survivor won, fresh generation reproduced the same answer. The after-purchase ablation holds the transcript fixed and cannot isolate the buyer. A full chronological rerun reproduced all decisions and graphs. Nothing here shows strict superiority over an equal-work restart. There is no G2 pass. Actual live search took about 171 ms CPU on long versus 32 ms for cold reading when supplied all answers. Partial times, not all-in efficiency.

## Explanation of remaining failures

The shared decoder refits one output per induced content value. It solved 32, 16 and 8 cases exactly for all finite inputs. Refitting each reachable state separately solved 1, 0 and 0 at 16. In the hard groups, the fitted systems had 1,910 reachable states with no observations across 64 devices. Sharing the decoder is a strong assumption. Both refits appear in the results. The graph remained frozen at 32. New readout observations alone left shared accuracy unchanged. The 64 unchanged or relabeled recipients were exact. Cutting the selected link left the short group just above the small library. Restoring the connection reproduces the original.

An exploratory [counterexample check](lab/spool_counter.py) found 40 failures at 16. In 24 the correct behavior was absent from the final set. In 16 it lost ranking. Every failure had a pair of finalist programs agreeing on every purchase but distinguishable by a word no longer than ten keys. This is a pair of proposed models, with no guarantee one is the real one. The checker follows the two visible registers backwards to find a shortest separating word and checks its length by independent forward search. Test the ability to synthesize those questions prospectively.

## Reproduction

From evidence/ with assertions enabled, extract and regrade without a solver:

```sh
d=$(mktemp -d)
cat spool_archive.txz.b64.* | base64 -d | tar -xJf - -C "$d"
for h in {0..7}; do mv "$d/grade$h.jsonl" "$d/saved$h"; python -m lab.spool_verify "$d" "$h"; cmp "$d/grade$h.jsonl" "$d/saved$h"; done
python -m lab.spool_report "$d" | cmp spool_result.json -
python -m lab.spool_counter "$d" | cmp spool_counter.json -
```

Regenerate with python -m lab.spool_study DIRECTORY HISTORY in an empty directory for histories 0–7. CPU measurements will differ. The fixture was recorded before the addition of the exhaustive small library and the optimization to select the cheapest cold answer directly instead of computing all alias classes. No change to the live code after the freeze. Internal checks include 320 isolated deployments, backward decoding of every forecast, reachability and majority-vote refits.
