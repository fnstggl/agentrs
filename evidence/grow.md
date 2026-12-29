# Generalizing the size of a learned controller

[Frozen design](https://github.com/fnstggl/agentrs/blob/22c00c32374840d5b3b28570ee8abf28cf4a06df/evidence/grow_plan.md) · [Intervals by history](grow_summary.json) · [All eight counterexamples](grow_audit.json) · [Second simulator](grow_other.py)

A finite library previously had zero exact exports on three-slot queues after practice on two. A new representation solved this narrow extrapolation problem. It failed on a separately authored bit editor. The test across both implementations failed.

## What changed

The [inducer](grow_model.py) sends commands to four two-slot devices. It groups histories whose future observations agree. It searches for a small alphabet whose shortest paths to those states form a complete tree. For every command it finds all pairs of slices, reversals or constants whose concatenation, with a boundary rule, explains every measured transition. It also fits the partition of output states. Capacity, command assignment and symbol assignment are hidden. Enumerate extrapolations to depths 2 through 5. This grammar and depth range were supplied by the researcher.

A left turn and a right turn agree on every sequence of length at most two. Repeating the same source experiment can never distinguish them. The [investigator](grow_agent.py) preserves both, draws competing machines, traverses pairs of states for a shortest separating string, ranks padded strings by predicted response entropy, then buys one real string. It sees one random string of eight commands and buys three more strings of eight, with resets and intermediate lamp observations. Each step eliminates inconsistent graphs. A single transition table and readout execute without the learner. No learned stopping rule. This is a separate CPU study, with no changes to worker runs.

## Frozen comparison

32 independent histories per domain, 3 recipients per history. Exact means agreement for **every finite input**, checked by reachable product traversal. Symbol accuracy uses 96 new length-14 strings per recipient. It can conceal rare failures.

| Queue strategy | Exact of 96 | Symbol accuracy |
|---|---:|---:|
| Adaptive | 88 | 99.35% |
| Same entropy score on random proposals | 80 | 98.87% |
| Blind joint entropy planner after eight | 68 | 97.87% |
| Plausible alternate replies to chooser only | 66 | 97.68% |
| Random experiments | 37 | 91.03% |
| One prior device | 37 | 83.38% |
| Commit to shortest source explanation | 0 | 78.35% |

Paired 95% bootstrap intervals for the exact gain in percentage points were [12.5, 29.2] over blind, [14.6, 31.3] over crossed, [84.4, 96.9] over shortest and [2.1, 15.6] over random proposals. The blind planner uses the same induced bank, plans without later feedback and gives all real observations to the fitter. It is an analytic control. Neither trained blind superiority nor equal total work follows. Same order of search, different costs. The goal choice among six continuations improved only 0.78 points over blind, some goals being impossible.

After 8, 16, 24 and 32 commands the adaptive controller predicted 59.73%, 91.55%, 98.58%, 99.35%. Random at 128 reached 96.26%. The transcripts separated the opposite rotations in 11, 69, 92 and 95 cases. The investigator solved **both** rotations in 87 of 96 pairs. Keeping each graph and its inferred state partition and fitting only a new permutation on four fresh traces, final versus initial structures gained 39.53 points [33.51,45.48]. This does not reset the partition or relearn every graph parameter.

## Why it failed

The [post-hoc audit](grow_audit.py) replayed all 96 queue exports and compared the queue reference against 9,600 length-80 simulations. Seven of eight misses had zero exact survivors and the smaller 5,208-entry library. One had two exact contenders among six. The shortest failing strings are only 5 to 7 commands. Each audit failure record gives history, capacity, command string, true lamp, predicted lamp, survivors, exact survivors and original bank size.

On the editor, the representation yielded **zero** executable exports. The fallback state merger got 41.27% and tied blind and crossed. Four of 128 practice graphs lacked the required tree. In the remaining 124, at least one command could not be written with any allowed rewrite. Reversing a sequence while transforming each symbol is outside the grammar. More evidence cannot select a missing program. The second implementation was opened only after the code and criteria were frozen. It is now development data.

Queue practice averaged 7,767.75 commands, editor practice 8,539.5. These are material costs. The larger library contained 10,416 programs. Eight-command strings include successive feedback and a reset observation. No human comparison, compute advantage or recursive improvement was tested.

## Reproduce

From evidence with Python 3.12 and NumPy 2.3.5, run the following. Public per-history rows include example predicted replies and executable controllers in history zero.

```sh
python word_exact.py
for i in 0 1 2 3; do
    python grow_panel.py $((8*i)) $((8*i+8)) > grow_panel$i.jsonl
done
python grow_stats.py > reproduced_grow.json
python grow_audit.py > checked_grow.json
```
