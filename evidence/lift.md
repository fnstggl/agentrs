# Learning a missing transformation and changing which operations go together

[Before the fresh trials](https://github.com/fnstggl/agentrs/blob/b4d9411189a9307a9833e359d5c21e002273bf66/evidence/lift_plan.md) · [Aggregate](lift_results.json) · [Procedure](lift.py) · [Learning rules](lift_model.py) · [Reference machines](lift_eval.py) · [Second equivalence test](lift_audit.py)

The learner recovered the editor family that had failed completely in [the first attempt](grow.md). On unfamiliar compositions it learned better by experimenting than by executing a script fitted to simulated outcomes. A hand-built prior still won. With a truly missing operation all 96 cases failed.

## What ran

Eight small devices per history are presented without type labels in shuffled order, four queues and four editors, reset between strings. The learner groups prefixes by observed future behavior and uses its own prediction failures to design further tests. It maps the resulting states to short access strings. When ordinary sequence edits fail, it aligns proposed and observed outputs of the same length, induces a consistent map from each symbol to its replacement, and discards contradictory rules. The editor needs a learned substitution in addition to a reversal. This representation change was engineered after examining the earlier failure. No fresh implementation holdout is claimed.

The learner assigns commands roles by their measured effect on state length. It recombines roles from separate devices, compiles their extrapolations, binds commands and outputs afresh and runs the same active investigator on every target. The search assumes a complete prefix tree, short list transformations, a shared symbol map per command when needed, a restricted status readout and depths 2 to 5. The agent gets no family, depth, target code or answers to unasked questions.

The first eight commands are random. The live branch repeatedly forecasts response strings for competing machines, searches for action sequences separating them and purchases the highest empirical entropy proposal. Each new reply revises the surviving executable graphs. Force 32 commands for comparison. Also actually run an early-stop policy when all surviving machines agree for all strings, with a conservative cap on the number checked. Command counts exclude resets and include all commands within each eight-command string. Each command produces feedback. The export alone predicts future outputs.

## Results

Exact behavior on **all finite command strings**, out of 96 devices in each column. Source rules are never shown in the mixed combinations during practice. The fourth column introduces a local change to a single symbol that the source rules never demonstrate.

| Strategy at 32 | Queue | Editor | Mixed | Unseen operation |
|---|---:|---:|---:|---:|
| Adaptive | 89 | 96 | 87 | 0 |
| Random candidates, entropy selection | 75 | 96 | 74 | 0 |
| Blind joint entropy after eight | 64 | 92 | 61 | 0 |
| Blind script fitted on simulated devices | 65 | 95 | 65 | 0 |
| Alternative replies to investigator only | 50 | 89 | 53 | 0 |
| Keep source groupings | 86 | 96 | 0 | 0 |
| Disable symbol-map induction | 88 | 0 | 0 | 0 |
| Random strings | 29 | 71 | 29 | 0 |
| Supplied mechanics with same investigator | 96 | 96 | 96 | 0 |

Mixed exact counts were 3, 25, 69, 87 at 8, 16, 24 and 32. The corresponding prediction accuracies on 96 independent length-14 inputs were 52.72%, 87.68%, 97.57%, 98.74%. Goal attainment among six possible continuations was 65.76% at 32 versus 64.39% for the fitted script. A large exactness gain need not imply a large practical gain.

The primary test passed. Bootstrap 95% intervals for exact gain on mixed were [82.29,96.88] points over preserved groupings on identical transcripts, [17.71,37.50] over blind entropy, [13.54,33.33] over the fitted script and [22.92,46.88] over crossed replies. Only the planner sees the synthetic substitution. The fitter always sees true replies. The script greedily fits three strings to separate 96 simulated students among 144 candidate strings after the first eight commands. It is a trained experimental design with a fixed objective, not a separately trained neural policy.

With a fresh output permutation and 32 additional commands the fixed mixed graphs achieved 98.45% prediction accuracy. The intact-grouping bank produced no compatible graph on those same investigation transcripts. The corresponding gain interval is [95.88,99.85] points under the registered zero for a missing graph. This tests the availability of deployable structure. It does not separate stronger refitting among successful exports. When no graph survives, prediction uses a state-merging fallback and the exact and refit scores are zero. Results use 32 independent histories, paired within each over three capacities, percentile intervals without multiplicity adjustment.

The competitive test failed for queue and mixed. On mixed, the supplied-mechanics advantage was 9.38 points [3.13,17.71]. This privileged comparator knows the family equations but must infer the actual installation. Learned banks of up to 41,664 machines carried extensive ambiguity. The supplied bank used 4,608. Both lack the truly new operation.

## A dangerous failure of stopping

The agreement rule fired in 44 of 96 devices with the new operation. Every one was wrong and 19 were before the cap. There were also two false agreements each in queue and mixed. Unseen-operation prediction fell from 65.95% at 16 to 61.97% at 32 as incompatible machines disappeared. The blind control also failed. Averaging over hypotheses would not create the missing behavior. The natural test is whether a learner can challenge the common assumptions of every survivor, then learn and reuse a genuinely new action rule.

## Costs and verification

All 256 source encodings were accepted. Source learning averaged 4,097.19 commands for eight devices, with cached prefixes, compared with 7,767.75 on just four queues in the earlier study. Different panels and no causal speedup claim. On mixed devices the stopped branch averaged 28.75 commands, with unchanged exact count. Mean CPU time for fixed 32 investigation and export was about 22.7 ms live, 17.5 ms fitted blind and 16.7 ms informed, excluding evaluation and shared practice. Source induction and cached bank compilation took 6.70 process seconds combined across the four workers. No matched-compute claim. Replays, pilots, fallback, audit and rejected controls also cost work. The pilot exposed an incorrect assertion that early and late exports must agree under misspecification, removed before freezing. One more development history exercised the script before confirmation.

An independent partition refinement implementation checked all 384 live decisions and agreed with the product traversal. Reference and simulator traces matched on 19,200 strings of length 60. They share the target definition on mixed and unseen devices. No human, frontier or recursive comparison was made.

Raw arm columns in lift0.jsonl through lift3.jsonl are [exact, accuracy, goal success, refit, fallback, commands at stop, agreement, CPU seconds]. Shorter curves omit the last three. Audit misses are [history, capacity, survivors]. To reproduce with Python 3.12 and NumPy 2.3.5 in evidence, use one BLAS thread per process.

```sh
for i in 0 1 2 3; do
    python lift.py $((i*8)) $((i*8+8)) > lift$i.jsonl
    python lift_audit.py lift$i.jsonl > lift_audit$i.json
done
python lift_stats.py > checked_lift.json
```
