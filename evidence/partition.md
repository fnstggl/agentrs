# G1 development pass · selecting a comparison from experience

[Locked protocol](final_plan.md) · [Buyer](lab/partition.py) · [Replication](again_summary.json) · [Perturbed](other_summary.json) · [Replay A](again_audit.json) · [Replay B](other_audit.json) · [Bill](partition_bill.json)

The buyer found a test for when a reading matters. Across all eight training histories it selected the same two thresholds using downstream reward. It first tries an input perfectly associated with the goal lamp. It buys a reading when at least one such input has changed and at least one has stayed fixed. Otherwise it can try an apparently unrelated button, whose binding may be hidden. This solves the coupled case where the first press moves both plausible inputs together. Previously it always measured too early.

The search uses a supplied dictionary of aggregates, their minima and maxima and a one-split regression. For each tested feature and observed cutoff, estimate the empirical mean excess goal score of the action over stopping on either side. Select the partition minimizing within-side squared error. At deployment subtract prices and compare with zero. The press target includes a subsequent read. The buyer uses a one-read cap, skips used buttons and breaks ties with an earlier recurrent actor. The reader still fits a signed bit. The buyer has no call to that fit when scoring. A person designed this grammar and added two-button practice. The learner selected a rule inside it.

| 384 new boards each | Raw | Net | Best blind net | Net advantage [95%] |
|---|---:|---:|---:|---:|
| Extra lamps | 346/384 | .8671 | .7675 | .0996 [.0583,.1300] |
| Repeated row | 350/384 | .8770 | .7701 | .1068 [.0815,.1285] |
| Nonlinear extra lamps | 348/384 | .8722 | .7451 | .1271 [.0964,.1490] |
| Six distinct rows | 339/384 | .8483 | .7701 | .0782 [.0421,.1069] |

Live decisions beat buyer-only shifted feedback by .233–.268 net, replay by .348–.400, and outcome-shuffled fitting by .363–.415. Restarting the same signed reader from the complete observations reproduced every live score. The informative first-press substitution cost .232 [.189,.274] and .226 [.173,.282] beyond sham in the respective panels. Each had 384 targeted comparisons, full restoration and optimal opening choices on both goals in every pair. Stop regret .015 on solved tasks, zero on high price, free and joint controls. The buyer still wastes three presses on already solved starts. The hidden-wiring optimum in expectation is .8657 net. No reliable improvement over the supplied adaptive planner, with all four intervals spanning zero.

**Limit.** A supplied four-priority rule with the same recurrent tie breaker took the identical path on all 1,536 primary boards. Outcome labels matter for recovering the rule within this search, but no superior learned algorithm is required to explain these scores. Carry that simpler rule as control. Retire the console for tuning. Development G1 does not establish cross-domain transfer, invention of a new architecture, compute efficiency, human parity or recursive gain. The two panels share training histories and a generator. Internal independent recomputation is not external replication.

[Initial failure](g1.md) · [Inconclusive revision](g1_revision.md) · [Original ledger](lab_receipts.jsonl) · [New development ledger](development.jsonl). The last revision uses more diverse practice and three times the evaluation size per history. No attribution of the change in significance to algorithm alone. Per history there were 10,000 prior recurrent starts and 768 acquisition practice boards with 7,168 paid readings. Including the shuffled fit, 548 partitions were evaluated per history and 544 rejected. Logs include prior training separately, arm actions, fees, shadow work, and CPU measurements. Some auxiliary scoring and earlier design costs are outside this bill. Wall times summed across workers are not elapsed latency. No all-in compute or lifetime sample advantage established.

Run from evidence with one BLAS thread. The first two commands use C05 checkpoints for regeneration. Subsequent commands reconstruct the published data without those checkpoints.

```sh
set -e
seq 101 108 | xargs -P 4 -I@ bash -c 'python -m lab.partition /tmp/lab_runs @ > /tmp/fx@.jsonl'
head -q -n1 /tmp/fx10?.jsonl > /tmp/again.jsonl
tail -q -n1 /tmp/fx10?.jsonl > /tmp/other.jsonl
python -m lab.partition /tmp/again.jsonl > /tmp/again_summary.json
python -m lab.partition /tmp/other.jsonl > /tmp/other_summary.json
python -m lab.check_source /tmp/again.jsonl 840000000
python -m lab.check_source /tmp/other.jsonl 850000000
cat again_10?.json > /tmp/again.jsonl
cat other_10?.json > /tmp/other.jsonl
for f in again other; do
  python -m lab.partition /tmp/$f.jsonl | cmp ${f}_summary.json -
  python -m lab.read_gate /tmp/$f.jsonl ${f}_summary.json | cmp ${f}_audit.json -
done
python -m lab.account_gate /tmp/again.jsonl /tmp/other.jsonl | cmp partition_bill.json -
python roadmap.py next development.jsonl
```
