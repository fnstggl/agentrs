# Buying a reading after a change

[Plan frozen before results](choice_plan.md) · [Learner](lab/policy.py) · [Training forks](lab/forks.py) · [Audit](lab/value_audit.py) · [Summary](value_summary.json)

The old GRU always bought the sample. A sparse regression now estimates how much reward is gained by continuing compared with committing. It pools per-item joint histograms with the goal lamp, indexed by initial and current item value, command incidence, remaining budget and command type. These features, the shared reader and the grading distribution are supplied. We estimate the gross gain from real training branches with fresh terminal fits, then subtract the current fee. No training label specifies the useful intervention. The first press is held fixed to the recurrent model's highest scoring press for this evaluation. The experiment isolates only the next decision.

Eight verified C05 checkpoints got 512 additional practice starts each, with hidden and direct controls, 50% exploration and all legal alternatives at visited states. Total additional work includes 64449 training fits and 23585 sample actions. A clone is a real training intervention here. Stored checkpoints and practice cost should be counted before any comparison of efficiency.

| Policy | Expected sign | Realized sign | Quality | Net |
|---|---:|---:|---:|---:|
| Learned | .9340 | .8138 | .6434 | .5802 |
| Shifted buyer | .4870 | .5903 | .5317 | .4684 |
| Shuffled credit | .4813 | .4766 | .5857 | .5298 |
| Always read | .3333 | .1667 | .6667 | .4217 |
| Commit | .6667 | .8333 | .5000 | .4950 |
| Marginal rule | 1 | .8333 | .6667 | .5817 |

Three equally weighted prices .03, .21, .48. Each history contributes 32 starts × six rotations × two possible drivers per price. Expected sign averages over drivers first. Single-case sign rewards always stopping, even when buying increases expected value. Net includes the forced press and any reading. Swapping the observed change one rotation forward affects only the buyer. Genuine replies still train the reader.

C08 passes. Paired 95% bootstrap across histories gives +.2674 [.2292,.2938] expected sign over the constant and +.1585 [.1575,.1592] net over always reading. Net over the supplied marginal rule was -.0015 [-.0025,-.0008]. At .52 the learner bought on 12.24% of states where every purchase has negative expectation. Evidence of conditional purchase is limited to this source and horizon. No general investigation or G1 claim.

Run from evidence with C05 checkpoints regenerated as in [the pilot](learner_plan.md). Recompute without training using the included value_101.json through value_108.json and test_value_audit. Each row stores start, rotation, fee, first button, predicted gross gain, decisions in summary order and two drivers' [commit, read] quality pairs.

```sh
python -m lab.value_audit /tmp/lab_runs 101 109 > /tmp/v.jsonl
python -m lab.value_audit /tmp/v.jsonl
python -m unittest test_value_audit test_policy
```
