# The policy learned a sequence. Did it learn to investigate?

[C01–C05 development design](learner_plan.md) · [Checkpoints and binary outcomes](pilot.jsonl) · [Recalculation](pilot_check.jsonl) · [Counterfactuals](pilot_cross.jsonl) · [State probes](pilot_probe.jsonl) · [Summary](pilot_summary.json)

The two-move pilot passes the basic C05 reward check. It fails as evidence of selective investigation. Keep the conventional planner as the incumbent. Stage C remains open.

## What changed

Eight independent initializations each saw 10,000 practice boards and 128 new boards. A second arm used the same initial weights and starts with shuffled rewards. The same supplied signed-projection reader converted acquired observations to actions in every arm. Success was binary on held-out settings where the possible explanations disagree. The normalized CPU evaluation used no external teachers or human data.

| Policy | Fresh accuracy | Mean reward after prices |
|---|---:|---:|
| Start | 47.95% | .4464 |
| Uniform legal actions | 49.71% | .4805 |
| Shuffled rewards at 10,000 | 47.95% | .4445 |
| Random press then measure | 65.30% | .6180 |
| Learned buyer at 10,000 | 69.24% | .6574 |
| Direct absolute correlation then measure | 100% | .9650 |

The raw true-reward score remained 47.95% at 100 and 1,000 and reached 709/1,024 at 10,000. Only one history reached 80%. The last mean beat uniform behavior by 19.53 points and shuffled rewards by 21.29. The more revealing comparison is the random press followed by a sample. The paired difference was 3.94 points, bootstrap interval [0.98,7.68] across the eight histories. The extra two-command comparison was added after seeing early trajectories. It is exploratory. The old calibration's 98.65% used a single combined intervention, more practice and a different encoder. Comparing the two percentages cannot identify a cause.

All eight policies always pressed then measured. Their first press was informative on 411 of 1,024 starts. Switching the requested lamp left a useful press under both goals on 141 starts. Complementing the desired lamp's observations changed 516 first decisions. Complementing a distractor changed zero. An inversion preserves the correct set of buttons. The response to it is evidence of fragility. Feeding the supplied reader the twin lamp value gives 29.10% compared with 47.95% when withheld. These measurements localize part of the gain to the reader.

## What the buyer does with feedback

In a separate development test, hold the initial observations and first press fixed. Rotate its wiring through all six offsets and cross both possible drivers. The buyer now sees whether a setting that could matter actually moved. The same two moves and prices apply. All 256 starts originally chose a press. Across 1,536 post-press views, including 1,024 useless ones, every single next choice was to measure. Shifting the visible response to the buyer while keeping the reader truthful changed zero choices. The buyer, the shifted buyer and the fixed always-measure strategy all achieved .6667 raw and .6317 net. A selective reference achieves the same raw quality for .6517 net.

Why could this happen? Under the fair twin prior a decisive reading improves expected success by .5. Buying is profitable if its chance of being decisive exceeds .03/.5 = 6%. Even random presses clear that threshold. Once the network learns to buy, the additional reward for correctly rejecting an uninformative reading is only .03. The training signal heavily favors acquiring the sequence. This explains an incentive. It does not prove optimization dynamics.

We also froze the GRU. With all six mappings of each start, the policy log odds of sampling over stopping ranked useful above useless moves only 51.25% of the time. An offline linear probe of that same state, fitted on independent rotated cases and assessed on new boards, ranked them correctly 59.72% of the time versus 47.75% with shuffled labels. Trained on direct cases it reached 52.05%. This is limited decodable information. Probes receive analysis labels, never influence the policy and cannot count as a discovery. The next discriminating test is to learn the value of buying versus stopping from paired future returns under varied costs and shuffled actuation. Retain a fixed blind buyer and the exact small-world bound.

## Reproduction and limitations

Training and validation together used 160,000 practice episodes across both arms. The recorded run, verification and diagnostic counters sum to 373.84 CPU seconds, excluding implementation, failed checks and report compilation. This is a local development cost, no matched compute advantage. Sixty-four checkpoints were written and read back locally. GitHub records parameter digests, reproducible commands and outcomes. The diagnostic estimates use a finite development panel, eight histories, 50,000 paired percentile resamples and no multiplicity adjustment. The shuffle permutes whole net returns within a batch. The true arm uses return-to-go. This destroys most reward associations, does not guarantee every association is broken, and does not match per-step variance. No claim of a specific training mechanism rests on that control alone.

The 102,414 parameters include three prediction heads which were deliberately inactive in C05. The numerical derivative test checked every parameter array. A separate two-episode relay fits a linear readout on 64 episodes and checks 64 fresh permutations against a reset state. It verifies that a bit can be carried if explicitly retained. The buyer resets between boards. This provides no continual-learning evidence.

After the commands in the design, from evidence with one BLAS thread, use

```sh
python -m lab.verify_train /tmp/lab_runs 101 109
python -m lab.conditional /tmp/lab_runs 101 109
python -m lab.decoding /tmp/lab_runs 101 109
python -m lab.train_report
python -m unittest test_learning_audit test_core test_train
```

The report reads the public records. The verification scripts load actual checkpoints and reconstruct held-out outcomes including rejected or unhelpful purchases. They check every final action table against an independently enumerated signed projection. This is internal replication. The first scientific promotion still requires the separate G1 criteria.
