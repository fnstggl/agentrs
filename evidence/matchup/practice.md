# Learning to revise a program from decision outcomes

The pilot left substantial disagreement at both budgets. Even the
smallest changed active support at 16 contained 24,430 possible
six-term programs. We have enough room to test learning, with an
important caveat. Multiple compatible programs may already have an
excellent common prediction. A posterior decision could leave almost
no room for better conventional choices. Estimate this independently
and compare directly with a single compiled weighted projection as
well as the sampled representative. No confirmation on this screen.

## Mechanism

Each interaction contributes a signed change to the margin on an
observed comparison. Compare the current predicted order to the
answer. Pass learned messages from each comparison to every potential
change and update a shared recurrent state for each polarity of
each term. Summed signed and even messages preserve column sign
symmetry. At each of three rounds construct a revised combination,
apply it to the paid comparisons and redistribute the residual
information. The only static descriptor on a term is whether it
requires memory. No identifier enters. Learn both the magnitude
and sign of its contribution. The global noise output calibrates
the training objective only. This is an original learned optimizer
over additive comparisons. The dictionary of elementary team
interactions, recurrent architecture and compiler are supplied.

Train on later binary decisions with logistic loss at all three
rounds in the ratio 1:2:3. Use the method both to construct a
weighted program and to guide joint discrete edits for a small
program. Report the first as conditional coefficient estimation.
Only a measured benefit from actual new connections in the latter
would warrant investigating invention. Pass no true hidden margins
or interaction labels to the network. A simulator creates practice
sessions and reveals one bit after each comparison.

## Practice and counterfactuals

* Eight independent initialization and stream pairs. AdamW at
  0.004, gradient norm cap one, default remaining parameters.
  One pass of 500 batches of 20. Check after 0, 100, 1,000 and
  10,000 environments in each history. Reload both agent and
  optimizer across boundaries. Weights remain local. A stopped and
  resumed test must reproduce all losses and terminal tensors.
* Ten percent no change with random polarity. Otherwise two to
  four different pairs, zero to two of them directed, uniform
  delay count, orientation and signs. Never a six-term program or
  three handoffs in practice. Charge all 32 short and 96 long
  purchases per environment even when using only a prefix.
  Repeat prefix lengths (16,16,32,8,16,32,4,16,2,32) by batch.
  First equal, then eleven balanced and twenty random. Future
  practice answers use independent ten-shift plans.
* Rotate complete future input and answer pairs together by one
  episode within a batch to break dependence on observations while
  preserving the future task. Also train a blind control in which
  old-counter predictions substitute for all input replies after
  calibration. Same initialization, purchased data, updates and
  costs. No testing of held cases during training.
* Held development uses the original generator on groups 100 to
  131, four groups per history in order. Each group contains same,
  handoff, keep and recode. Freeze at 16 after the fixed design
  buyer, which uses the same offers as active. This separates the
  structure test from a policy benefit and permits blind replay.
  Give every competitor the exact same transcripts. Include cold
  reconstruction with all 32. Independent schedules and group,
  not test pairs, are the units. Subsequent evaluations must keep
  all 128 cases. Unchanged and recoded cases retain the old rule
  when it fits, as in the screen. Primary outcome remains accuracy
  on 512 new independent longer pairs. Separate equal-count grades
  and later rebuilding. No change to the two-point useful margin.
