# Pressure-memory deployment review

An internal reconstruction of exposed trials. No promotion or approval.
Use Python 3.12 from evidence with one BLAS and Torch thread and pipefail.
The first three commands use the archived study and addition files. The
fourth also needs the locally reproduced training checkpoints and the
independent neural reader.

```sh
python rheology/review/deployed.py | cmp - rheology/review/deployed.json
python rheology/review/test_deployed.py
python rheology/review/binary_deploy.py | cmp - rheology/review/binary_deploy.json
python rheology/review/conditional_review.py | cmp - rheology/review/conditional_review.json
```

## Original arms

The reader uses the separate pilot review equations and canonical node
construction. It reconstructs all 128 devices and policies, purchase
menus, observations, 3,840 post-calibration actions, conventional policies
and their forecasts. For the neural buyer it checks the requested action
against the menu, projected forecast against the proposed coefficients,
ordered transcript digest and checkpoint. See the separate neural
reconstruction for policy logits, choices and model re-execution.
A stored replay digest alone cannot prove that a process ran twice.

Across 4,192 arm requests, 1,940 use a previously computed identical
program on identical data. Each request was independently recomputed
including the aliases. All program hashes, commands, input redirections,
scalar calibrations at both budgets, predictions, step counts,
scores and absolute errors agree. The reader evaluates the underlying
integer state equations. It reconstructs canonical program bytes for
comparison with archived hashes and does not invoke the original VM.
Every intact, sham, restored and replayed graph passes its expected check.
The tests reject 34 planted faults, including missing or repeated cases,
altered forecasts, false aliases, reusing a head across budgets,
substituting a late rebuild for the frozen graph and changing the cut.

Removing one read makes that register's terminal state a function of
the last command only. On every dynamic case this changes some held scalar
features. A lost distinction here means two held words whose correct
readings differ by over 40 and whose intact scalar features differ but
whose cut features agree. There are 33 such pairs on five switch devices
and 28 on eight sliding devices. These pairs overlap and provide neither
independent samples nor evidence of learned novelty.

The 57,344 paid units include calibration. The reported acquisition
allowances sum to 114,202,496 words, plus 35,416,480 for neural buyer
replay. Summing acquisition and both per-arm bills gives a maximum
of 7,929,869. Integer screen sizes and signature counts are checked
independently. The bill uses the declared branch and beam counters
within checked limits. It does not independently count tree visits.
Non-aliased deployments account for 551,322,048 VM steps. These
checks cover the declared proxy. FLOPs, timing, memory and isolation remain unverified.

## Additional binary traversal

Every one of the 384 outputs is reconstructed from its own program.
341 alias the corresponding original integer programs, confirmed by
independent byte equality and predictions. Of the 256 fits, 33 report
censoring. The maximum counted work is again 7,929,869. This checks
deployments, recorded costs, input provenance and comparator retention.
It does not certify profile completeness, the selected profile, or
uniqueness of any physical inverse.

## Conditional support

The independent neural reader supplies posterior vectors from local
checkpoints. Each digest is compared with its original study commitment.
A fresh implementation fits those posteriors on the entire dictionary
and inside a family. It also tests the measured, uniform, reordered,
disabled, analytical, alternate-trained and exchange variants. Both the
original and the revised spec must match completely. The audit also
reconstructs the original mass and pooled arms and the 576 final live,
pooled and analytic proposals on the other buyers' tapes.

All 768 projection records have the expected mass triples. All 1,344
arm deployments match, including 647 aliases. The largest combined
proposal allowance is 8,580,653. On sliding devices at 16 the average
switch mass goes from 0.4632% in the posterior to 34.2496% of the
original sparse coefficients and zero in the restricted projection.
These are normalized coefficients before integer quantization. The
rounded program and calibration are independently checked at deployment.
Restricted projection gets 1,020 of 1,024 sliding goals, up from 729,
but only 348 switch goals, down from 377. Preserving the predicted
family explains a real deployment loss on these tapes. The family
constraint is engineered and these exposed cases cannot establish a
learned competitive advantage.
