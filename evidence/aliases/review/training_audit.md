# Paid practice and update replay

Independent implementation of the training arithmetic. The reviewer also
developed a conventional buyer in the earlier screen. This check reads only
practice tapes, training receipts and optionally the corresponding tensor
snapshots. It imports no host, production writer or trainer. It uses the
same PyTorch kernels, automatic differentiation, Python and NumPy RNGs.
It neither queries a world nor scores any evaluation goals.

From evidence, with the same CPU library versions as the experiment, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest aliases.review.test_training_audit
python -m aliases.review.training_audit aliases > /tmp/training_audit.json
cmp /tmp/training_audit.json aliases/review/training_audit.json
python -m aliases.review.training_breakdown aliases > /tmp/training_breakdown.json
cmp /tmp/training_breakdown.json aliases/review/training_breakdown.json
```

Either script accepts a second argument `work/.cache/aliases/models`.
With that argument the main reader also compares every saved model tensor
and the two final AdamW states. The breakdown can load both final snapshots
directly. Without it the breakdown repeats both training runs. In either case
it checks the final parameter and vote digests against the main receipt.

## Scope and results

* Rebuilt all 336,000 noisy reports from the specified practice seeds,
  including 20,110 training flips and 1,005 check flips. Each episode uses 32
  resets and readings. The openings cost one edit, three tokens and four
  settings combined. The 30 Copy, Set, read tests cost two edits, five tokens
  and 17 settings each. All stored charges and full tape hashes match.
  No complete sequence of 30 masks repeats across the two splits.
* Reconstructed every training batch and held check. Only the mask and
  post-opening noisy reports enter optimization. The hidden rule and noise
  reconstruction serve to audit the data and classify overlap. The suffix
  targets never enter the prefix statistics. Both arms sample 192,000
  episodes with replacement and use 2,920,832 suffix labels, including
  repeated observations. Each stage reaches all accessible episode indices
  by its end. At 100, 600 and 3,000 steps the accessible counts are 100,
  1,000 and 10,000. Exposure and optimizer steps change together.
* Recomputed the 8,139-parameter writer from initialization with functional
  layers, manual gradient clipping and manual AdamW. All 6,000 recorded
  losses and pre-clip norms matched exactly, with no clipping. All nine
  snapshot evaluations, fingerprints, local model tensors and both final
  states matched. A second float64 NumPy computation checks the loss and
  three full-parameter directional derivatives on eight stored episodes.
  Tests also probe corrupted inputs and reports, prefix isolation and flag
  relabeling.
* The step-40 snapshot retains weights. Reconstructed the optimizer moments
  independently for that step, serialized both together, then replayed steps
  41 through 100 against the uninterrupted path. Every update, parameter
  and moment agreed. This tests restart arithmetic. The evidence cannot
  authenticate the historical process restart or the overwritten optimizer
  file at step 40.
* Single-thread reviewer time was about 6.72 CPU seconds for data and schedule
  checks and 27.55 and 30.01 seconds for the two update checks, including
  the extra 60 steps on the ordinary path. This excludes tests and the
  supplemental breakdown. Stored training intervals sum to 35.31 and 33.90
  CPU seconds respectively, with reported peak memory 610,580 and 610,484
  KiB. They omit some checkpoint I/O and provide no timing attestation.

## What the held measurements show

Each of 500 held investigations uses 14 support masks followed by 16 noisy
reports. The ordinary writer matched 3,082, 5,848, 5,988, 6,011 and 6,037
reports out of 8,000 at steps 0, 40, 100, 600 and 3,000. The shuffled
writer starts identically and matches 5,844 at all three subsequent checks.
At step 3,000 its rounded writer retains only negative intercepts. The
ordinary writer changes 705 decisions relative to that baseline, gaining
449 and losing 256. Across episodes, 191 improve, 102 worsen and 207 tie.

These are post hoc descriptive breakdowns of the same 8,000 answers.

| Trigger clauses | Episodes | Formula seen in training | Ordinary hits | Shuffled hits | Difference |
|---|---:|---:|---:|---:|---:|
| 1 | 167 | 166 | 2,180 | 2,176 | +4 |
| 2 | 166 | 8 | 2,007 | 1,962 | +45 |
| 3 | 167 | 0 | 1,850 | 1,706 | +144 |

Formula identity ignores clause order and swaps of a clause's positive flags.
Of 174 recurring formulas, 156 also recur under the same law. The net
difference on unseen formulas is +185 of 5,216, and on recurring formulas
+8 of 2,784. Formula recurrence, clause count and answer prevalence are
confounded. Of 27 suffix measurements that repeat a mask within the same
prefix, the net difference is +5. The other 7,973 account for +188.

The cyclic shuffle keeps each noisy response series together, preserves
the Share or Subscribe law and always changes the number of clauses.
Each practice source edit has the same membership response under both
laws. These checks therefore test noisy conditional predictions only.
They cannot establish learned choice of law, orientation, four-clause
generalization, long edit sequences, a causal advantage per extra episode
or success at a scientific gate.
