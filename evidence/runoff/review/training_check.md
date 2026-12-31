# Review of practice, masking and training records

From the evidence directory, using the recorded CPU PyTorch and NumPy environment, run

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m runoff.review.practice_check | cmp - runoff/review/practice_check.json
python -B -m runoff.review.training_check | cmp - runoff/review/training_check.json
python -B -m unittest runoff.review.test_training_check
```

The standard-library practice reader takes about seven CPU seconds. The training reader includes practice regeneration and takes about 15 CPU seconds. Neither invokes the measurement port, optimizer or grading code. No trained tensors are read.

## Provenance and split

The practice reader rebuilds the 32 commands and all 320,000 signed noisy replies. For each partial matching it independently computes volume balance with disconnected trays retaining their own capacities, then checks against the closed forms from [the preflight review](check_flows.md). All 100 block commitments match. The 10,000 episodes consumed 320,000 resets and replies, 1,820,000 ticks and 5,460,000 settings. Replaying a row for optimization carries no further meter charge.

The practice keys 9100000 through 9109999 are separate from 82100 through 82107 and 83100 through 83115. There are 3,334 one-link, 3,333 two-link and 3,333 three-link setups. Each timing occurs 5,000 times. No practice system contains four live links. The component rules, inlet names, measurement schedule and many substructures recur. The scope of the holdout is full composition and fresh setup draws. The labels used by the objective are paid meter values. Source inspection found no assignment, scoring target, gain, case identifier or teacher label in the predictor inputs. The handwritten component library is substantial prior information.

## Signals and interventions

The reader reconstructs the published PyTorch random streams and independently decodes the schedule and donors. It compares separate NumPy features with the writer's public preprocessing on all 50,000 row passes per intervention. Every channel matched exactly. The 25,106 prefix masks and 24,894 random masks expose between zero and twenty joint readings. Each mode has 601,646 withheld pair targets plus 898,354 visible solo and pair reconstruction targets. These are repeated uses of the same practice measurements. Openings contribute to neither loss.

As recorded in [the control clarification](../controls.md), shuffled permutes within each setup, leaving 10,132 of 220,000 joint entries in position. Cross assigns each column a separate 100-cycle and preserves no original donor. The first ten readings are unchanged. In 109,686 cross assignments the donor's apparent sign from its solo readings differs from the recipient's. Both controls also transform the labels used in the held loss. Cross substantially changes task consistency, so this comparison alone cannot identify a benefit specific to learning the correct connections.

The full outcome tensor reaches the writer, with solo and joint visibility enforced inside preprocessing. Replacing the hidden entries with NaNs and unused openings with large values left all writer outputs unchanged in the first batch of each mode. This checks code behavior, with no process isolation guarantee. The tests also check orientation reversal, changes to visible values, order, donor cycles and tampered commitments.

## Forward calculation and checkpoints

Rebuild all 2,800 legal directed component rows and 40 independent storage rows using projected one- and two-tray recurrences. The remaining 400 self-link slots have zero mixing weight. Replacing them with large values in the initial batch had no effect. The initial 54,538-parameter digest matches. Using that initial writer without gradients, both terms of the first loss match exactly in all modes. The initial withheld mean squared errors were 41.60 real, 42.55 within setup and 1,315.68 cross. Independent summation of the probabilistic component outputs agrees within 9 × 10⁻⁶. The twelve normalization iterations are approximate. The largest initial deviation of a site's incident weight from one was about 0.000314.

All three public histories contain 100 linked blocks and 2,000 update records each. Every reported pre-clipping gradient norm exceeds two. The receipt includes stage weight digests and resource sums from the records. The separate parity log reproduces the first two blocks, 40 steps, including checkpoint digests and all loss and norm values. This verifies the published chain and early parity only. It does not independently recompute later gradients, optimizer updates, saved tensors, wall time, deployment behavior or the full uninterrupted trajectory. The checks share PyTorch random draws and the public writer for first-batch inference. Reconstructed masks and later intervention permutations follow the code, with no per-step input logs to independently authenticate the complete runtime history.
