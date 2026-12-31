# Frozen practice prediction review

From the evidence root with the practice reader in place and the saved training checkpoints available, use

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest reserve.review.test_score_audit
python -B -m reserve.review.score_audit
```

The reader requires the published practice, learning and validation commitments plus epoch files in `work/.cache/reserve/train/{0..7}/{real,local,scrambled}/{0..12}.pt`. Pass `--train DIRECTORY` for another copy of the same tensors. Missing or mismatched files fail the review. No training, deployment, active purchase or checkpoint writes are performed.

The input reader regenerates all 8,512 purchased histories and checks the commitments. It uses the first display bit to recover orientation. For each of the first 16 sessions a counter records previously accepted multiplicities. Its sum, the repeat flag and the current reply determine a 20-bin role summary. Earlier roles condition the corresponding 40-bin pair counts with an additional multiplicity flag. The reader adds log-transformed counts in both directions. The later orders provide pair indices and the fourth denial target only.

The audit checks all 312 saved parameter hashes, common seeded initializations, optimizer step counts, permutation locks and the unused message weights in the local model. It regenerates each device's shuffle with the stated NumPy stream. The shuffle changes 58,484 of 128,000 entries and preserves individual device refusal counts. The first batch of each of 288 epochs is rescored from the previous frozen checkpoint on its assigned labels. The largest difference from the logged pre-update loss is 1.14e-7 or less. The path inside an epoch, gradients, optimizer state values and timing remain outside this review.

On 512 validation devices the reader matches all 131,072 stored logits exactly including the blind rate and the five reported checkpoints per model. A separate binary64 calculation using an explicit contraction over the intermediate role differs from float32 by at most 1.12e-6. It verifies aggregate accuracy, Brier and log loss per saved prediction array within 2e-6. Shared components are the purchased-history reader, public streams, checkpoint tensors, PyTorch initialization and low-level float32 kernels. The feature counters, forward recurrence, binary64 calculation and statistics here use separate code from the learner.

A prefix reveals an exact Fill test whenever two classes have each occurred twice before any third active class appears and the first repeat was accepted. That acceptance distinguishes Fill from Reserve. The second class to repeat is refused on that repeat exactly for intersecting pairs. Extra occurrences beyond two cannot consume another bench. Idle inputs can be omitted. The reader checks these facts against every flagged future reply using the prefix alone. Of 8,192 targets, 249 pass this sufficient test, including 104 denials. The complement can contain other directly or indirectly inferable outcomes.

| Final predictor | Log loss on 249 | Log loss on 7,943 others | Brier on others | Accuracy on others |
|---|---:|---:|---:|---:|
| Real | 0.01349 | 0.59216 | 0.20529 | 0.67267 |
| Local | 0.04013 | 0.60521 | 0.21074 | 0.66562 |
| Scrambled | 0.63508 | 0.66863 | 0.23790 | 0.60254 |
| Blind | 0.68031 | 0.67252 | 0.23976 | 0.60128 |

Real and local classify all 249 direct targets correctly. The observed difference between them persists outside this subset. These are pooled summaries over dependent within-device outcomes on the two practice shapes. They do not measure generalization to the larger graphs, ranking quality or superiority of an executable program. The shuffled control retains a device-level statistic and some bit positions remain unchanged.
