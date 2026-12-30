# Event register deployment review

Run these checks from the evidence directory with Python and NumPy.

```sh
python -B strata/review/test_deployed.py
python -B strata/review/deployed.py | cmp - strata/review/deployed.json
```

The optional forward check requires PyTorch and locally regenerated training checkpoints. It does no training. It requires the learned tensor digests to agree. It separately counts matches to the historical checkpoint file hashes because serialization can vary.

```sh
python -B strata/review/deployed_forward.py
```

## Reconstruction

The [pilot replay](inspection.md) retained a bank, masses and work counters per normalized transcript. [The bank archive](retained.xz.b64) contains the 96 unprotected prefixes used here, keyed by the digest of their calibrated rows. Its SHA-256 is `91b27e53708980e00d865feb39ad16959196353f9a640d2e78417081e564d213`. These banks come from a replay sharing the native sampler. This reader does not rerun particle fitting. It checks the pilot and compiled manifests, retained programs and masses against their recorded commitments, all summary hashes, all retained losses and the calibrated measurements. It reconstructs the dense, static, clustered and random arms, checks reported state sizes and uses the supplied neural plans. The archived reader checks the checkpoint chain. The [optional forward pass](deployed_forward.py) separately reconstituted 635 neural plans from the same summaries and local tensors, including proposed address hashes and confidence. All 24 local checkpoint files matched. This check uses PyTorch primitives including its GRU cell.

The reader extends the [separate D01 assembler and evaluator](grade.md) for the register. It verifies serialized sizes, hashes, cells and nodes, integer execution against direct transition counts, all predictions, both target streams, paid errors, and the 16-row seal and frozen grades after 32. Identical plans can share evaluation within a group. Across 32 cases and 96 purchase paths, all 4,320 grade entries matched, including 134 missing complete-search diagnostics with the specified penalties. The charged batches contain 1,211 distinct-per-batch programs and 59,523,072 token steps. The independent pass evaluated 726 group and plan combinations.

## Intervention and interpretation

For every compiled plan the state update depends only on the current token. Therefore the previous token and current token suffice to check every possible increment. The blank is reset. For all 193 × 193 pairs the cut gave the static increment and retained the isolated learned increment. It changed only the writes to the event register. Relabeling states and the corresponding rows preserved every learned increment. Applying the same permutation again restored the original bytes. Identical outputs follow at every prefix within the supported horizon.

All 96 protected fits used the original. Among 48 unprotected dose fits the learned state changed increments in 12, including six per cap. Ten of those 12 lost uniform-word hits against the cut. All 48 recovery fits changed increments. On the uniform tests the learned register beat its cut on 23 of 24 recovery paths at 16 and 21 of 24 at 32, tying the rest. The conventional clustered arm scored 7,855 and 11,095 recovery hits respectively, above the learned 4,488 and 7,148 out of 12,288 per cap. Repeated buyers and budgets reuse eight groups.

Every changing-law bank contained positive mass on only one mode, always the right one. For site i the diagonal lag entry is the joint probability of recovery and coverage at i. Its sum divided by total marginal coverage equals zero for a pure dose bank and one for pure recovery. The blind condition removes a mode cue together with pair information. It reproduced all learned dose effects exactly. Correct polarity and mode identification do not by themselves establish that training discovered a new physical law. The cut tests use of an induced register within the supplied representation.

## What the two moments can lose

Before quantization, marginal hits minus adjacent suppression give the exact expected scalar count for any word under the bank. They need not determine the most probable scalar count. The reader verifies a counterexample inside the complete feasible set for group 0, active recovery, 16 rows. Number its 20 archived witnesses from zero. Let A contain 0, 13, 11, 4 and B contain 10, 3, 1, 14. Every witness fits all 16 purchases. Uniform distributions on A and B have identical marginal and lag arrays. On the 48-token word formed by repeating `[8,0,52,0,133,0]` eight times, A gives `[8,24,8,8]` and B gives `[16,16,0,16]`. The mean is 12 in either case. The best exact predictions are 8 and 16.

The same issue occurs without dropping any support. Starting from the exact clipped-walk weights, add one to each A weight and subtract one from each B weight. All 20 weights remain positive with total 60. Both moment numerators are exactly preserved and the actual float32 network inputs agree. The following counts use the existing uniform goal at zero-based index 306, identified after grading.

| Bank weight by response | 9 | 10 | 11 | 12 | Most likely count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact conditional weights | 12 | 22 | 20 | 6 | 10 |
| Perturbed weights | 13 | 20 | 21 | 6 | 11 |

Only the first row uses the specified exact prior. The perturbation demonstrates a limitation for arbitrary supplied beliefs. It cannot identify how much of the measured error came from this limitation, and it supplies no evidence of two distinct exact posteriors for the same prior and purchases.

This internal check cannot verify historical isolation, elapsed time, the optimizer trajectory, search completeness or generalization beyond the exposed pilot. No gate decision follows.
