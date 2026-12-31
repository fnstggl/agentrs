# Replay of learned deployments and memory interventions

From the evidence root, use the recorded data directory and the root
containing regenerated checkpoints. The latter defaults to the data
directory. A fresh reconstruction can use two temporary directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
records="$(mktemp -d)"
weights="$(mktemp -d)"
python -B -m prefill.archive unpack "$records"
python -B -m prefill.learned_data unpack "$records"
cp -R "$records/lessons" "$weights/lessons"
for mode in live blind individual shuffled
do
  python -B -m prefill.learn "$weights" "$mode"
done
python -B -m unittest -v prefill.review.test_memory_check
python -B -m prefill.review.memory_check "$records" "$weights"
```

Compare the last output with [memory_check.json](memory_check.json).
The replay requires all seven checkpoint files. It compares the ordered
float32 parameter digests with the locked identifiers. The live
checkpoints are updates 0, 5, 50 and 500. The controls use update 500.

## Independent calculations

The reader checks the source manifests, 240 paid tape digests, source
draws, replies and prefix commitments. It derives the feature vectors by
summing over subsets of distinct writers in each question. Repeated keys
share one membership bit. A separate implementation of the Torch forward
pass reads the frozen tensors directly and checks the exact float64
digests of all 3,360 pairs of link and reader score grids. Scalar sigmoid
probabilities and sums of squared errors check the calibration reports to
absolute tolerance 10⁻¹¹ or relative tolerance 10⁻¹². Exposure comes from
distinct writer-reader incidences in each paid prefix. Shared-reader
scoring covers 210 unordered pairs per grid. On a flat device every
dependency label is zero.

Each candidate uses the shared compiler and an independent interpreter of
the resulting D01 bytes. A separate simulator updates each affected reader's
default directly. Every displayed rating agrees. The reader checks the
selected cost and local tie value, both reversal losses, selected sign,
all fresh replies and the extra, correct and missing links, including the
original 16-prefix program refitted at 32. The 5,040 grades contain 645,120
fresh answers.

The two edits replace each non-display write with a zero-offset affine
operation on its pending value. A final block commits the transformed
values simultaneously. The reader reconstructs each edited graph,
then independently consumes the terminal writes in reverse order to
recover the original sources. Both edits restore to the locked bytes.
All traces after removal agree with the corresponding empty form,
including the calibrated shift. The sham and restoration preserve
every original trace. A fresh reversal fit for each edit checks all
2,160 grades and 276,480 final ratings. The largest observed D01
charge after editing was 1,441.

## Dependence on memory

All three rows retain 240 paths, including 144 without extra memory.
Pairs are unordered paid questions with the same final reader and unequal
actual replies. The separation column counts pairs whose live outputs
differ, even if a prediction is incorrect. Removal merges every pair.
Rescued and harmed count individual fresh ratings relative to removal.

| Locked prefix / rated prefix | Pairs | Separated | Both correct | Live hits | Cut hits | Rescued | Harmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 / 16 | 72 | 72 | 72 | 22,918 | 23,946 | 1,523 | 2,551 |
| 16 / 32 | 1,135 | 825 | 352 | 22,918 | 23,946 | 1,523 | 2,551 |
| 32 / 32 | 1,135 | 1,135 | 1,135 | 24,357 | 23,946 | 2,524 | 2,113 |

The early program separated all supported pairs on the evidence it
received, yet it lost 1,028 fresh hits relative to the empty form.
The 32-prefix rebuild gained 411 fresh hits overall. These totals
combine dependent paths and controls. The intervention establishes a
contribution from the extra state collectively. It cannot establish the
effect of a particular inferred link or the benefit of practice.

This check takes the locked populations and checkpoint tensors as
inputs. It does not repeat optimization, resample every candidate,
verify timing, establish process isolation or certify promotion.
