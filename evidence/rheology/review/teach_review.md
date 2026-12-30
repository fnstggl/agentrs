# Independent internal check of practice and neural identification

Run from `evidence/` in the same Python and CPU Torch environment. Set
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and pipefail.
The following commands use the original local data and model checkpoints.

```sh
python rheology/review/teach_review.py validation | cmp - rheology/review/validation.json
python rheology/review/teach_review.py replay | cmp - rheology/review/replay.json
python rheology/review/neural_review.py | cmp - rheology/review/neural.json
python rheology/review/test_teach_review.py
```

The public archive omits the binary checkpoints. To recreate the networks
in memory using the declared generators and archived training metadata,
substitute `teach_review.py public` for the validation command and
`neural_review.py --public` for the inference command. These slower routes
retrain all 24 networks. They can test the archived hashes and predictions
but cannot certify original optimizer buffers or historical process state.

The reconstruction imports no production model, host, selector or grader.
It uses the same CPU tensors, ordered operations, GRU, AdamW and random
initialization for numerical comparability. Hash equality on a different
library build or hardware is uncertain. The shared runtime and filesystem
do not provide external isolation.

## Reconstruction

All 80,000 practice and 768 validation episodes, 102,406,624 training
units and 982,144 validation units were reconstructed. Fees cover all
32 offered observations plus 32 future replies per episode, even when
the network sees only a shorter prefix. Each checkpoint reports the full
collection fee, including the zero-training model. The arms reuse these
same datasets.

All 96 archived and local records matched, including all weight hashes,
paid-prefix digests, validation metrics and the initial finite-difference
checks. I independently trained the three group 20 trajectories from reset.
Every block mean loss, clipping norm, parameter hash and optimizer state
matched at 0, 100, 1,000 and 10,000. A separate reload of the live 1,000
checkpoint reproduced both the final weights and AdamW moments. Other
groups' validation was recomputed from checkpoints. Reported time and
peak memory were sanity checked only. New local runs must match the archived
deterministic fields. Their CPU, wall, collection time and peak need only
match their own local records. The production reload checks model
weights, configuration and code, but does not recompute the paid-prefix
digest or independently authenticate optimizer moments.

| Model | Parameters | 0 | 100 | 1,000 | 10,000 |
|---|---:|---:|---:|---:|---:|
| Ordered | 105,382 | 22.40% | 21.72% | 38.04% | 55.23% |
| Flat | 55,846 | 22.16% | 22.82% | 37.10% | 55.42% |
| Rotated replies | 105,382 | 22.40% | 20.00% | 13.63% | 13.67% |

These percentages are mean validation tolerance accuracy on new practice
episodes. At 10,000 the flat alternative was slightly ahead. Its capacity
also differs. The negative control rotates target arrays across a batch
while leaving their query words in place. Only 1,244 of 2,560,000 positions
kept the same future word. This damages the association between the query
and outcome as well as the association with the generating device.

## Exposure

All eight groups saw all 208 simple switch components and 28 simple
sliding components in practice. Count each evaluation component or
subset once per group if it occurred inside any corresponding practice
device, ignoring output orientation.

| Components shared within a device | One / 64 | Pair / 224 | Triple / 448 | Four / 560 | Five / 448 |
|---|---:|---:|---:|---:|---:|
| Switch | 28 | 27 | 0 | 0 | 0 |
| Switch with gains | 28 | 0 | 0 | 0 | 0 |
| Slide | 17 | 16 | 8 | 1 | 0 |
| Slide with gains | 17 | 12 | 0 | 0 | 0 |

No full evaluation composition could appear in practice because the orders
are eight versus two through five. This counts literal components. It
does not resolve equivalent input-output behavior. Every available
component's response column, including previously unused asymmetries,
is supplied during inference and training. No hidden device index or
component label is required to reproduce learning.

The 4,096 prefix bank positions contain only 3,038 distinct words.
The same 2,048 long words serve all groups and validation. All 24,576
validation goal occurrences had appeared in the group's practice. Of 768
validation devices, 129 repeat a practice component set, seven repeat
even the gains, ignoring orientation. The 1,024 evaluation goal words
have zero overlap with the long practice bank. The groups share the bank,
engineering choices and public quadrature. Fixed code and PRNG access
prevent a claim of blinding.

## Live path

The reader reproduced all 960 pre-reply weight hashes, conditional-variance
rankings, purchased words, predictive and projected values, sparse proposals
and cumulative proposal meters. It checked 704 final neural digests and
dense forecasts including the late alterations, plus the live projection,
target choice and scalar refits for live, cut, sham, identity and restoration
on all 32 primary investigations at both budgets. Scope excludes rebuilding
VM bytecode, reselecting pooled and mass-only sparse models, non-neural
solvers and the three alternative buyers.

The floating-point gate gave an entire family exactly zero mass in
100 of 240 switch acquisitions and zero of the other 720. Within-family
smoothing cannot prevent this. Dense switch accuracy was 358/1,024 at
16 and 464 refreshed at 32. Flat reached 354 and 474. Corresponding
ordered slide totals were 1,014 and 1,021. Dense keep and reverse
predictions each reached only 163 then 168. The deterministic static
compatibility branch supplies the control behavior in deployment. Dense
results use only the anchors for calibration. The evidence is developmental,
with no sign-off or promotion.
