# Independent intervention training check

The regenerated 500 practice blocks matched the ordered index and every
saved question, reply and charge. The input generator used separate
device seeds 907121–917120, disjoint from both the question seeds and
the development panels. Each block shares one set of 32 observed and
32 future four-mask experiments among 20 devices. The first 16 observed
replies are reused in the 32-prefix loss. The 10,000 panels cost 640,000
resets and scalar replies, 2,560,000 masks and 30,720,000 individual
switch settings. All three training modes reuse these purchases.

The reader reconstructs the 1,320 triples in lexicographic order,
simulates writes forward and checks both reply sets before fitting.
Only the recorded counts and public words leave the verification stage.
Inversion is inferred from the opening. The loss target is isolated from
the model inputs. No eight-mask assessment reply, device seed, wiring
or class label appears in the practice records. No future word exactly
repeats its own observed prefix's word. Among 16,000 future word slots
shared across panels, 55 share a final mask with the first 16 words
and 108 with the full 32. Such a response is determined on the select
law. These are exposure counts within blocks. The code and replay
checks do not certify process isolation.

## Law weights and forecast

The independent calculation obtains the covariance from raw second
moments, scales it by 8 × (1320 − 8) / (1320 − 1) for sampling without
replacement, and adds 0.05 to its diagonal. The 12 plain columns enter
with equal frequencies because each represents 110 triples. Cholesky
solves give the scores, leverages and log determinants. Static laws
are excluded when identical final masks have differing observed
counts. All 20,000 prefix-law distributions and intermediate matrices
matched within 2e−8. This is an equal-weight Gaussian approximation over
three laws. Practice itself is evenly split between the two nonlinear
laws.

| Paid | Actual practice law | Plain top | Select top | Store top |
|---|---|---:|---:|---:|
| 16 | Select | 316 | 4,682 | 2 |
| 16 | Store | 0 | 2 | 4,998 |
| 32 | Select | 0 | 5,000 | 0 |
| 32 | Store | 0 | 0 | 5,000 |

The updater runs only when the highest-weight law overall is nonlinear.
The plain winners at 16 bypass it. The remaining law components retain
their conditional linear means. Static contradictions exclude both
static laws on 4,643 and 4,656 panels respectively. This table uses the
practice schedule for retrospective diagnostics only.

An independent float64 NumPy recurrence compared 23,040 neural outputs
and 7,680 Gaussian baseline outputs across the saved stages and both
prefixes. Queries included practice inputs and separate unlabelled
eight-mask words. All differences were below 1e−4 for the neural
forecast and 2e−5 for its float32 control. The separate double-precision
Gaussian routine was also checked with both polarities.

## Training and controls

The in-memory training loop shares the production updater, forward pass
and PyTorch Adam implementation. It reconstructs the two mean squared
losses, equal prefix weighting, feedback pairing and optimizer schedule.
Across 1,500 updates it matched every logged loss, gradient norm and
post-step key. All 12 snapshots and final optimizer states matched.
The result digest per mode covers ordered step, loss pair, gradient norm
and key. No norm reached the clipping threshold of two. Timing and
memory fields are outside the numerical commitments.

* The recurrent procedure makes three allocations with two feedback
  updates. The feedforward control leaves both recurrent tensors fixed,
  with four active optimizer tensors versus six.
* Shifting future counts by ten positions preserves the law because
  the schedule alternates classes. The common query words also survive.
  The control breaks device-specific pairing while retaining class and
  input effects.
* A common scalar logit bias cancels analytically under softmax.
  Floating-point gradients can still update its optimizer state.
  The nonzero-gradient counters in the report do not measure causal
  contributions.

The four synthetic tests cover forward store timing, input isolation
under changes to loss targets, disabled recurrence, and one central
finite-difference direction per active parameter tensor in every mode.
The checks concern this one initialization and training trajectory.
They supply no deployment comparison, independent effect interval or
resume certification.

## Reproduction

With the original local cache and the original CPU PyTorch build, run
from the evidence directory. The scripts do not write checkpoints.
One full set of checks took about 115 CPU seconds.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest aggregate.review.test_training
python -m aggregate.review.training aggregate/.cache | cmp - aggregate/review/training.json
```
