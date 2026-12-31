# Action learning readback

From the evidence root use one numerical thread and the local regenerated
NumPy snapshots and batches. The required files under
`work/.cache/gauge` are `prior/live-*/10000.npz` and its digest,
`ranking/*-both.npz`, `inquiry/*/*.npz` and the `action` JSON and
NumPy files. Use the corresponding live, ranking, probe and action
jobs in a separate working copy to regenerate these when needed.
The reader uses the earlier independent `returns_review` arithmetic.
It imports no simulation, optimizer model or evaluation module from
the producer.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest gauge.review.test_action_review
python -B -m gauge.review.action_review | cmp - gauge/review/action_review.json
```

## Checks

Rebuild each purchase and all independent uniforms from the block seed.
The common-drive cases assign all physical gains the anchor value while
leaving public connectors arbitrary. Check both committed models, the
public record, every local array seal and the absence of repeated complete
histories. Cases use independent generator coordinates from the earlier
inducer and rank practice. A repeated word receives the reading at its
own new position.

Regenerate features, 72 edits and reference-normalized masks at each
initial prefix and each extension. The initial offer representation
uses only the initial context and candidate words. All four alternatives
use different purchase indices. Only one of them is present in an
extended fit. The long view adds the two subsequent common probes.
All views share eight final assessment orders. Neither those words nor
the padding enter an update. The independent first-occurrence edit
reader selects one eligible candidate, checks its fresh head under
a second summation order and uses that second head for the held loss.
Each return deducts .001 or .003 from the improvement in Brier loss.
The intervention is a new edit selection with a fresh calibration
and cannot isolate a change to calibration alone.

Rebuild the action networks with the original CPU tensor library,
initialization, Adam rule and norm clipping. Recompute all scaling
from training blocks, center each four-action error before squaring
and retain the additional .05 uncentered term. Check training curves,
weight bytes, held logits and choices, and variance, random and best
outcomes. Scrambling rotates the credit by one within the same
installation. The blind scorer sees only channels 0 through 15.
The held evaluation chooses the first maximum and scores every policy
against both horizons.

## Findings

All 96 blocks, 86,400 candidate pools, 32 learned action
models and 6,400 optimization updates matched. The largest change to any
loss or return from independent head summation was below 8.33 × 10⁻¹⁶.
No assessment word repeated a preceding word within the same episode.
Across episodes, 2,350 offers and 1,182 common follow-up words repeated
an earlier word in their own context. All were purchased anew. The
preferred branch by measured loss changed between horizons on 3,752
installations.

The retained variants determine actual nominations, candidate mixture
weights and forecast variance. Features 30 and 31 (indexed from zero)
summarize rank scores over all 72 spellings, including masked ones.
Excluding duplicate spellings changed the reported standard deviation on
all 9,600 root contexts and the maximum on 93. A separate sensitivity
check uses these two substitutions at validation, leaving weights
and normalizers untouched. It changed 28 of 1,600 Horizon choices,
29 Myopic, 31 Scrambled and zero Blind choices. This is a diagnostic
for dependency on the representation of duplicates, without retraining
or deployment.

On 1,600 held installations, the three-order mean return was −.001167
for Horizon, −.001231 for Myopic and −.001349 averaged over all four
offers. These numbers include the .003 common price. Horizon selected
a top delayed offer on 407 installations and Variance on 426. A higher
mean return can coexist with fewer exact maxima. The scores give
little evidence that the two additional orders are crucial to choosing
the first one.

## Coverage and caveats

Paid work is 9,600 × 32 orders or 3,072,000 actions. The orders comprise
115,200 initial context, 38,400 alternatives, 19,200 common follow-up,
57,600 padding and 76,800 final assessment words. Logical added evidence
across the eight branches is 153,600 word uses. Assessment reuses the
same readings nine times, yielding 691,200 logical uses. The objective
accounts for distinct physical purchases separately from hypothetical
extensions.

The rotation of starting lengths makes every optional offer refer to
connector 4 or 0. The held blocks only test prefixes 14 and 18, while
training also uses 6 and 10. Other connectors and prefix lengths lack
direct validation here. The eight nonreference roles are exchangeable
under the analog design, which can support some extrapolation. The exercise tests relative value on a menu
of four. It cannot establish performance on the full menu of sixteen
or an entire closed-loop purchase sequence.

Historical measurement fields are checked for finite nonnegative
values. The largest reported batch intervention used 6.07 CPU seconds
for 100 histories with nine fits each. Every recorded stage stayed
below 512 MiB. CPU and peak reports are archived values. Neither process
isolation nor original timing is independently observable. Training
and batch measurements do not certify deployment caps. The scope
ends at practice and validation.
