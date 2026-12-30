# Independent replay of measurement preference training

The [reader](question_replay.py) reconstructs the practice data from
the public drawing schedule and compares each block and training state
with the archived commitments. It imports none of the study's sampler,
feature, valuation or training code. It uses the specified NumPy random
generator and PyTorch layers, autograd, clipping and AdamW. The reviewer
also implemented the earlier particle competitor. This check uses no
particle solutions, deployment data or held outcomes.

All 8,000 lessons matched, including the 45 input features, both
target horizons and paired rotations. All 3,200 updates per arm
agreed on losses and pre-clipping norms. The 80 array commitments
and 16 joint model and optimizer commitments matched the independent
reconstruction and the local records. This run took about 205 CPU
seconds for the eight histories.

## Conditioning and measurement

The reconstruction enumerates all 26,244 one-band proposal strings in
each mode. A stationary walk on an edge has 128 preimages, compared
with one for a stationary interior walk. Filtering on the exact vector
of opening counts and drawing uniformly from survivors therefore
preserves the clipped prior. Repeated draws and shared physical worlds
are possible, including when only one proposal survives.

The planning sample, its 16 simulated reference words and the 48
candidate inputs precede the draw of 128 conditional copies. Every
copy matches the opening. The copies answer all competing questions,
a blank, the companion and 16 newly drawn common goals. The random
draws use separate positions in one reproducible stream per lesson.
They are independent under the usual random-draw model. The copies
share an opening and their answers are paired across proposals.

For opening length n the measured cost is

    queries = 129n + 128 × (50 + 16)
    pulses  = 32 × (129n + 128 × 50) + 48 × 128 × 16.

Other counts are 52,488n prior predictions and 116 predictions per
planning atom. These charges describe practice generation. Verification
adds its own comparisons and checks. Across the histories the totals
were 70,524,297 measured replies and 2,518,921,504 pulses, plus
1,196,358,984 prior and 47,853,248 planning predictions. In 55 lessons
only one proposal and mode survived conditioning. No lesson shared
an identical word between its simulated and measured goals.

## Credit, controls and limits

For each bin of size z and each of the 16 goals, count how often the
bin predicts each reply. Sum the matching frequencies for each atom
across those goals. The maximum total uses one atom for the entire
bin. Add maxima across bins and divide by 16 times the sample size.
The [independent kernel](uniform_question.cpp) computes integer
numerators for uniform samples and reproduces the numerical ordering
needed to break floating-point ties in proposal selection.

Subtract the blank baseline for a probe alone. For the second horizon,
partition by the joint answer and subtract the companion-only baseline.
The two returns move together under a random nonzero rotation within
each lesson. Gains are finite-sample estimates on the same goals used
to select the medoid. They may be optimistic or negative. Separating
the global medoid can remove it from another child's choices. A
four-atom fixture gives a decrease of 1/64. The practice data include
12 negative immediate gains and four negative companion gains.

The network sees the mode fraction in the planning sample as a
conditional prior feature. The simulator's true mode, positions and
fresh target replies do not enter the policy inputs. The blind arm
receives only 12 syntax properties, including overlap with the
companion. Its scores and input gradients are invariant to changes
in the 33 masked columns. **Practice menus still depend on the
planning bank.** Holding the lesson's opening and random tape fixed
while repeating one compatible planning atom changed the syntax
features of all 16 edited proposals in the fixture. The 32 initial
offers were identical. This distinction concerns practice only.
Deployment blindness requires a separate check of question generation.

[Direct checks](question_checks.py) enumerate every admissible atom
within each child for examples at all four planning sizes. They also
form all 48 × 48 ordered differences directly, including the diagonal.
Mean square paired error is twice the within-lesson variance of the
level residuals. At initialization, double-precision gradients from
the explicit and centered forms agree to within 2.3 × 10⁻¹⁶ across
all three controls. The exact training replay preserves the order of
loss construction because autograd accumulation can differ in the
last floating-point bit.

## Reproduction

From the evidence directory use a C++17 compiler and the original
CPU Python runtime. The reader builds only the uniform-sample
verification kernel in a temporary directory. It reconstructs training
arrays and checkpoints in memory. It writes no weights. Numeric
identities and serialization may depend on the runtime version.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m strata.review.question_checks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m strata.review.question_replay
```

The [per-history output](question_replay.jsonl) counts norms above
one in credit, shifted and blind order. Negative counts are ordered
as immediate then companion. The field `unique_feedback` counts
single-survivor openings. Overlap counts lessons sharing an
identical word between planning and measured goal sets. The
[fixture results](question_checks.json) include the gradient and
menu comparisons. These checks address training correctness only.
