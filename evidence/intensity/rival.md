# Discrete conventional pressure test

Both alternatives use the same paid frame lists and readings. They see no
device identifier, role or practice record. Both use the full physical
prior for allowed coefficients and modes. The search approximates the
conditional distribution and has no optimality certificate. The shared
C++17 implementation uses one CPU thread. Build from the evidence root.

```sh
mkdir -p work/.cache/intensity
c++ -O3 -std=c++17 -fPIC -ffp-contract=off -shared intensity/rival.cpp -o work/.cache/intensity/rival.so
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest intensity.test_rival
python -B -m intensity.rival_draws
```

The shared object can also be supplied via `INTENSITY_RIVAL_LIB`. The
function `solve_both(x,y)` returns `peak`, `distilled` and `work`. The
first two are each one pair of integer branches. The shorter `solve(x,y)`
returns the distilled graph. Charge the whole shared solve for either
result compared as a standalone choice. Add the actual D01 build, head
and release charge separately. Include no estimate of the hidden gains
in the released program.

## Search

1. Estimate display polarity by comparing average readings in potentially
   active frames with those on silent frames preceded by up to four silent
   frames within the order. This is a heuristic and can be wrong. Multiply
   the readings by this sign for search only. Profile nonnegative gains
   in [.65,1.35] and bias in [−240,240] by the interior least-squares
   solution or a search of the box faces, edges and corners. Use half the
   residual sum of squares divided by 160² throughout.
2. Cover static, six unordered Window lag pairs and twelve ordered Motion
   lag pairs. When there is no possible overlap at lags 1–4 the two Motion
   orientations and Window have identical observations at fixed axes.
   Use seven families in that case. Run twelve discrete starts per family,
   then sixteen more on each of the best seven, including transfers of
   fitted axes. Protect the supplied static program when it is within
   32 loss units of the best preliminary score. This is a complexity
   preference calibrated on separate engineering fixtures. Otherwise
   run 32 more starts on up to four leading families within 45 units.
   `peak` is the protected control or best annealed candidate.
3. Each coordinate sweep visits the 24 integer entries in random order.
   Holding the current gains fixed, changing one weight by t changes the
   prediction by ht + kt². If e is prediction minus reading, the change
   in squared residual sum is the sum of
   2eht + (h² + 2ek)t² + 2hkt³ + k²t⁴. Accumulate four scalars once and
   evaluate every one of the 17 legal values. Sample the finite Boltzmann
   distribution during cooling, then minimize on the final three sweeps.
   Re-profile after each sweep. The three rounds use 15, 18, 20 sweeps
   per start. Search can miss basins and scale aliases.
4. Unless the protected control wins, start 24 conditional chains at
   retained candidates. Allocate starts by relative profile weight
   exp(−.6 times the loss gap), with a factor of six on static. This
   softens a point estimate of evidence. Model volume and multiplicities
   need not be correct. Each of 72 sweeps draws gains and bias by three
   passes of univariate truncated normal conditionals followed by a
   discrete coefficient sweep. Heat the first eight, omit the first 24,
   then keep every third state. The finite rejection guard and short
   chains carry no convergence claim. On isolated observations expand
   each dynamic draw with weights 1/2 Window and 1/4 per Motion
   orientation. This represents their exact conditional relative priors.
5. For distillation, draw an independent deterministic panel of 48
   synthetic 16-frame orders, half uniform and half with persistence
   and reversals. Approximate the expected within-160 credit per frame
   by a 20-unit grid with triangular smoothing plus a .06 term favoring
   the predictive mean. Score candidate programs using the unconstrained
   two-feature least-squares head on paid data. Skip singular pairs for
   this projection, falling back to peak if needed. Try promising
   annealed programs and alternate retained draws, then three passes of
   per-coordinate moves by ±1 or ±2 from up to seven initial candidates.
   The returned graph contains no panel or committee. A distilled graph
   can have smaller measured residual than the earlier annealed peak.
   This is a separate selection method and can also hurt fresh quality.

Work includes every coefficient possibility, also repeated evaluations.
`unchanged` counts coordinate draws leaving their previous weight in place.
`restarts` counts annealing runs, `sweeps` includes posterior sweeps,
`profiles` counts box solves and `samples` counts saved chain states.
`panel` counts predictive sample-frame pairs after any alias expansion.
`judged` counts program trials including revisits, `projections` counts
successful head fits and `polish` counts local edit trials. Reported
losses at peak, control and distilled are box-profile diagnostics,
separate from the free deployed head.

## Evidence and limits

The six independent fixture seeds 841120–841125 use the stated coefficient
and noise laws with a separate stream arrangement. They share draws
across methods. Only ordinary paid orders and replies enter inference.
The dense schedule uses fresh bipolar rows, the isolated fixture fires
only at the first frame of discretionary orders, and the gapped fixture
blanks frames two, five and six. The fixtures preserve both openings.
The receipt summarizes all 108 fits. Its hash covers results and counters
without timing. It uses ordinary least squares on both returned pairs
plus the real features as a privileged diagnostic. These are synthetic
checks of the search only. Live graph compilation and judging are separate.

| Schedule | Law | Peak 16 | Distilled 16 | Peak 32 | Distilled 32 |
|---|---|---:|---:|---:|---:|
| Dense | Window | .8481 | .8501 | .9757 | .9791 |
| Dense | Motion | .8416 | .8627 | .9770 | .9700 |
| Isolated | Window | .2229 | .3123 | .5194 | .5583 |
| Isolated | Motion | .1781 | .2423 | .2930 | .3051 |
| Gapped | Window | .7708 | .7936 | .9365 | .9213 |
| Gapped | Motion | .7596 | .7605 | .8582 | .8676 |

Peak observed solver CPU was .790 seconds, with 52,728 KiB process peak.
The static control was retained in 24/24 applicable trials. An earlier
engineering trial at seeds 33000–33009, separate from this table, used
a 16-unit protection margin and lost the supplied static choice once.
Those trials also motivated keeping both outputs. The independent fixture
results leave headroom at 16. Both dense rebuilds exceed .9375 at 32
on these small averages, leaving less than 1/16 improvement attainable
there. They cannot decide a different panel.

## Identifiability

At one active lag the dynamic cross term is ±2 times the product of
the current and delayed projection. If no two active frames occur at a
permitted lag, the product vanishes. The complete conditional likelihood
is then identical for Window and both Motion orientations with matched
axes and gains. Even the fitted head is identical under coupled noise
and identical decision randomness. If two noiseless scalar targets differ
by more than 320, at most one can be within 160 of the common prediction.
On the six synthetic isolated twin panels 5,964 positions force misses
among 24,576 readings. Thus mean shared accuracy cannot exceed .7573243
on those panels. This particular ceiling relies on no overlap, the shared
history and the same predictor. It does not apply to general queries.

A legal distinguishing exercise puts identical pulses at ticks 1 and
1+d, then repeats with the latter negated. At the latter tick the
Window mean is unchanged. Motion changes by magnitude 4 times the gain
times the squared projection for lag d. The other lag is distinct and
cannot contribute an interaction at that tick. This costs two orders,
36 actions beyond commissioning, and is a noiseless separator whenever
the chosen projection is nonzero. The two axis signs can always be
flipped independently inside a square. A zero vector hides its lag.
Swapping the two nonzero entries in a two-sparse vector preserves
its bipolar squared projection, leaving a Window alias. More generally
scaling a vector and inversely scaling its gain by the square also
preserves predictions wherever both assignments are legal. All noisy
finite histories under a common policy have overlapping support. No
claim of universal exact identification follows.
