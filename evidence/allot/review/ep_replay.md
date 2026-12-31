# Independent check of the Gaussian update

Run from the evidence directory using the same Python, Torch and NumPy versions and a single CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m allot.review.ep_replay allot
python -m allot.review.ep_equations allot
python -m unittest allot.review.test_ep_replay
```

Optionally append the local `work/.cache/allot` directory to the first two commands.
The default path repeats the separate practice reconstruction from
[normal_inputs](normal_inputs.py). The cache option checks the exact same four
array digests against [the earlier receipt](normal_inputs.json) and validates
the individual archives. It also enables direct comparison of every saved
network and optimizer epoch in the full replay using weights-only loading.
Both modes use only the practice split. Neither script imports the production
optimizer, training loop, estimator, buyer or scoring environment.

## Method

The first script reimplements the double precision recurrence in functional
Torch and uses explicit first and second moment accumulation, gradient clipping
and Adam parameter updates. For numerical reproducibility it retains the
original order of inverse, CDF, likelihood and derivative operations. In an
earlier version, constructing both arguments before the first log-CDF changed
the order of gradient accumulation. That changed a first-step parameter by
less than 9e-19 while retaining the identical recorded loss and float32 hash.
Every replay epoch therefore also reports full float64 weight, trajectory
and optimizer moment digests. A test alters a parameter by 1e-15 to illustrate
the precision limit of the published hashes.

The second script replays the smallest trained fit. It uses NumPy and scalar
erfc to recompute predictions for every 29th held row, including the opening
dummy positions. It solves one separate 16 by 16 system for each site after
subtracting that site's matrix and vector contributions. From the resulting
cavity mean and variance, compute the standardized signed margin a. The three
independent sign probabilities and the paid price determine eight masses.
Normalize and marginalize each side separately, without subtracting the
positive probability from one.

Let u and v denote those posterior sign probabilities and let h and g denote
the standard normal density at a divided respectively by Φ(a) and Φ(−a).
The mean shift in units of cavity standard deviation is δ = uh − vg. The raw
second moment about the old centre is u(1 − ah) + v(1 + ag). Subtract δ²
and clamp the resulting variance ratio f to [0.03, 1]. With cavity standard
deviation s the undamped parameters are (1/f − 1)/s² and ((a + δ)/f − a)/s.
Clipping affects the linear term as well as the precision. Both are
individually rescaled in the learned path, prior to half damping.

For a neutral likelihood these identities give δ = 0 and f = 1. A previously
nonzero site halves with each neutral update. A fresh neutral site stays
zero in exact arithmetic. The clipping and the independent-sign approximation
within a block mean these updates do not recover the exact physical posterior.

## Results

All six fits from the shared initialization reproduce 1,332 minibatch losses
and hashes, 36 permutation digests, all saved model tensors and both Adam
moments at each epoch. The held results match for every condition, including
Brier score and log loss. The 3,600 reserved answers are clustered in 450
practice forms. Eight questions repeat a comparison from their measured support.

| Nominal episodes | Normal training hits | Rotated episode targets hits |
|---|---:|---:|
| 100 | 3,257 | 3,264 |
| 1,000 | 3,269 | 3,196 |
| 10,000 | 3,263 | 3,194 |

Shared analytical hits were 3,260 at six rounds and 3,262 at 48 rounds. The
last trained fit has lower loss than either analytic fit. The difference of
one correct pair against 48 rounds does not establish superiority.

The direct-solve check covers 16 held forms, or 1,104 site positions per
iteration. It includes 1, 6 and 48 analytical iterations, six learned iterations
and six more after an initial fit to 12 price blocks. Maximum logit discrepancy
was below 2.35e-13. The six-step learned fit clipped 47 variance ratios above
one, counting ratios above 1 + 1e-10 across the six iterations. No ratio went
below 0.03 in this sample. Four centered finite differences with step 1e-5,
one direction for each trainable tensor on six of the held forms, agreed with
autograd within 2.49e-11. The two duplicate positions in the singleton opening
have neutral likelihoods. Across held forms their maximum absolute final site
coefficient was 7.01e-14 or less for normal-target training, 5.64e-13 or less
for rotated training and 7.36e-9 or less after 48 analytical steps.

## A balanced price can carry joint information

Take one isolated Flexible price with request 0 repeated six times and
slots 0, 1 and 3 in runs of lengths 1, 2 and 3. Center the reading exactly
at count three with price scale 2.5. Under the working likelihood, signs
110 and 001 have weight one, every other sign tuple has weight at most
exp(−0.5 × (2.5/0.28)²). This price almost determines the event E that
the first two signs agree and differ from the third. Yet the weight of
every sign tuple equals that of its complement. At the initial symmetric
Gaussian, all scalar sign probabilities are one half. Each scalar update
is zero, and rescaling those zeros cannot break the symmetry. This persists
by induction for an isolated price, including the learned rescaling.

For the actual normalized comparison vectors the prior pair correlations
are 7/8, 3/4, 7/8 in order 12, 13, 23. For signs S taking values ±1, the
indicator of E is (1 + S₁S₂ − S₁S₃ − S₂S₃)/4. Applying the Gaussian sign
correlation 2 asin(ρ)/π gives prior mass 1/4 − asin(3/4)/(2π), about
0.115. Consequently the exact posterior of E under this Gaussian and
price likelihood exceeds 1 − 1e-14, whereas the fitted Gaussian stays
at the prior. The test uses an isolated price as an equation check.
Other context in a complete form, including commissioning measurements,
can break this symmetry and make the price useful.

## Scope

The first check shares Torch kernels, differentiation and numeric operation
order. The second checks a subset of sites and derivatives by different
formulas, without proving global stability. The eight tests challenge neutral
likelihoods, half-normal truncation, negative precision, damping, padding,
sign reversal, digest sensitivity and the balanced price. The review
compares stored charges and checkpoint metadata without authenticating
timing. It draws no conclusion on held compound allocation, service,
deployment, private assessment or the scientific gate.
