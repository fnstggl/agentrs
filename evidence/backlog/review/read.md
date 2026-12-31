# Independent backlog readback

Use the project NumPy environment from the evidence root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest backlog.review.read_test
for reader in orders active change fit challenge deploy
do
    python -B -m "backlog.review.read_$reader" | cmp - "backlog/review/read_$reader.json" || exit 1
done
```

These readers use the existing development archives and shared D01 scalar and batched interpreters. They import no acquisition, inference, compilation, grading or simulator code from the experiment. The active calculation involves roughly 1.74 billion candidate outcomes and can take a few minutes. Low-order floating summaries, especially near-tie counts and log reductions, can depend on the numerical environment.

## Public chronology and correction

The 200 tapes have 6,400 orders and 76,800 observed responses. All compulsory words, scripts, costs, commitments and replay digests agree with pre-response simulation. The blind schedules regenerate independently. Active and Corrected are evaluated at the actual observed prefix, before each new vector. At fixed type, absorbing orientation into the gains leaves an independent symmetric prior per type conditional on the law. Type one is restricted to ±2. This gives the exact one-type predictive mixture, with additional mass for controls.

Both schedules compare 212,160 eligible words over 40 devices. The reader integrates all 4,096 responses to each word. It evaluates information, reduction in absolute error for the median gain, and the reduction in the lesser Hold or Undo mass. The signed level range is −8 through 8. Reported prices and selected values check out.

The original Active buyer accumulates conditional entropy across successive direction scripts. Every one of its 199,680 eligible nonzero-script information values is negative. Script zero wins all 1,200 discretionary purchases. The original buyer measures adaptive type choice with a fixed direction. Corrected resets the entropy. Its selected script counts are 902, 7, 146 and 145 for indices 0, 3, 5 and 11 respectively. Thirty of forty pairs of tapes differ, including sixteen at the first discretionary order. Responses and actions match before each first divergence. These paired common-prefix changes are distinct from the one-step counterfactual counts in read_active.json, where the history stays fixed even after a different suggested proposal.

Original choices reproduce exactly under the independent arithmetic. For Corrected the 1e-12 improvement rule gives the same winner on 1,180 of 1,200 steps. On 20 steps an alternative summation order favors a different candidate by at most 1.51e-12 in absolute score difference. The checker requires the recorded choice to agree within 5e-12 in such cases. It checks the selected weight and value numerically, checks work totals and binds the archived trace through its replay digest. It does not reproduce the floating bytes for the rejected proposals.

## Inference

A request produces an observable signed response with expectation signed level divided by ten. The unbiased response proxy for a unit signed level is therefore ten times the response. The initial factor of five underestimates that level. The change to ten is present. This observation concerns the conditional response model. Ridge shrinkage, rounding and endpoint likelihood comparison still affect estimated levels.

At all 400 deadlines the base and scale alternatives reproduce from paid data alone. The reader advances one-hot vectors to make an explicit design matrix, solves an augmented least-squares system, checks both 2,048-entry libraries, and verifies 166,350 discrete coordinate trials. It compares likelihoods by products of integer numerators. It consults the original floating tie order only for tied candidates or numerical rounding boundaries. Recorded proposal profiles and selected releases agree. This validates the search that ran, without proving a global discrete optimum.

One convention affects all three regressions. Ridge, Level and Prior solve for the known-zero type alongside the unknowns and discard that coefficient afterwards. A separate exact rational comparison constraining the zero during the solve changes 33, 24 and 31 of the 160 Plain candidate gain vectors, including 7, 4 and 8 of the 64 candidates for history-dependent cases. No vectors change on the other schedules. These counts cover both proposed laws before terminal selection. They do not score a modified competitor.

The rival posterior factors exactly for Repeat, Active and Corrected. All 240 joint mixtures, orientations, 2,880 four-way effective-gain marginals and MAP weights agree. For all five schedules, the checker compares MAP likelihood odds with all controls, tries both laws with one-coordinate perturbations of each dynamic MAP, verifies normalization, selected sign, candidate counts, charges and replay parity. The mixed-order Plain and Cover partition functions, the full posterior samples and the synthetic search are outside this independent computation. The census totals record the declared search volumes.

## Execution

The reader checks byte round trips, gather tables, register counts and prices, and compares integer programs with independent request-time predictions. It reuses executions only for identical bytes in one installation and stage. There are 5,000 release references and 7,600 grades, covering base, scale, challenge, their replays and references. There are 2,301 distinct executions in that grouping, 4,602 scalar spot checks and 55,224 tests flipping all replies from an index onward. The earlier predictions including that index remain unchanged. The head compares exact positive and negative likelihood products and chooses positive on 605 ties. Absolute-level errors, floors for both the fitted sign family and the relaxed feature-wise predictor, masks, last-six and exact scores agree. The sum of absolute level errors divided by 98,304 is the loss on 6,144 forecasts. No recorded buyer or fit plus paid calibration misses a cap. This checks billing from measurements and does not independently certify historical timing, process isolation or chronology.

An impulse check separates behavioral equality from sampled accuracy. Fix a response history, treating each signed request as an input. Both three-slot programs are homogeneous linear systems conditional on that history. The difference has a state space of dimension at most six. Start with the two possible response-conditioned input vectors and close their span under either response transition. Five additional transitions suffice because a strict inclusion raises dimension and equality makes the span invariant. A type matches if its impulse coefficients agree throughout this test, absorbing the fitted sign. Conversely, if one differs, the input sign can vary with all responses still having positive probability. Static programs are compared by their immediate levels. A static and a queue program differ at reset.

For example, at fresh 32 on Corrected, Rival averages .98749 for Hold and .96327 for Undo. It reproduces all conditional predictions for 3/8 and 0/8 systems respectively. The same arm at fresh 32 on the original Active schedule averages .98749 and .96798. These are paired development observations on eight independent installation groups. This review does not cover later learned decisions or imply independent confirmation.
