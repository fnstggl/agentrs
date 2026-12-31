# Median filter readback

Internal development check on the seven main schedules and the
preflight panel. No extra interactions. From the evidence root use
the same Python environment and the two shared native libraries
used for acquisition. The two acquisition readers also accept
`--library` for the corresponding rebuilt object.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=despike/review
buyers=(plain spread cover entropy paired active rival)
python -B -m unittest despike.review.test_read
python -B -m despike.review.read_exposure | cmp - "$d/read_exposure.json"
python -B -m despike.review.read_tape | cmp - "$d/read_tape.json"
python -B -m despike.review.read_tape active rival | cmp - "$d/read_tape_adapt.json"
python -B -m despike.review.read_neighbors | cmp - "$d/read_neighbors.json"
python -B -m despike.review.read_neighbors active rival | cmp - "$d/read_neighbors_adapt.json"
python -B -m despike.review.read_pairs | cmp - "$d/read_pairs.json"
python -B -m despike.review.read_active | cmp - "$d/read_active.json"
python -B -m despike.review.read_rival | cmp - "$d/read_rival.json"
python -B -m despike.review.read_paid "${buyers[@]}" | cmp - "$d/read_paid.json"
for m in base alt support; do
  python -B -m despike.review.read "$m" "${buyers[@]}" | cmp - "$d/read_$m.json"
done
```

## All-input certificate

An odd median reaches level j exactly when a strict majority reach j.
Apply this twice. Each threshold is a monotone Boolean function.
Its minimal winning masks choose the minimum winning number of groups
and the minimum winning number of ages within each of them. Groups are
disjoint. Every winning assignment contains such a mask, and removing
any selected age from that mask makes it lose.

Wide has 300 minimal six-age masks, Deep 270. Every age used appears
in at least one mask. Each within-group pair occurs in 60 masks for
Wide or 54 for Deep. Every cross-group pair occurs in 36. This recovers
both target partitions from complete clean behavior. More generally the
reader compares mask families, including mixed widths and coincident
functions such as three singleton groups versus one triple. A mask
winning on only one side gives a binary separator. Every discrepancy
contains one of these, so scanning in integer order minimizes the
greatest age required, hence reset length. Opposite signs separate
immediately at zero. A shorter word can be placed before tick 31 by
padding with initial zeros.

The VM check reuses only the earlier Snap integer parser and one-tick
evaluator. It reconstructs canonical bytes, checks the delayed writes
form the exact raw-input shift, validates each min/max table and its
index arithmetic, and proves the output on every binary assignment to
the declared ages with packed truth tables. This covers all eight
levels by thresholding. It executes actual nodes on all measured ticks,
including warmup, and checks the next state and outputs against an
independent array calculation. The reference check includes a separate
literal recurrence. All 40 exposure records and 16 changed-law
collision witnesses match. The exposure summaries give the best
current-sample polarity and arbitrary mapping, then the same two
hindsight bounds maximizing over every single age. Even a free level
map on the best age scores just .36639 on Wide and .35947 on Deep.

## Measurements and selection

All 280 tapes reconstruct, including 8,960 orders, 331,520 moves,
35,840 levels, the five fixed schedules and their exact pre-reply
forecasts. The hashes bind ordered commands and earlier replies.
Eligibility uses reported clocks and peak memory. This cannot establish
process isolation, historical timing, or unseen reads.

Active checks all 320 menus and 1,200 informed choices, using the
frozen majority kernel to regenerate endpoint proposals and independently
recomputing errors, reduction, noisy marginal forecast and diversity.
Rival checks all 23,456 menu words, legal selections, refit and work
identities, and forecasting normalization. It reconstructs 972 forecasts,
including the full first group using the shared beam proposal kernel,
all initial pre-refit steps and all single-lag shortcuts. On 44 ranked
decisions it evaluates the complete four-sample joint channel by dense
tensor products. A reduction-order sensitivity occurs at group 1218100,
Wide, order 32. Dense evaluation gives index 39 a 2.22e−16 advantage
over 17. Repeating the original order gives the recorded index 17 a
4.44e−16 advantage. The other groups' unobserved beam members and
remaining ranked decisions are outside this numerical check.

The paid-score reader checks 6,720 selected programs excluding references,
all 32 lags and the exposed loss and work identities, including 1,792
Scan path endpoints. It takes optimizer trajectories as supplied. It
does not establish optimality of the searches or recompute every
synthetic nomination. The release checks cover 7,000 program records
including references and 10,640 grades. They match both polarities,
13 grade ties, 27 frozen sign changes and all goal feature bytes.
No recorded cap failures. Maximum charged release plus head was
2.514 CPU seconds rounded up, maximum peak 74,096 KiB. The summaries
give mean Q, mean hindsight arbitrary-feature mapping ceiling, two
stratum hit totals, then counts reaching .90, matching specification
and orientation, matching all histories and matching all goals.

On six schedules Rival and Peak reproduce every true filter and display
at 16, frozen 32 and fresh 32. On Paired at 16 each misses one Wide and
one Deep case. Even perfect decisions there could improve means by
only .05951 and .06412 respectively. Fresh 32 Rival and Peak match on
every schedule. The attainable gain over a conventional perfect result
is zero on this panel. All 8,771 perfect grades also match on every
legal history. Eight shared groups cannot establish a population ceiling.

## Limits of identification

The local examiner check tests all 255 replacements plus 75 Wide or
90 Deep cross-group exchanges per true model and prefix. In 75,600
comparisons none reproduce the paid clean vector or match or improve
the true model's observed loss after sign fitting. Each summary lists
four counts per edit type, equal clean, equal both sign errors, equal
best error and strictly lower error. Remaining counts give instances
with equal clean neighbors, such neighbors differing on goals, repeated
prediction vectors, instances with distinguishing examples, total truth
loss and wrong truth sign. This is a local result.

The separate `read_pairs.json` gives two counterexamples to global
injectivity of the Paired design. These were found by exploratory search
for neighboring pairs minimizing prediction differences and observed
errors, with the true assignment available for initialization. The
16-order Deep pair at group 1218101 predicts every paid tick identically
yet differs on 669 of 4,096 fresh levels. The 32-order Wide pair at
1218100 differs on 694. Their common error totals are nine and 68 versus
two and five on truth. At each additional error the likelihood is
multiplied by 1/133 at the fitted sign. These witnesses have little
likelihood relative to truth and give no useful lower bound on average
prediction error. They illustrate why exact recovery on the tested
records alone cannot establish identification for all possible devices.
