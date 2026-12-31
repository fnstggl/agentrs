# Independent readback of late arbitration evidence

The two acquired panels and neutral clones reconstruct from the public
draws. Each complete trace costs 11 actions, so each 40-case panel
costs 14,080. The neutral tapes repeat the opening half under common
random numbers. Their full cost is counted separately. Replay and
inversion transform existing data. Neither buys new evidence.

Each delayed pair stays identical on the early, mid, quiet and replay
branches through their last learned stage. The first clean differences
span purchases 25 through 32. The displayed first difference in group
375504 occurs at purchase 30, response bit 6, counting from one. At
purchase 29 the clean rules first diverge at bit 4 but both displays
give 11010100. At purchase 30 the displays are 01001000 and 01001101.
In group 375507 purchase 32 first separates the rules at bit 4 on
both clean and noisy channels. The stage at 28 still has the same
insertion output and evidence on the last four delayed pairs, including
these two. At stage 32 every delayed pair has different forecasts,
surviving states, proposed relations and executed policies. Inverting
the last eight displays reverses every final mode on the paired
majority cases. Reinstalling the original evidence restores all banks,
projections, choices, programs and grades.

| Delayed cases, mean Q × 100 | 16 frozen, refit 32 | Continue | Fresh | Conventional |
|---|---:|---:|---:|---:|
| Leader | 89.903 | 90.692 | 90.696 | 91.734 |
| Appeal | 75.250 | 77.592 | 77.766 | 81.121 |

Continued proposals never beat Fresh on any delayed majority case.
The conventional projection wins on all 16. With the original adaptive
tapes, continued proposals tie Fresh on all eight Leader deployments
and beat it on three Appeal cases, losing one. A correct final policy
can coexist with many incorrect pair comparisons. All learned
branches rescore on their own proposal evidence, so contrasts change
the incentives of the common risk ranker as well as the neural inputs.
The same real head refit removes one source of variation. It cannot
isolate a unique learned mechanism. Some delayed controls also cause
large losses on the single-order cases.

## Reproduction

From the evidence directory with Python, CPU PyTorch and NumPy, use

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache
export COUNCIL_INSERT_CHECK_LIB="$PWD/work/.cache/council_insert_check.so"
export COUNCIL_SAMPLES_LIB="$PWD/work/.cache/council_late_bridge.so"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/review/insert_check.cpp -o "$COUNCIL_INSERT_CHECK_LIB"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -Icouncil council/review/late_bridge.cpp -o "$COUNCIL_SAMPLES_LIB"
python -B -m unittest council.review.test_late_check
python -B -m council.review.late_check
```

The script outputs the canonical late_check.json receipt. Six tests
exercise paired masking, staged differences, occupancy, signs, a changed
clone, a changed response with a new hash and bad cost entries.

## Scope

* The pilot readers reconstruct the 80 actual tapes, 80 clones, noise,
  held words and prices. The delayed schedule is regenerated. For the
  adaptive schedule this checks the recorded word choices, prefix locks
  and consistency, taking the original search recommendations as given.
* Prefix evidence uses independent integer enumeration of the possible
  clean histories of each word. The surrogate weight per event is a
  multiple of 1/4 times either 26/300 or 274/300. The two policy totals
  multiply across words before mixing. The eight archived Both weight
  sets are inputs. The separate PyTorch forward equations share the
  same low-level floating kernels. All 1,440 per-case distinct prefix
  forecast digests, route values and margin hashes match. The earlier
  independent insertion and survivor readers reconstruct 1,680 stages
  and 21,840 slots, including every inherited slot and collapsed bank.
* All 640 learned selections, including 40 reused Fresh blocks, use
  the recorded risk minimizer in the regenerated proposal order. Paid
  likelihoods were checked over all 9,274 candidate entries, including
  conventional candidates in the reused objective. For both majority
  rules in groups 375504 and 375507 on both schedules the independent
  projection reader also reconstructs 926 entries in 64 scored blocks.
  The sample bridge extends the earlier reader to 24 purchases. It
  invokes the shared conventional sampler only for 384 latent ballot
  proposals and work. It supplies no heads or scores. Maximum risk
  discrepancy was below 8e-15. Other projected risks and the original
  conventional winner search are supplied. The separate new conventional
  challenge is outside this diagnostic.
* Independent graph topology, all-state transitions, paid and future
  VM checks and rational refits cover all 720 deployments, 800 grades
  and 2,457,600 fresh prediction positions. Maximum score error was
  below 1e-14. The continuation checks use real purchases at every
  grade, including altered proposal branches. All paths were eligible
  from the recorded charges. Timing is historical. The per-arm charges
  include repeated parent work and must not be added as elapsed CPU.
  Separate section fees, original reuse, setup and grading are listed.
  This readback checks supplied artifacts and consistency with the
  stated information flow. It cannot certify process isolation, hidden
  decision timing or performance outside this development sample.
