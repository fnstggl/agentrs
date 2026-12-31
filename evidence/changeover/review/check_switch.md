# Independent switch and readout fixtures

From the evidence root with NumPy and one CPU thread, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m changeover.review.check_switch
python -B -m unittest changeover.review.test_check_switch
```

The receipt covers invented cases only. The checks took under one CPU second. The compiler under test emits bytes that are parsed and run by the earlier separate integer reader in `aliases.review.reference`. A second count calculation splits each demand stream into runs, keeps voiced runs (of length at least two for Confirm), and counts value changes starting from off. A silent run interrupts confirmation. Two same-valued qualifying runs on either side of silence incur no second charge.

## Recurrence and exposure

For each switch any pending change must be the complement of its current bit. Storing that a mismatch is pending suffices. A new mismatch then switches exactly once, clearing pending. Silence or a request matching the current bit also clears pending. To see why it matters, take the first recipe in the joint example. The one-job prefixes [0] and [3] produce the same Confirm counts and the same original bins. Appending [3] gives counts [0,0,0] and [1,1,0] respectively.

Three admissible synthetic recipe triples cover all 27 simultaneous demand patterns. The reader checks all binary settings and pending states, every local old count 0 through 39 and every token, including end of stream. Counts at different positions rotate through this range. A separate dependency check excludes cross-channel reads in the updates. Many injected states are unreachable. The 96,360 local transition cases and all 68,921 admissible packed count triples gave the prescribed integers. On these graphs the output depends only on the old counts. The terminal token thus exposes all prior jobs, and possible clearing of pending at termination is unobservable. For schedules of length at most 40 each count stays at most 40, below the base 64 carry boundary. The largest fixture uses nine registers, 60 nodes and 33 gather entries. Every reference channel is an actual count.

A separate Gaussian reconstruction uses paired sine and cosine samples. The fixtures include five unrelated seeds and 810 terminal count checks. The independent fit eliminates the intercept, solves three centered normal equations by rational row reduction, then reconstructs the intercept. It takes the recorded binary64 readings literally. The positive penalty on the three slopes and a nonempty history guarantee a positive definite system even with no changes. Rank zero returns the signed 3.5 anchor on every slope. The maximum fixture coefficient difference from the runtime fit was below 1.6e−14. These checks concern this compiler and legal inputs. A three-digit bound by itself would not exclude illicit use of counts in an arbitrary graph.

## Identifiability and a joint test

There are 40,950 admissible single-switch strings. For either timing, take A and B demanding opposite voiced settings on the first switch. Compare (AABB) repeated n times with all 2n copies of A followed by 2n copies of B. Class multiplicities agree, so every static bin reassignment collides. Both dynamics act identically on doubled jobs. Each switch with opposite voiced demands incurs 2(n−1) additional charges on the alternating schedule, while all others have equal counts. Since all rates are positive the difference cannot cancel. At n=2 these are legal short probes. At n=4 the two length-16 goals differ by at least nine clean units, so a common prediction cannot meet both 2.5 tolerances. This proves an order distinction without estimating its prevalence. A single job with any on-demand also distinguishes Immediate from Confirm in clean cost.

For a separate binary identification game, condition the public recipe prior on the four legal completions in the receipt. Only two entries of one switch vary, uniformly and independently between off and on. The target is their inequality. Prices, orientation and intercept can remain unknown. Opening replies have the same distribution under all four possibilities. After these openings, [1,1] and [2,2] each give no marginal information about inequality even conditional on all nuisance parameters. Together, predict inequality for an absolute report difference above 0.75. The equal case has mean difference zero and the unequal case a mean of magnitude at least 1.5. The noise difference has standard deviation sqrt(2)/4. The conditional error is at most 0.033895 using the two-sided Gaussian tail. With an illustrative extra fee 0.01 per reading, the guaranteed joint utility exceeds 0.946 against 0.50 for stopping and 0.49 for a single probe. A known target favors stopping. This is a feasibility witness on a stated conditional prior with sunk openings. No such fee or binary goal enters the costing grades.
