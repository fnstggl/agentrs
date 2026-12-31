# Conditional practice readback

Run from the evidence root with the project Python and NumPy environment.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest conduit.review.test_strip_read
python -B -m conduit.review.strip_read
```

Inputs are `conduit/{practice,deletion}.json.gz` and all 80 local checkpoints under `work/.cache/conduit/deletion/<g>/<n>.json`. Use `--checkpoints DIRECTORY` to specify another checkpoint root. Missing checkpoints fail the check. The JSON on standard output reproduces `strip_read.json` from those files.

## Replay

The reader uses the earlier independent `practice_read` for the installations, support, offer draws, original parity payoffs, features, forward model and manual Adam steps. It derives 24 or 48 distinct route conjunctions by walking three starting tracks through all binary choices at three or four layers. A reply requires at least one complete conjunction in the previous and current masks, then applies display coding. This checks all support replies and both ticks of every deletion attempt, including the first ticks affected by the preceding pair.

Each device starts four copies of the all-open pair, followed by a separately shuffled deletion sequence per copy. Only the second tick of each pair determines acceptance after normalization by paid silence. A failed deletion remains necessary after any further thinning by monotonicity. Each of 32,000 final witnesses equals one complete route and fails on removing any remaining contact. Counting distinct outcomes within each four gives 30,569. All repeats enter training.

Across eight histories, 3,860 devices needed 37 orders and 4,140 needed 49. The 345,680 extra orders cost 8,987,680 moves, 82,963,200 posted bits and 2,765,440 reply bits. The 128,000 support orders were reused. Of 1,350,720 attempted deletions, 1,238,160 persisted. Bias targets are zero, single targets are six times survival frequency and pair targets are 36 times joint frequency across the four witnesses. Among 512,000 pair draws, 9,355 have positive labels. All positive labels are compatible with a common path.

All 400 blocks matched, including 857,680 pre-credit forecast values, 2,400 updates across original, rotated and rehearsal targets, 80 checkpoint chains with weights and optimizer moments, and the first 100 examples of rehearsal memory in each history. Another 800 earlier updates reproduce the comparison forecasts. Timing fields are historical reports checked for finite nonnegative entries. Hash and numerical agreement cannot certify execution order or isolation of the original processes.

## How much joint signal is visible?

This exploratory comparison uses examples 101 through 1,000 of each history. It keeps the first occurrence of each unordered pair within a device for analysis, yielding 443,656 pairs on 7,200 devices. The timed subset keeps the 108,059 pairs in which both contacts have the correct previous or current role for their layer. Hidden route information is used only to stratify and interpret these results. Both columns use the same measured four-witness survival frequencies.

Correlation pools within-device centered pair values. Top survival averages the observed frequency at the highest-scoring pair, averaging ties then weighting devices equally. Earlier paid parity includes additional observations from the previous study. It is a diagnostic with more evidence. The prior forecast uses the earlier model before the corresponding payoff. Group arrays in the receipt follow survival, product, prior forecast, paid parity and shift order.

| Score | Correlation, all | Correlation, timed | Top survival, all | Top survival, timed |
|---|---:|---:|---:|---:|
| Joint survival | .139 | .026 | 2.354% | 2.632% |
| Rehearsal | .138 | .024 | 2.177% | 2.497% |
| Product of single forecasts | .114 | −.005 | 1.611% | 1.951% |
| Rotated targets | −.002 | .002 | .597% | 2.076% |
| Prior signed forecast | −.074 | .070 | .188% | 3.278% |
| Support parity | .018 | .056 | .902% | 3.205% |
| Earlier paid parity | .049 | .129 | .985% | 4.038% |

Across all pairs, measured survival averaged .506%, rising to 2.085% after conditioning on timing. Correlation between joint survival forecasts and actual path compatibility fell from .314 to −.008 in the timed subset. The prior signed forecast achieved .228 there. The new forecasts discriminate well enough to enrich the unfiltered choices, but much of the association is consistent with identifying timing. Sparse labels, four random witnesses, shared devices and ongoing updates limit interpretation. These are descriptive associations on practice histories. They establish neither a causal benefit nor generalization to larger devices.
