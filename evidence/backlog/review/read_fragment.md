# Three-byte transfer readback

The intact fragments raised mean dynamic quality from .898110 to .900695. The .02 harm threshold was exceeded in 11 of 80 paired comparisons against empty, including five Hold and six Undo. The five schedules share each recipient. Averaging over schedules first, one of eight Hold groups lost .02284 and one of eight Undo groups lost .02771. The combined dynamic mean in group 964202 lost .02242. Across both dynamic laws, 29 individual comparisons improved, 24 worsened and 27 tied. All 120 control decisions bypassed the queue and stayed unchanged. These are descriptive paired differences on eight groups.

The deliberately altered routing lost .00777 on dynamic recipients. The other-law donors lost .01222. The privileged routing gained .02230. Only 23 of the 80 dynamic intact packets carried the true wiring. Across all 200 pairings, 90 donors emitted the absence marker and nine misleading packets equaled the intact one. Each deletion reproduced the empty decision and each restoration recovered the exact program and forecasts.

## Computation and scope

The reader regenerates 40 recipients in groups 964200 through 964207. It rotates the twelve nuisance labels by five, reconstructs reversed orientation, replays fresh Cover observations, verifies 640 order commitments, 8,960 moves and 7,680 responses, and regenerates 256 fresh 24-step words per recipient. No additional requests enter a fit.

The source is the saved live donor at 16. The reader reconstructs its bytes from its specification and retains three denial sources or three FF bytes. The recipient calculation takes only its new observations and that packet. It rebuilds the 18 offers and conditional gains with the earlier independent mixture reader. Integer products and rational ratios check each evidence score and the suggested route's factor of 17. This checks the specified one-site approximation on mixed requests, without assuming that it integrates joint uncertainty exactly.

The 1,400 releases matched independently assembled D01 bytes. An interpreter for the two release forms uses deferred writes and checks its outputs against a separate recurrence. Calibration compares integer likelihood products, choosing positive on ties. The checks include all error bytes, tail losses, exact hits, sign floors, conditional median losses and eligibility across 8,601,600 goal steps. Identical bytes on the same recipient share execution, leaving 106 distinct evaluations. Harm counts use integer differences in loss units.

All recorded caps passed. The receipt separates the original donor arm's fit charge, recipient acquisition, encoding, fitting, calibration and execution. The encoding meter times packet creation inside the same process. Delivery has no distinct transport measurement. The donor arm meter excludes upstream training and purchase costs. This check establishes reproducibility from the stripped inputs. It does not authenticate timers, enforce process isolation or repeat donor training.

## Reproduction

Run from the evidence root in the original numerical environment. The readback used about 2.5 CPU seconds on one thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC backlog/review/read_mixture.cpp -o /tmp/mixture_numeric.so
python -B -m unittest backlog.review.test_read_fragment
python -B -m backlog.review.read_fragment /tmp/mixture_numeric.so | cmp - backlog/review/read_fragment.json
```
