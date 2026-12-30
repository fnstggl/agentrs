# D09. A reusable part helps early. Restart matches.

[Registration](relay_plan.md) at 357b737 before the 32 histories. [Scores](relay_result.json) from all 576 devices. [Reader](lab/relay_verify.py) and [replays](relay_replays.txt). No change to G2. Hold E–H.

## Mechanism

A bit is useful when it groups observations into classes with the same consequences. During practice [cofactor](lab/relay.py) groups settings that agree under every other input. On a new device [colorings](lab/relay_grow.py) works backward. When two settings produce opposite outcomes at the same outside input, they must fall into different classes. Connect them, test whether the resulting graph admits two colors and complete the unobserved cells. Generate executable circuits from the resulting hidden variables. Purchase real replies using disagreement, discard incompatible circuits, freeze one and learn the two terminal labels again. The only learned item passed to a recipient is an inner truth mask canonicalized over permutation and complement. The designer supplied the factorization, three-input operations, hypothesis search, disagreement rule and paired recipient.

The original pilot lost support. In the registered experiment 95/96 devices with a redrawn inner part are exactly correct on all 256 contexts. In that family the buyer without internal synthesis scores .7825 on average over all contexts at 16. Severing the forecast channel scores .8666. The frozen-forecast buyer achieves .9891, with 7.17 active purchases versus 3.01. All arms pay for unused slots as passive data. This is not a comparison to a trained blind policy.

## What transferred

At eight traces (40 labeled commands) the fixed downstream test over inputs unseen so far scores .8810 with the donor, .8217 removed, .8217 swapped and .8133 with exhaustive search. Paired 95% intervals in percentage points are +3.57 to +8.46 over removal, +3.67 to +8.35 over swapping and +4.04 to +9.48 over exhaustive search. Even with empty-support fallback for all, the donor changes which of several consistent programs is preferred. In the descriptive 32 equal-wiring-count pairs the means are .8569 acquired versus .8013 swapped. In 80/96 cases the hidden rule was outside the prior. A new rule was admitted 79 times, correctly recovered and reused in 78. At 16 and 32, under identical recipient data with exhaustive fallback, the acquisition advantage over removal falls to +1.21 and +0.12 points. The 32-trace interval touches zero. These are reselected cold comparisons, not the frozen live endpoint.

## Why G2 failed

| Unseen accuracy, 96 per row | Live 16 and 32 | Fixed library 16 / 32 | Restart 16 / 32 | Severed 16 |
|---|---:|---:|---:|---:|
| One prior part | 1.000 | .897 / .915 | 1 / 1 | .760 |
| Two prior parts | 1.000 | .887 / .903 | 1 / 1 | .758 |
| Redrawn interior | .999 | .816 / .849 | .999 / 1 | .800 |
| Rebound donor | .994 | .925 / .938 | .991 / .991 | .769 |
| Keep and relabel, each | 1 | 1 / 1 | 1 / 1 | 1 |

At the precise stopping transcript, restarting from the same prior reconstructed the same behavior **576/576**. Incremental intersection and batch intersection of deterministic constraints commute. Random selection among survivors was already perfect on three structural groups. Three imperfect deployments remain. At history 600 serial 1 a wrong donor led to premature agreement, later passive evidence rejected the remaining option. At history 617 serial 1 a spurious old factor outranked the correct novel one. This left its recipient without any consistent circuit. The unrestricted solver recovered it. The graph cannot change at 32. No recovery from the extra readout fit.

All trials used 448.45 CPU seconds including generation and internal comparison arms, excluding design and separate validation. Live acquisition including search took 28.50 CPU seconds and cold reconstruction at stop took 15.10 excluding purchases. These are different workloads. No matched total compute win. [Exhaustive comparison](lab/relay_library.cpp) enumerates 6,714,456 disjoint wirings before output completions, limited to essential ternary children. The fixed library rebinds learned masks and flips input polarity. Neither is universally optimal. No independent scientific replication.

Retire this saturated test for restart superiority. Keep the content test. Next challenge the assumption of a supplied donor link and move the part into recurrent control with only terminal feedback, within D.

```sh
# Build the reference library as in relay_plan.md, then from evidence/
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.relay_unpack /tmp/relay_saved
python -m lab.relay_report /tmp/relay_saved | cmp - relay_result.json
seq 600 631 | xargs -P 7 -n 1 sh -c 'python -m lab.relay_report /tmp/relay_saved "$0" --replay' | sort -n | cmp - relay_replays.txt
```
