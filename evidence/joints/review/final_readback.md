# Independent late and service checks

Run from the evidence root with the [assembly readers](joint_check.md) and [acquisition reader](seek_readback.md) on the same Python and NumPy runtime.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest joints.review.test_final
python -B -m joints.review.late_exposure
python -B -m joints.review.late_check
python -B -m joints.review.service_check
```

The three readers print their corresponding JSON receipts. They used about 26 single-thread CPU seconds here. No new orders or training were run. The checks use the saved practice distributions. They rebuild decisions from integer likelihood numerators, conditional probability bins and clean design matrices on the 2,048 integration words. For checking state commitments a separate pass follows the recorded floating-point order. Every exported program is parsed and executed in the independent D01 reader. The head uses rational arithmetic followed by final rounding. For Challenge the check verifies the prior posterior, selected and in-prior encodings, traces, calibrations, recorded work identities, risk ordering and application. It does not rerun the full native search.

## Late probes

Any path with one root clamp extends one edge at a time. Every allowed Mesh and Stop mask admits at least one destination for each source bit. Therefore both changed devices give the same clean path replies. In a conflict, the same joint twice to a shared destination forces the two sources to agree under Mesh. Under Stop at most one of the two differently clamped sources can impose a veto, so an acceptable destination remains.

Replaying the schedule and common uniforms gives the first clean split at order 25 in every pair. The first observed split occurs there in five groups, at 27 in one, and at 32 in two. All eight neutral pairs remain indistinguishable. Each branch pair charges 24 shared orders and two eight-order endings, for 229 actions and 399 fields per installation. All 1,600 readings match. The tape SHA names the actual path. The exposure receipt additionally commits to both paths, and application checks both branch prefixes separately. No goal replacement was necessary.

Across all 40 cases the reader compares each updated state to a fresh integer-count calculation, checks the recorded hashes and branch prefixes, and validates all 440 selections and 480 applications. Frozen reuses the original fit. Suppress selects at 24 and refits the head on all 32 readings. The repeat and old-evidence head inputs use the same substituted records as their structural choices. Replaying after restoring the eight flipped replies reproduces the exact states, graph, calibrated head and forecasts. The flip changes the state in every case and graph bytes in 38. It is an intervention on a copy.

For both changed laws the early program already removes the wrong set of assignments in the third purchased word. This difference in internal viability need not alter its clean terminal bit. The late receipt records the first internal and terminal discrepancies separately. In the table, each entry is mean Q over the eight paired groups.

| Law | Frozen | Revise | Neutral | Repeat | Old | Pooled | Challenge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mesh | .73008 | .92170 | .66287 | .65829 | .66062 | .91929 | .92543 |
| Stop | .90701 | .87271 | .90051 | .89924 | .89938 | .90199 | .89855 |

Reopening improves all eight Mesh scores relative to frozen. For Stop it reduces two scores and ties the other six. Rebuild reproduces Revise throughout. The 660 ordered comparisons across laws and methods each span [−1,1] after simultaneous adjustment. The diagnostic provides no broad late-improvement result.

## Operational comparison

For each purchased Seeker prefix the reader independently recovers the optimal nominated graph, then checks the retained payload and response framing. The cache stores one byte per candidate plus the key length for each distinct word. Live retains 309,168 bytes of joint posterior in addition to the count vectors, prior and serialized history. The largest declared Live payload is 344,049 bytes. The shared numerical tables occupy 42,248,430 bytes. These payloads exclude Python object and transient execution overhead. Process high-water marks are reported separately.

All 1,000 requested answers and 256,000 held bit positions agree. No program, head or bit disagreements or deadline misses occurred. Mean Q at 4, 8, 16 and 32 is .938283, .952450, .977055 and .990429. Every service uses the same purchases. The table charges one 0.117347-second setup to each 40-installation workload. The practice, training, buyer setup and acquisition total of 9.931943 seconds and independent grade clocks are itemized separately in the receipt.

| Schedule | Live | Reset | Counts | Cache | Batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four requests | 2.804401 | 2.562051 | 2.124530 | 2.109927 | 2.357280 |
| Final only | .887136 | .863864 | .652393 | .662448 | .678740 |

The required 10% Live advantage fails on both recorded workloads. The reader verifies logged method rotations, order of schedules, deadlines, clocks, limits and arithmetic. It cannot authenticate physical clock readings, runtime isolation or future hardware speed. Individual service clocks cover complete schedules. The 180 simultaneous comparisons use eight group means across the five laws, all ordered pairs and the five quality deadlines, plus both raw CPU and 10% margin checks per schedule. The paired case-time calculations exclude shared setup and clip individual CPU to the 10-second limit, which no run reached. All bounds span the full allowed ranges. This calculation is a conservative check of recorded hardware results.
