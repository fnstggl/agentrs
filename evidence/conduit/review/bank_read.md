# Readback of conditional generation and ranking

Run in the evidence root using the project Python environment.

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest conduit.review.test_bank_read
python -B -m conduit.review.bank_read
```

The reader needs the Uniform and Design purchases, conditional offers and grades, Design fit and grade archives, both practice archives and the corresponding 1,000-example checkpoints under `work/.cache/conduit/{practice,deletion}/<group>/1000.json`. Supply another checkpoint parent with `--store DIRECTORY`. All measurements below use the existing archives.

## Checks and assumptions

The reader regenerates the 80 tapes' responses, recomputes the first-tick timing decision and single fallback and checks all 480 bank seals. It uses the earlier independent rectangle filter with all reset ticks for timing. It reconstructs the ordered disjoint certificates, unresolved alternatives and filter work on the paid prefix. For each finalist it enumerates all 96 possible five-contact routes, verifies every certificate and at least one unresolved anchor whenever required, and computes loss using 64-way packed frame propagation. Requiring the correct mode and exact equality of these sets of minimal positive terms checks all-input equivalence. Each undelayed mask or previous/current pair can be realized directly. Silence fixes display orientation. Target routes and fresh labels are used only by the evaluator.

Checkpoint digests are linked to their training reports. Using the independent practice features and forward pass, the checker rebuilds the 60 single scores, all 1,770 unordered pair scores, controls, standardized weights, the sums over 12 internal junctions, full ranking hashes and selected high-score departures. Among minimum-loss offers the first maximizer wins. This covers all 992 affinity rankings including block replay and 128 first-minimum decisions on structural inputs.

The native mutation search was not rerun. The archived offers and post-search center indices are inputs. On 91 of 192 structural banks the exact functions of all minimizers agree, forcing the earliest one under the center objective. For the remaining 101 the 1,024 synthetic frames depend on unrecorded post-search random state. Center checks there cover minimum loss, exact-tie precedence, comparison counts and deployment. All 80 Design long-center releases match the original route solver byte for byte including matching search counters and 120 endpoint grades.

The checker reuses the earlier independent pilot reader, the common D01 batch interpreter and scalar spot checks. It verifies all 3,520 releases and 5,440 endpoint grades with per-case reuse of identical bytes. Targeted cuts change the route family. Sham exchanges two arrivals to the same track, preserving it. Work, sizes, parent links, replay, restoration, head refits, masks, predictions, collision floors, fee sums and eligibility match. Recorded search evaluations satisfy stopping bounds and counter identities. Telemetry and acceptance histories remain supplied. Summed release CPU includes charged reuse of generation and loading. Do not add it to bank CPU as elapsed time. The reader cannot certify historical process isolation.

## What changes on the same tape?

Each entry pools eight groups of 4,096 fresh readings. Exact coverage counts groups containing at least one behaviorally exact finalist. Scores use the paid prefix head. The best minimum is an evaluator-only upper envelope among minimum-loss proposals.

| Design | Bank | Exact coverage | Survival | Center | Best minimum |
|---|---|---:|---:|---:|---:|
| Through 16 | Block | 0 | 71.38% | 71.00% | 73.57% |
| Staged 16 | Block | 0 | 68.37% | 68.42% | 71.48% |
| Through 32 fresh | Free | 0 | 76.59% | 76.62% | 76.84% |
| Through 32 fresh | Block | 7 | 97.36% | 99.43% | 99.43% |
| Through 32 fresh | Long | 8 | 97.13% | 96.74% | 100% |
| Staged 32 fresh | Free | 0 | 73.82% | 74.08% | 74.27% |
| Staged 32 fresh | Block | 6 | 97.61% | 97.61% | 97.61% |
| Staged 32 fresh | Long | 8 | 99.33% | 98.97% | 100% |

At 16 all Design block fits have zero paid errors. No structural bank at 16 has an exact finalist. Uniform has none at either horizon. At fresh 32 the Design block restriction reduces total best paid errors from 214 to 0 on Through and 145 to 5 on Staged. It improves both selectors in every group. Every frozen 16 graph retains its original head at 32. Among all 37,088 structural finalists, perfect fresh masks always correspond to exact route sets. Survival versus center on the Design block bank at 32 changes five selected indices, changes only one function, ties 15 cases and loses 678 readings on one Through case. On long banks both selectors pick exact functions for six Through and seven Staged groups. The aggregate survival advantage comes from three score differences of +161, −34 and +118 readings. These are paired results on eight groups. The large gain depends on the schedule, supply of joint proposals and fresh rebuilding. This screen gives little evidence of a consistent learned ranking advantage.

In the receipt, `initial` and `frozen` use the same 16-order graph with 16 and 32 calibration orders. `fresh` rebuilds at 32. Hits are summed per cell, the vectors follow ascending group order, and the bank summaries sum each per-group statistic, including per-group mean hits. The hindsight envelopes have no role in proposal generation.
