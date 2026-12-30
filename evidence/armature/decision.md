# Coupled drives • exact observable motion

**D09 held. Retire this source for superiority.** The conventional
[inverse](arm_join.md) reaches the upper bound on all registered
development cases, including passive commissioning. No learned
intervention or service trial here. Keep this as an exact reference
and a regression for losing useful programs during forward search.

[Plan](plan.md) · [Screen](screen.md) · [All results](report.json) ·
[Independent algebra](review/arm_check.md) · [Deployment](review/grade_review.md)

## What the tapes determine

The first six motor sweeps constrain each pair of projected tail
vectors. Individual sweeps leave between one and six compatible
projected geometries. After two mixed forward motions one geometry
remains in each block, but all 21 play patterns still fit. A reversal
can expose a new state. In play group 0, fixed requests 9 and 12 end
with all motor counts zero. The initial graph emits the same point.
The measured points differ by nine units on one axis. No camera
translation can fit both within one unit. On the actual draws the
fixed and active buyers both isolate one pattern by request 10,
the passive buyer by 12. In a separate post hoc challenge, a single
six-pulse motion chosen from 120 triples of reversals separates the
entire pattern bank in each block.

The verifier reconstructed a sufficient condition for equal responses
on every pulse sequence. All selected algebraic programs satisfy it.
None of the 16 changed selections recovers the original offset list.
From 23,760 to 254,016 physical realizations per selected projected
law yield those same motions. This is a functional recovery result.

## Exact counts

Usable endpoints per 1,024 goals in eight blocks for each buyer.
Pairs give the 16-purchase decision and a fresh 32-purchase decision.
The separate 32-purchase frozen fit always equals the first value.
The table includes approximation failures. The reference and both
algebraic arms achieve exact **complete trajectories** on all goals.
Keep and recode controls are exact under every method.

| Change and buyer | Old | Library | Random beam | Projection beam | Inverse |
|---|---:|---:|---:|---:|---:|
| Coupled, fixed | 1 | 2 / 3 | 5 / 13 | 149 / 281 | 1024 / 1024 |
| Coupled, passive | 1 | 2 / 4 | 5 / 10 | 25 / 159 | 1024 / 1024 |
| Coupled, feedback | 1 | 2 / 2 | 6 / 12 | 27 / 166 | 1024 / 1024 |
| Play, fixed | 0 | 2 / 3 | 5 / 11 | 146 / 272 | 1024 / 1024 |
| Play, passive | 0 | 2 / 3 | 10 / 12 | 20 / 149 | 1024 / 1024 |
| Play, feedback | 0 | 2 / 2 | 11 / 8 | 13 / 277 | 1024 / 1024 |

The residual beam drops the generating sequence of axes, bindings and
play bits on 85 of 96 searches, 44 on the first extension alone.
This diagnostic counts a particular generating path. Other equivalent
programs could exist. The beam projects onto integer component bounds
and can violate additional host constraints. Six selections have a
zero link and six require excessive translation. All are deployable
approximations. Neither rarity nor equality of population risk follows
from this sample. For example, the simultaneous 95% interval on an
observed zero gap spans ±70.67 points for 228 contrasts. There is
zero observed room for positive superiority on this panel.

## Accounting and verification

There were 3,072 resets, 18,432 commands and 21,504 XYZ readings.
All 1,824 cold fits used reloaded D01 graphs. The judge shared only
identical program execution within a device, executing 285 distinct
case-program pairs in 474,240 steps. Total CPU was 78.80 s including
35.45 s of judging. The largest graph was 3,016 bytes. Peak process
RSS was 52,260 KiB. No join cap was reached. The maximum used 1,308
mixed join operations. This is a screening test with measured work,
without matched computation, independent confirmation, external
sign-off or a retention claim.

The emitter author independently tested the algebra, projected support,
commitments and trajectories. The host author reconstructed the program
bytes, matrix execution, integer search leaves, readouts and grades.
Neither certifies wall timing or every discarded continuous projection.
From evidence with one BLAS thread, Python 3.12.14 and NumPy 2.5.4 run

```sh
set -e -o pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c armature/pilot.sha256
python -m armature.report | cmp - armature/report.json
python -m armature.arm_fixtures | cmp - armature/arm_fixtures.json
python -m unittest armature.test_host armature.test_compile armature.test_projection armature.test_arm_join armature.review.test_grade_review
python armature/review/arm_check.py | cmp - armature/review/arm_check.json
python armature/review/grade_review.py | cmp - armature/review/grade_review.json
```

In a separate copy without pilot archives or cached units, regenerate
with `python -m armature.experiment 0 1 2 3 4 5 6 7` followed by
`python -m armature.experiment archive`. The checkpoint is one case.
CPU, elapsed and peak measurements vary. The next test concerns
ordered corrections of overlapping signals behind a clipped sensor.
