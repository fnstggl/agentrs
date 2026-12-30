# D09 • seven adaptive histories remain ambiguous

**Do not use these pilot histories for promotion.** A fresh physical
fit solved every dose case after 32 adaptive measurements. Even for
recovery, conditioning on the same early replies leaves a deficit
against a feasible late decision. Keep the comparison fixed. A new
memory can help relative to a static counter. It cannot supply the
missing observations.

[Protocol](plan.md) · [Screen](screen.md) · [All measurements](report.json)
· [Buyer replay](review/inspection.md) · [Deployment and enumeration](review/grade.md)
· [Conditional bounds and assumptions](conditional.md)

## Why this is a limit on the early information

Every changed pair has identical answers on the first eight words,
including the blank calibration. Repeating an occupied site for the
entire request gives 32 under dose and one under recovery. A static
hit counter cannot distinguish adjacent from separated occurrences
of the same two pulses. A stateful counter can. Once the material is
known, observing isolated hits alone still leaves this question open.

For the active tapes, all 16 bounded searches at 16 finished exactly.
Counts of compatible behaviors, in group order, were

| Sensor | At 16 | At 32 |
|---|---|---|
| Dose | 9, 1, 25, 1, 1, 1, 1, 2 | 1, 1, 1, 1, 1, 1, 1, 1 |
| Recovery | 20, 1, 7, 1, 1, 1, 3, 32 | 4, 1, 1, 1, 1, 1, 1, 1 |

All 16 changed prefixes imply a unique sensor mode. Seven retain
ambiguity about *where the material lies*. Two independent checks of
the active calculation agreed. A separate 72-mask traversal reproduced
the complete supports. Weighting the compatible maps by the number
of ordered clipped walk proposals yields an exact conditional prior.

On the 16 distinct active prefixes, under that prior, unrestricted
expected exact prediction at freeze averages **at most 90.204226%**.
The static polarity is known. A legal physical program selected with
all replies can reach **at least 99.146349%** in conditional expectation.
The calculation integrates every possible later answer vector to the
fixed schedule, then all uniform 48-pulse words. It does not condition
on the actual later answers. It assumes independent draws under the
declared prior, excluding access to simulation seeds or the other
recipient. The bound concerns these histories, this buyer and this
outcome. It imposes no universal limit on different acquisition
policies and does not predict the realized test counts.

## Exact readings on uniform 48-pulse tests

Each entry is a count out of 4,096 per sensor and buyer, shown as
the 16 lock and the fresh 32 fit. Fitting the head at 32 on the
actual lock gives the first count in every cell. Protected old and
recoded controls are perfect. The original rule got 128 on dose
and 468 on recovery. The constraint column retains censored results,
including zero scores on the three searches without a witness.

| Law | Buyer | Library | Random | Local | Particle | Constraint | Soft |
|---|---|---:|---:|---:|---:|---:|---:|
| Dose | Passive |91 / 85|692 / 693|1127 / 1183|2430 / 3987|2369 / 3987|852 / 1857|
| Dose | Coded |66 / 68|555 / 634|659 / 1065|1464 / 3887|1155 / 3887|852 / 1638|
| Dose | Active |73 / 87|577 / 633|781 / 2230|3428 / 4096|3308 / 4096|976 / 2203|
| Recovery | Passive |497 / 499|994 / 1047|1140 / 1503|2510 / 3543|970 / 2655|1230 / 2164|
| Recovery | Coded |402 / 430|964 / 1125|1086 / 2068|2007 / 3643|1747 / 3588|1324 / 2415|
| Recovery | Active |458 / 489|1004 / 1061|1727 / 2172|3214 / 3952|3588 / 3988|1447 / 2564|

The traditional [particle search](pooled.md) retained a compatible
map on all 192 fits. Across 48 changed paths it missed the true
behavior in the retained bank 16 times at the lock. In another 20
it retained that behavior but the empirical posterior preferred a
different one. At 32 these counts are zero and 14. All active cases
get the original mode but a different compatible material can change
the count. The [soft model](soft.md) has 44 paid misses across the
192 unconstrained fits. The fast particle buyer assigned probability
zero to two of 256 actual answers. Count schedule limits separately
from proof of exhaustive search.

The [constraint fit](exact.md) completed on 121 of 192 transcripts.
An independent traversal checked 313 complete branches and 3,351
witnesses. A higher-budget [stress run](review/stress.json) could
settle six more limited branches, including a previously empty
recovery search at 32 on passive group 7 with six viable materials.
Keep the initial failure. Within the original experiment two
reviewers replayed all 768 inquiry decisions, 192 particle rankings,
and 3,072 grade appearances including frozen repetitions and failures.
The inquiry replay shares the native sampler. Neither the timings
nor historical process isolation have independent certification.

## Cost and next decision

There were 3,072 resets and 98,304 pulse commands. Acquisition with
physical, library, random and local fits used 179.93 CPU seconds.
Additional constraint fits used 45.38, soft fields 39.43 and scoring
53.76, including both fresh processes and checks. Peak 68,352 KiB
for an individual parent process. Raw records retain partial results.
Use eight independent groups. The 228 simultaneous descriptive
contrasts leave even a constant observed tie spanning ±70.67 points.
No inference of population superiority. The next [experience
intervention](induction.md) tests compression of temporal distinctions.
A separate question is whether earlier experiments can reduce the
deficit. D09 remains open.

Run from evidence with one thread, Python 3.12, NumPy, g++ and
libz3.so.4. The conditional reader assumes assertions enabled.

```sh
sha256sum -c strata/pilot.sha256
python -m strata.report | cmp - strata/report.json
python -m strata.active_bound | cmp - strata/active_bound.json
python -m strata.conditional | cmp - strata/conditional.json
python -m strata.bound_check
python -B strata/review/grade.py | cmp - strata/review/grade.json
python -B -m strata.review.inspection | cmp - strata/review/inspection.json
```

For a new timed run use an isolated copy with empty scratch and
without existing archives. Successful completed checkpoints resume
at the next unrecorded path or case. The native compiler and static
tool preparation are separate from the reported process times.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p strata/.cache
export STRATA_POOL_LIB="$PWD/strata/.cache/strip.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared strata/pooled.cpp -o "$STRATA_POOL_LIB"
python -m strata.acquire 0 1 2 3 4 5 6 7
python -m strata.checkpoint soft 0 1 2 3 4 5 6 7
python -m strata.checkpoint exact 0 1 2 3 4 5 6 7
python -m strata.pilot 0 1 2 3 4 5 6 7
python -m strata.pilot archive
```
