# REHAB-C-VERIFY — claim 7: C0 gate — "MechLearner reports 11-77 version switches even on stationary tasks"

Inputs: REHAB-C raw C0 cells `results/cam_rehab/C/CAM-REHAB-C0/<task>/seed{0,1,2}/result.json` (all DONE), re-read with
`code/REHAB-C-VERIFY/c0_reread.py` (output `results/cam_rehab/VERIFY-C/c0_reread.json`); fresh-seed rerun of the builder
instrument `rehab_c.mechgate.measure` (builder code, read-only) with `code/REHAB-C-VERIFY/c0_fresh.py` on families 40-44
(never used by C0), output `results/cam_rehab/VERIFY-C/c0_fresh.json`, CPU 98, ~10 s per stream.

## Verdict: REPRODUCED-WITH-NARROWER-SCOPE

REHAB-C's raw C0 output reproduces exactly (switches / spawns per seed, from result.json `counts`) [EMP-ours re-read]:

| task (truth) | seed 0 | seed 1 | seed 2 | registered PASS |
|---|---|---|---|---|
| markov (stationary) | 11 / 2 | 27 / 1 | 0 / 0 | False (recurring 1/3) |
| delayed (stationary) | 14 / 3 | 23 / 0 | 0 / 1 | **True** (recurring 2/3) |
| silent_rare (stationary dynamics) | 41 / 3 | 32 / 4 | 31 / 4 | True |
| recurring (3 regime switches) | 41 / 4 | 33 / 3 | 2 / 2 | True |
| labworld (1 change) | 29 / 5 | 77 / 5 | 51 / 10 | True |

Narrowing 1 (wording): "11-77 switches even on stationary tasks" mixes tasks — on the stationary tasks the range is
0-41 (2 of 9 stationary streams have 0 switches); 77 is a LabWorld stream (one true change).

Narrowing 2 (generality) [EMP-ours, c0_fresh.json]: on 5 fresh families per task, the same instrument and rule give

| task | switches per seed (families 40-44) | flagged "recurring" | registered rule outcome |
|---|---|---|---|
| markov | 0, 4, 0, 4, 2 | 0/5 | FAIL |
| delayed | 0, 0, 0, 0, 0 | 0/5 | FAIL |
| recurring | 0, 6, 0, 20, 8 | 3/5 | PASS |

So the false-recurrence rate is family-dependent: on REHAB-C's three dev families it is high (stationary tasks flagged
in 5/9 streams incl. silent_rare), on five fresh families it is 0/10 for markov + delayed, while true recurrence is
missed in 2/5 recurring streams. "The statistic is not specific" is supported on the dev families only; on fresh
families it is specific but insensitive. Consequence for claim 1: the registered C0 rule would have FAILED delayed on
fresh families, i.e. REHAB-C ran the mech arms on delayed because of false recurrences in 2 of 3 dev streams (the mech
results on delayed are still valid measurements; the gate just did not do what it was meant to do).

Scope: 3 dev + 5 fresh streams per task, uniform behaviour policy (as registered); silent_rare and labworld not rerun.
