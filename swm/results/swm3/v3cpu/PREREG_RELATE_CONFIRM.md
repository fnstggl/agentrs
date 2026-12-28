# relate-confirm: what is expected, written before anything of it is computed (2026-12-28 16:05 UTC)

Fresh problems (salt 2102, 192 a kind, no overlap with relate-dev by hash of the rows), the same sixteen trainings (hashes in the plan), the same reader. Development gave the numbers in brackets (V54). Every line is judged by its 95% interval over problems, clustered by source, trainings as crossed units.

| Claim | Holds if |
|---|---|
| R1 The learner leads the best conventional learner at 32 rows (.034, .056, .035) | lower bound above 0 in tables, mechanisms and new mechanisms |
| R2 In mechanisms its lead grows from 8 to 32 rows (+.041) | lower bound above 0 in `mech`; `newmech` (+.023) reported |
| R3 On tables its lead shrinks: positive learning, declining relative performance (-.060) | upper bound below 0; if so it is reported as such |
| R4 Revision by own failures is worth it: descent over no revision at 32 rows (mech .047, newmech .055) | mean at least .01 and lower bound above 0 in `mech` and `newmech`; tables reported |
| R5 The trained rule is worth no more than ordinary descent (.003, .006, .011) | mean below .01 in all three. If instead a lower bound is above 0 and the mean at least .01, V54's decision to drop it is withdrawn |
| R6 Messages about failures after row 8 matter: a donor's cost (learned .094, .115, .035) | lower bound above 0 in all three |

Nothing else of this campaign is a confirmed claim. What fails is reported next to what holds.

## Amendment, 2026-12-28 16:33 UTC, still before anything of relate-confirm is computed

Reason: the independent results verifier of V54. It makes the test harder, not easier.

1. **Both intervals must hold.** Every claim R1 to R6 needs the bound it names in the registered bootstrap *and* in Student's t with sources and trainings as crossed random effects (`read.py: strict`). With one only it is INCONCLUSIVE.
2. **A stronger rival:** a Gaussian process with one scale per input fitted to the problem, half and half with the mixture (`panel.py: opponents`, jobs `*.scaled`). R1 is judged against the *stronger* of the two rivals in each kind. Expected: smaller leads than in development.
3. **R3** is also given against the fixed network, because the mixture is overconfident at 8 rows on tables.
4. **R5 replaced.** It passed on a mean alone. Now: R5a with a carried state the trained rule over descent at 32 rows has its upper t bound below .015 in at least two of three kinds; R5b from a fresh start (`restart32 long`, `restart128`) the trained rule is ahead in mechanisms, lower bounds above zero.
5. Numbers in brackets in the table above weigh sources alike except those of R4, which weighed problems alike (sources alike: .008 / .056 / .052).
