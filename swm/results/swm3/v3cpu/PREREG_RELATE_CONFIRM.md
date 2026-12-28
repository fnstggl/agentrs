# relate-confirm: what is expected, written before anything of it is computed (2026-12-28 16:10 UTC)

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
