# Pooled search still survives

Self-generated program preflight, freeze 74911bb. One prior and 64 practice
cases. Different orders selected different circuits in 59 of 64 cases.
Fresh sixteen and thirty-two pooled searches scored 89.73 and 89.50
percent versus 90.99 for the staged search at equal simulated ticks.
The latter used more CPU and more proposals. Giving cold the same 2,560
proposals scored 91.38 and 92.51. This vetoes opening a source panel.
There is no gate claim, no acquisition result and no inference about
equal all-in cost. Refitting the sign alone changed no aggregate scores.

See stats.txt for all arms and duration.txt for total screen time.
Training time and practice with both proposed priors are in prior.json.
verify.py independently interprets each final program and target at both
sign fits. replay.py checks every staged winner and proposal count by
chronological reconstruction. Only final winners needed for grading and
the per-phase incumbents are stored. The archive includes all cases,
the proposal and duplicate counts and their generation seeds, without
individual rejected graph bytes.

Before any source study challenge the apparent tick advantage by giving
both solvers an exact early rejection test. Either sign must accumulate at
least the error already incurred on any subset. If neither can place the
candidate in the retained population, no other simulation is necessary.
Measure this on every competing procedure. A head start from charging
a rival for predictions that cannot affect its decision is spurious.
