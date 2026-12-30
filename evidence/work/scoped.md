# Retire the document screen

Development only, started under the original D09 protocol. See
[the separate verification](review/doc_review.md), [pilot](screen.md),
[revisions](revision.md), [protocol](protocol.md) and [all rows](panel.jsonl).
The temporal binding and stack operations are supplied. Expanding the search
to include multiple reads lets the synthesizer produce a previously absent
computation. Eight-slot permanent pruning loses 96 of 896 decisions relative
to the strongest solver. The larger retained state includes **all**
consistent classes in addition to the eight selected proposals. Recovering
an alternative from that set is not learned invention.

| Correct of 896 across changes | After initial 8 | +1 | +2 | +4 | Fixed at 16 | Same structure at 32 |
|---|---:|---:|---:|---:|---:|---:|
| Information |644|784|840|832|896|896|
| Fixed planner |644|776|840|864|896|896|
| Untrained |586|610|642|694|736|736|
| 100 practice |640|700|752|820|884|884|
| 1,000 |636|764|792|844|896|896|
| 10,000 |644|800|836|880|896|896|
| No recurrence at 1,000 |644|760|792|844|896|896|
| Shuffled credit at 1,000 |674|732|792|848|880|880|

At 1,000 the observed differences from full pooled synthesis and identical
replay are both zero at both budgets. The library difference in points is
10.71 [1.79,21.43] then 12.50 [1.79,26.79]. The register cut costs 16.85
[11.94,21.99] at both. These intervals are descriptive whole-pair percentiles
on seven mechanisms. Constants are reported as point estimates only.
Both controls scored 64/64, insufficient for rare-harm bounds. Early
advantages are exploratory. The trained survival decision after 10,000
scores .0349 versus .0675 for keeping the first on the validation intervention
scale. Retain fixed pooled synthesis and the fixed planner.

From evidence, run python -m work.summary and the cited reader. For a fresh
regeneration use a separate development copy without cached checkpoints.
Run python -m work.teach live 10000 and similarly flat, narrow, iterate and
scrambled through 1000. Run python -c 'from work.trial import campaign; print(sum(1 for _ in campaign()))'
to populate per-unit files in the ignored cache without overwriting published
times. The child deployment runs did not share weights. Whole process panel
time was 153 s wall, 132.5 user and 19.5 system seconds. Training logs
(teaching.jsonl) sum to 213 CPU seconds excluding startup, validation
generation and some recording work. Four shared CPU cores, one thread per
worker, 32 GiB memory. Python 3.12.14, NumPy 2.5.4, Torch 2.15.0 CPU.
No total-efficiency claim. Source code matches 19b1b2fb exactly for these
modules. That commit preserves the concurrent timing study unchanged.
Do not import these results as prospective evidence.
