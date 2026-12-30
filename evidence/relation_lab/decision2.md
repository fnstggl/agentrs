# G2 development hold. Retire NumPy after this second screen.

Frozen at 7c3d692ae98f6c39beb0d7d5bf73e29be1e2b00f. Eight blocks,
48 changed cases, 16 controls, no failed cases removed. reported.txt
transcribes outcome.py stdout (all 2624 scores reconstructed using a
second implementation). Columns are batch, both, nested, product, inverse,
then both-correct pair counts in the same order. Same-author diagnostics.
The executor disconnected after regrading and before raw archive upload.
Do not count this as independently verified. No stage opened.

| Search | Locked at 16 | Same graph refitted at 32 | Late revision or new fit at 32 |
|---|---:|---:|---:|
| Live substitution | 5105 | 5105 | 5530 |
| Trained blind planner | 4413 | 4387 | 5231 |
| Pure disagreement planner | 5348 | 5346 | 5732 |
| Random planner | 4412 | 4346 | 4958 |
| Live purchases, no substitutions | 3905 | 3884 | 4268 |
| Live purchases, replay search on eight | 3325 | 3118 | 3118 |
| Live purchases, 88-parent cold search | 4952 | 4952 | 5476 |
| Live purchases, shuffled expansion | 5204 | 5204 | 5368 |
| Live purchases, complete pooled restart | 5217 | 5217 | 5766 |

6144 ordinary held decisions on changed cases. Do not treat individual
questions as independent. At eight the chosen graph got 3357. At 16
the live graph changed on 48/48 and used a substitution on 43/48.
The predefined cut in the largest comparison reduced 5105 to 4195.
Of 768 pairs with identical equality patterns and opposite answers,
331 were both right intact, 2 after cutting and 331 after restoration.
Sham preserved predictions. The cut can affect inherited comparisons.
Live keep and inverse controls were each 1024/1024 at both fits.

Post hoc, exchange only the locked graph between twins and fit on
each side's own observations. Correct counts drop to 1194,1422,1107
by changed class at 16 and 1182,1366,1078 at 32. Both sides preferred
their own graph for 8,5,6 of eight pairs respectively at each fit.
Structure matters. Selection in a finite engineered grammar remains
sufficient. Live buying beats its trained blind counterpart, yet pure
disagreement wins in aggregate. No evidence for a learned buying advantage.

## Why the frozen graph fails

All 48 locks fit the first 16 responses. For each case at least one of
4245 programs fits those responses, all later responses, ordinary tests
and opposite-answer tests. The live bank lacked one on 14 (489 ordinary
mistakes). It had one and chose another on 17 (550 mistakes). It chose
one on 17. Correct on these checks cannot prove universal equivalence.
Five cases had exactly one locally perfect candidate and it was wrong.
Only 4 of 48 had all exact fits in the complete bank agree with the held
tests at 16. Nested accounts for 11 of the 17 selection misses.

Later responses contradict 25 of 31 faulty locks. For each frozen graph
partition its 128 ordinary questions by output bit. Sum the smaller true
class count in each bin. Even giving it an oracle two-bin head, total error
is 1039, exactly the actual error. Reopening search recovers 425 net
correct answers, still 236 below complete pooled search. The live path
through 16 used 11899742 graph-row evaluations plus 11348141 from
feature computation. Complete selection alone costs 3260160 on the
same tape. Neither counts all work. No equal-compute, time-to-quality,
retention, transfer, recursive improvement or human claim.

Keep full search and pure disagreement as rivals. On a different source,
test construction of a rival specifically to break an apparent consensus.
Search for two histories the incumbent merges and an alternative legal
program predicting different continuations. Pay to resolve this before
lock. Compare to reranking alone and equal-work fresh construction.

## Recovery

Use the original archive if recovered. The four JSONL streams were
676920, 643350, 646374, 660377 bytes, 40 records in total. If unavailable
replay compare.py with start seeds 68101, 68103, 68105, 68107 and count
2 each from the freeze. Use bundle.py to pack them in order, then
outcome.py on the archive prefix. Mark a replay separately. Timing can
differ. The post hoc coverage script initially imported unpack from
compare and failed before reading data. Importing it from bundle fixed
that audit. Preserve the original decision even if subsequent checks differ.
