# Schedule experiment closed. D09 held.

This is a development failure under both the original strict comparison and the distinct competitive tests. Preserve the plan at b3845d1b and the post-hoc analysis plan at ccb57c6f. No gate change. No second run selected for reporting.

Eight separately trained histories (8,640 self-written merge tasks and 160 buyer practice rounds per history), two wirings each and eight related tasks per wiring. Estimates are paired by history. These are variants of one source. Each measurement gives one duration. All 32 are charged including passive fills. The graph is locked at 16 then calibrated with sign and offset on 16 or 32. Accuracy below is the mean fraction of 1,024 disjoint inputs answered exactly on each of 48 structural cases.

| Method | 16 | 32 |
| --- | ---: | ---: |
| Live retained writer | .4921 | .4892 |
| Pooled trained writer | .5126 | .6138 |
| Same pooled graph locked at 16 | .5126 | .5101 |
| Search without structural expansion | .4317 | .5025 |
| Exhaustive distinct-input trees through six leaves | .4226 | .5094 |
| Blind purchases with original writer | .5430 | .5289 |
| Rival forecasts removed from buyer | .5447 | .5375 |
| Post-hoc conventional expansion, live rows | .8764 | .8764 |
| Same expansion, blind rows | .8974 | .8974 |

Live minus even the locked pooled reconstruction at 32 is -2.09 percentage points (history bootstrap interval -3.91 to -.42). Unchanged and reversed cases at 16 score .878 and .899 versus 1.0 for enumeration. No positive evidence for better purchasing. No matched cost claim. Across all 128 cases, measured search plus buying took 43.57 CPU seconds for live, compared with 20.98 and 23.02 for separate pooled searches, which reuse its purchases. Training took 20.01 seconds and batched fresh fits across arms took 215.81. These are partial process timings, with shared costs. See summary.json for measured counts, all controls, individual strata and intervals.

## Why

The writer consumes the two operands when it joins them. Repeated inputs enter only through the prefix expansion in fork.py. When that call omits a necessary computation, later merges cannot generate it. Exact replay of all 1,024 live decisions, final trees and work counters found the correct function somewhere in the final pool for only 7/48 structural cases. All seven were already present at eight. Five were deployed exactly. This is a search failure before it is a ranking failure. No credit for changing graphs or for dependence on the root alone.

The separate diagnostic reopens coincident internal signals after contradiction. It uses hand-designed construction rules, the same paid rows and a shortest-fit selector. It achieves 31/48 exact functions, with 25/42 exact after the initial history used to develop it. Severing the selected operand reduces 16 accuracy from .8764 to .3826, and restoration reproduced all predictions. This shows useful computation but the method is available to a restart and was designed after seeing the source.

All 17 remaining wrong functions matched all 16 observations. On every one an offered but unbought setting would have exposed it. Every one was exposed by the later passive rows too. Those diagnostics use the truth only after lock. They do not imply an agent could identify the right experiment in advance. A fixed head could not repair the distinction here. A conventional solver on the blind rows actually recovered one more exact function. Retire this proxy. Next test whether the learner itself can generate and preserve alternatives that predict different consequences before a decision and use costly feedback to change the representation.

## Checks

From evidence with one numerical thread, run python -m timing.regrade timing/711?.xz.b64 and python -m timing.replay timing/711?.xz.b64. The eight base64 XZ archives contain the original JSON lines. The independent arithmetic path checked 3,584 graded arm/horizon records including outputs on all 4,096 inputs. Replay asserts identity before emitting each record. Chronological zero in report.py follows from that equality. The fresh VM runs use a new interpreter per batch at each horizon. Run python -m timing.report and python -m timing.cross_grade for summaries. The latter re-executes the 96 blind diagnostic fits. The initial report indexing error in report_failure.log preceded the correction to select the live arm. No experiment was rerun to fix it. Regression tests are internal, external verification is outstanding.
