# Replay of conditional receiver executions

Internal D09 development check. The author contributed to the underlying
conventional posterior and Toggle buyer. This check takes the paid tapes,
proposed pools and numerical priorities as inputs. It independently checks
the choices within the recorded order, the deployment and the consequence
of closing the pending path. It makes no assessment of training, posterior
enumeration, optimality of pool search or promotion.

From the evidence root, with raw `buy`, `construct`, `execute16` and
`execute32` directories available for all four buyers, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_execution_check
python -B -m receiver.review.execution_check receiver/.cache | cmp - receiver/review/execution_check.json
```

## Independent calculation

The reader checks source digests, case coverage, earlier locks, model
identity at repeated prefixes, canonical order within each retained pool,
the first model and graph lock. It uses the scalar [prefix reader](prefix_limit.py)
to regenerate target responses and the [preflight reader](preflight_check.py)
for guard syntax, reference orientation and regenerated D01 bytes. The
production compiler is shared. The reader does not use the production
grade, intervention code, graph executor, search or signature helper.

For unsigned program ranks, vary all 32 possible current contexts at
each of eight fixed proposal flag blocks. Author and section need only
the two equality tests. Compare direct responses first. After a joint
refusal, each side either retains a pending dot or consumes it. Inspect
all reachable pairs of those two states on further denials of that dot.
A differing commit on the first retry gives a four-event separator.
An intervening denial can consume a pending dot on just one side, allowing
a six-event separator. Every needed context can be supplied by committing
a direct child between retries. If both sides agree on all reachable
pairs, all future commits agree by carrying the same current revision,
committed identities and a reachable status pair per unresolved dot.
The pool checks retain every matching rank for exact syntax, short
probes and all continuations. Output reversal is fitted separately.

The reader follows data flow backwards from the displayed output through
commitment, readiness and open status to the fresh denial selector.
It reconnects the pending output to the permanent-denial tag. For the
sham, it interchanges the input indices of the eligibility comparison.
It restores the cut using the pending literal referenced by the status
test and requires exact byte equality. These substitutions leave the
instruction count and table bytes unchanged. The pending literal is
at index 6 and permanent denial at 14. Replacing a one-digit index
by a two-digit index adds one serialized JSON byte. The sham preserves
byte length. No substitution occurs on linear or Route controls.

A separate interpreter evaluates every node and all ten cells. In
parallel it updates a receiver using parent, status and guard tests.
The two executions must agree on the complete post-delivery state at
each step. Shorter words are padded for batching by repeating the last
delivery after the recorded terminal position. Only the actual terminal
value is used. Each sign minimizes paid mistakes at the grading deadline,
with identity on a tie. The checker reconstructs every field including
the full answer arrays, disagreement subsets, four template counts,
both reversal costs, losses, gains and restored byte hashes.

## Interpretation

The cut prevents any pending dot from being created from reset. The
retry clause is then unreachable. With approval A this is behaviorally
equivalent to a Latch policy using A also for eligibility, because any
fresh denial fails that eligibility test. A measured impact concerns
the entire deferred path. It cannot establish a unique contribution of
a specific eligibility literal or a temporal choice. A synthetic check
forces the optimal reversal to flip after the intervention and shows
that recalibration can mask a raw prediction change.

The [receipt](execution_check.json) gives per-law hit totals, pool
retention across the 32 structural cases per buyer, signed cut changes
and byte deltas. Each grade key gives the scoring deadline followed by
the arm and construction budget. Skipped interventions count control
case-deadlines. The content digest covers all ordered case and grade
records excluding profiling ledgers.

## Observed outcomes and a post hoc head diagnostic

All 11,520 complete grade objects, 6,400 locks and 18,190 retained
positions matched the recorded data. Of the 320 locked live cases,
128 were structural and all 128 showed the one-byte increase under
the cut. In the live 16 pools no retained model matched the full
behavior of its structural target on any buyer. In the fresh live
32 pools all 32 structural targets were present for each adaptive
buyer and none was present for Fixed. Pool membership is separate
from selecting and executing the matching program.

The [refit diagnostic](cut_refit.py) checks the same content digest,
regenerates goal labels and replays the equivalent legal policy with
eligibility A. On all structural cases its unsigned outputs equal
the actual cut's raw predictions. For a decomposition of the recorded
change, first hold the live reversal constant on the cut and then
apply the registered refit. Use

```sh
python -B -m receiver.review.cut_refit receiver/.cache | cmp - receiver/review/cut_refit.json
```

Each signed number below is a change in correct responses out of 4,096
relative to the preceding step. The 16 live graph is frozen. Its
reversal does not change between budgets on these structural cases.

| Buyer | Latch cut with live sign | Further Latch refit at 16 | Further Latch refit at 32 | Recheck cut with live sign |
|---|---:|---:|---:|---:|
| Seek | −10 | −154 | −154 | +49 |
| Toggle | +7 | −118 | −254 | +73 |
| Entropy | +3 | 0 | 0 | +82 |
| Fixed | +42 | 0 | 0 | +140 |

Recheck had no further reversal changes. The negative Latch refit
effect comes entirely from Seek group 1 at both deadlines, Toggle
group 5 at both, and Toggle group 1 at 32. With reversal held fixed
the pooled change is positive on each buyer. The registered refitted
scores remain primary. This additional analysis of the observed
failure is exploratory and does not alter selection or grading.
