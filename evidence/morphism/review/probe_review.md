# Internal reconstruction of the last four purchases

From `evidence/` use the archived panels, all 32 buyer archives, the
training digest ledger, and trusted local editor checkpoints whose
parameters match the ledger. The reader uses the scalar search,
completion and historical readers in this directory.

```sh
export PYTHONPATH=. MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
python morphism/review/test_probe_review.py
python morphism/review/probe_review.py | cmp - morphism/review/probe_review.json
```

## Design checks

For each candidate, mark state pairs that can be distinguished by a
current or later output. Serialize reachable equivalence classes from
reset. Keep the first occurrence of each distinct joint response
function for the inherited and refitted lamps. On the compatible-base
shortcut both lamps use the fitted head. The reader verifies the first
and last included indices and the full fixed subsample when there are
more than 128 distinct functions.

Enumerate the 4,096 length-six words in lexicographic order. Every
response includes reset and six subsequent outputs. Rank unblocked
words by the number of ordered hypothesis pairs predicting different
responses. For the first 64 with positive disagreement, condition on
each possible observed reply. For each hypothesis, average its number
of disagreements on the public 96 goals with a second hypothesis drawn
uniformly from the same reply class. Average over all first hypotheses
and divide by 96. This weights a response by its predicted probability
under the supplied uniform design. If no positive split remains, choose
from all unblocked words with the specified deterministic tape.

The reader verifies rational ordering among minima within 1e-12 of the
floating-point minimum. A tie-order shift counts an exactly tied
question selected ahead of the first minimum in stable shortlist
order. The implementation makes its decision using floating-point
order. The terminal vote instead compares integer agreement totals
over all distinct classes with no 128-class cap.

The implementation under test and the review reader agreed on
22 synthetic slates, including 5,292,032 forecast codes and 90,112
Gini counts across capped and uncapped examples, the selected words,
the numeric objectives, terminal votes and state-advance accounting.
Small regressions separately exercise merging of unreachable or
equivalent states, paired readouts, blocking, full-scale codes,
exact pair counts and an out-of-support final answer. The latter
changes only the fourth reply in the production buyer. All four
forecast commitments remain identical and the differing reply is
retained. Corrupting a commitment fails the reader.

## Replay scope

The 512 original histories supply the first twelve purchases and the
fixed continuation after 16. The active and untrained buyers each
start their search from scratch at 8, 10 and 12, with their own
weights. The scalar reader reconstructs both trajectories through
the four new observations. The separate completion reader constructs
silent extensions. For the public buyer, script generation, progressive
elimination and stable deduplication use independent code. The public
protocol filter and its internal work counters are shared.

Each decision uses the current prefix, current proposals and tape.
The reader checks the forecast, costs, candidate digests and full
commitment before opening one response. Then it verifies the
probability numerator, prefix update and script. It checks the
active reset digest and the terminal medoid, table vote index and
selected graph for the active and untrained buyers on their own
questions. The historical simulator checks actual labels only after
the decisions. Original records receive transcript and old-seed checks.
The purchase cost includes structural prefix updates and the four
questions. The reported purchase screen omits prior evidence collection,
training and downstream use.

This demonstrates reproducibility from the declared inputs in this
development run. The host and buyer share a process. The checks do
not establish process isolation, historical call order, wall-clock
timing, full deployment scores, prior calibration or gate status.

## Observations

All 2,048 records matched their scoped checks. They include 1,536
new purchase sessions with 6,144 queries. Neural sessions matched
3,072 prefix searches and 4,096 post-reply searches with 310,143
candidate evaluations after the prefix, followed by 1,024 terminal
choices. There were 1,770 questions with positive splits and 4,374
fallbacks. Each fallback used a single retained function. The
rational check identified 927 exact ties at split minima and no
different choices from stable tie order. The 128-class limit applied
to 190 questions. No purchase-only count exceeded ten million advances.

| Buyer | Compound misses | Nested misses | Keep misses | Relabel misses |
| --- | ---: | ---: | ---: | ---: |
| Active | 0 | 15 | 1 | 1 |
| Untrained | 11 | 35 | 1 | 1 |
| Public | 0 | 3 | 1 | 1 |

A miss in this table is a realized seven-lamp reply receiving zero
mass under the proposed partition. There were 70 such replies in 56
sessions, of which 61 replies occurred at fallbacks. Post-selection
reconstruction of the full slates found 15 misses on the compatible
shortcut, including all five public misses. This shortcut can fail
even on controls because refitting assigns unobserved states the
code zero. One active nested miss had a matching inherited
reply before the 128-class limit. The remaining 54 had no matching
inherited reply among all offered nonshortcut hypotheses. This
diagnostic tests support for an individual reply and does not prove
that any candidate matches the recipient on every word.

Active and untrained buyers chose identical four-word sequences in
40 of 128 compound and 49 of 128 nested cases. Active and public
buyers did so in zero and 25 cases respectively. Both control classes
had matching purchases across all buyers in every case.
