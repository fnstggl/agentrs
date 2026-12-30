# Internal replay of editor choices

From `evidence/`, use the archived panel and locally regenerated trusted
editor checkpoints. The reader compares the model parameters used in
inference with the 48 corresponding hashes from `teaching.xz.b64`.
The output also records the digests of the original decompressed archives.
Different collections can have different telemetry and archive hashes.

```sh
export PYTHONPATH=. MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
python morphism/review/search_review.py | cmp - morphism/review/search_review.json
python morphism/review/test_search_review.py
```

## What matched

The scalar editor reader constructs ordered actions, applies them to
individual tables, and recomputes public trajectories and features.
It imports the production editor for other differential tests. This
replay uses only its scalar routines. The neural reader uses functional
CPU layers, rebuilding the parent groups and their mean encodings.
It scores even the proposals rejected for exceeding the edit limit.
It replays both the per-level preference for conflict-free proposals
and the final priority by inherited conflict count, estimated value and
script length. The base compatibility shortcut tests whether some
readout fits, so its recorded zero need not describe the inherited lamps.

All 512 live records matched at each of five requests, including
incoming memories, level hashes of features and logits, 161,048
candidate evaluations across 3,314 slates, selected scripts, output
tables, 4,096 forecast traces, charged advances and the independent
restart digest in each record. A forecast takes the next word without
its reply. The code computes the decision before making forecasts.

Full challenger checks cover case zero of every group and kind, all
eleven cold arms at both budgets, all three revisions there and every
other zero-candidate request. The 6,800 complete records include
6,400 zero-candidate requests and 400 searches with 73,116 evaluations
across 1,199 slates. The other 6,000 searches received partial checks
of input digests, shortcut eligibility, step arithmetic, selection,
stored loss and retained script application. Their rankings and
candidate counts were not independently regenerated.

## Failure location

The reader accesses hidden hypotheses only after decisions for the
record are complete. The separate historical reader regenerates the
named target. Product-state traversal checks complete behavior after
fitting each candidate readout at the current evidence count. A
generated alternative includes the base, carried programs and all
valid proposals before width pruning. The pool contains the initial
programs and any admitted at each depth. The final memory retains up
to seven nonempty scripts. All stage and named-target reachability
classifications agreed with the two separate diagnostics on all 256
changed cases.

| Status at 16 | Compound | Nested |
| --- | ---: | ---: |
| Exact behavior chosen | 97 | 56 |
| Exact alternative retained in memory | 17 | 10 |
| Exact alternative elsewhere in pool | 1 | 1 |
| Exact alternative generated and pruned | 0 | 1 |
| No exact alternative generated | 13 | 60 |

Of the 103 misses, 98 fit all paid replies. Twenty of the 29 ranking
misses had an exact option in second place. Eleven compound and two
nested cases had previously selected exact behavior and then lost it.
The recorded 32-row readout refit with the chosen table frozen repaired
none of the 103 misses. Reported counterfactual arm outcomes in the
JSON are summaries of the archived evaluations. VM and host scoring
are outside this reader.

A separate post-selection question asks whether a legal three-write
script could produce the specific named target table and inherited
lamps. Explore all allowed first-conflict actions, discarding a branch
when an irrevocable edit disagrees with the target, the remaining
budget cannot cover the differing cells or the inherited labels
cannot agree. Include every previous survivor as a second set of
starting points. This allows the named target in 117 compound and
75 nested cases. Prior survivors added no feasible named targets.
Of 73 misses with no exact alternative generated, 64 had no such
script and nine admitted one. Only one compound winner reproduced
the named table, while 127 used a copy. Thus failure to reach the
exact named table alone cannot establish impossibility of equivalent
behavior. Reachability here gives no bound on richer editors.

This internal development check assumes valid input dimensions and
the local numerical stack. It does not certify timing, training,
process isolation, unobserved alternatives or any gate.
