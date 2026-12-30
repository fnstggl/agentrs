# Internal challenge of inventory fragment reuse

From `evidence/` use `PYTHONPATH=.` and one BLAS thread.
Run `python inventory/review/reuse_check.py` and compare stdout to `reuse_result.json`.
Then run `python inventory/review/safety_check.py` and compare with `safety_result.json`.
Finally run `python inventory/review/test_reuse_check.py` for nine deliberate defects.
The checks use Python 3.12, NumPy 2.5.4 and the independent inventory reader.
One full verification costs about seven CPU seconds locally.

The verifier reconstructed all 48 original and 32 expanded recipient
conditions and the 32 post-hoc safety comparisons. It checked membership,
links to frozen donor VM hashes, respondent coding, adaptive questions,
all sampled slot and station bindings, ranking, charges, graph hashes,
fitted heads, packed outcomes and restoration. It did not retrain the
donors or independently time the original runs.

## What gets transferred

Sorting incidence columns removes slot names. Minimizing that list over
all 120 station permutations removes row order. Equal signatures describe
equivalent incidence graphs including unused columns and repeated rows.
The explicit baseline matching the five named inputs exports no fragment.
Changed fragments do carry a consumption bit. A full unrefilled repeat
already exposes that bit to every arm.

No related changed donor exactly recovered the true incidence graph,
including after expansion. At eight tests the public source class admits
337,686 to 1,503,690 distinct assignments across related changed recipients.
For every failed binding sample, intersecting masks over all 8! slot and
5! station permutations confirms no consistent relabeling under that
fragment and coding. This includes three original related intact donors
and zero expanded ones. The exhaustive check is an evaluator diagnostic.
The binder still deploys the lowest-error candidate when every sample fails.

## Observed quality

Each cell covers 1,024 final jobs in eight groups. At .35 refill probability
the original independent-recipient comparisons were 830 vs 817 without a
donor for returned tools, and 760 vs 758 for consumed kits. Related recipients
gave 821 vs 847 and 700 vs 694. Expanded donors achieved 817 and 716 against
those same no-donor scores. The misleading donor reduced each control by
100. The wrong-mode and misleading conditions were identical in 12/16
original changed pairs and 2/16 expanded pairs. Each conflicts with a paid
response. This contrast cannot attribute a gain to a particular topology.

The first comparison increased job count but omitted the planned refill shift.
The separate post-hoc .55 test matched the alternative's mode, edge count
and station degrees, with 23 of 32 changed alternatives also preserving
slot degrees via paired swaps. None matched the true incidence pattern.
All 32 found a consistent binding. In one expanded returned-tool case both
donor and alternative lacked a common slot.

| Refill .55 | Original | Its alternative | Expanded | Its alternative | Empty | True fragment |
|---|---:|---:|---:|---:|---:|---:|
| Return | 953 | 956 | 956 | 960 | 941 | 945 |
| Spend | 621 | 637 | 617 | 593 | 641 | 618 |

Both misleading controls lost 30/1,024 each, exceeding the two-point harm
limit in observed means. The true fragment still needs binding. Empty uses
a different, unconstrained solver and a different partial work count.
Neither the stored cost counters nor this verification price prior discovery,
transmission, canonicalization and the full conditioning computation.
This is diagnostic evidence only. No gate approval.
