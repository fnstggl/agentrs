# Independent verification of selective assignment

From the evidence root, use the directory containing `buy`, `select`,
`judge16` and `judge32` as the first argument. An optional second
directory supplies checkpoints if regenerated separately.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -v prefill.review.test_select_check
python -B -m prefill.review.select_check prefill/.cache
```

The reader requires the live snapshots at updates 0, 5, 50 and 500,
the individual, blind, predictive and shuffled snapshots at 500 and
the earlier effect-live snapshot at 500. These can be regenerated in
a fresh temporary directory by copying the extracted `options` and
`lessons` folders there, running `python -B -m prefill.retain DIR MODE`
for each of the five selective training modes and
`python -B -m prefill.learn DIR live` for the earlier model.
The reader compares the ordered tensor digests against the source
commitments. It cannot continue without those weights.

## Decision reconstruction

The reader checks both commissioning replies and the empty graph's
compatibility on every prefix. Of 480 prefixes, 288 take direct dispatch.
For the other 192 it reconstructs the two-law feature vectors from the
public words and answers, then implements the two message rounds and
the update head directly on the saved tensors. It checks 1,536 pairs of
logit digests and every inclusion bit and update choice. The earlier
effect model is evaluated separately using the half-probability cutoff.

For the certain-link rule the reader enumerates memberships of the
distinct writers of each probe, retaining repeated uses of one writer
under a single bit. Within each law it collects required and forbidden
links, then eliminates laws with contradictions. It intersects the
required sets for the remaining laws. For both fixed-mask alternatives
it compares the per-reader paid costs under each surviving law, choosing
Last on ties. These are local exclusions. They do not prove joint
feasibility under all physical assignment constraints.

For both supplied posterior decisions it recovers the sample and
receipt from the earlier fit at the corresponding scale. The optimization
fields are cleared to reconstruct the acquisition-only bank hash. It
checks both paid losses and the actual deployed orientation. For each
structural choice it integrates the selected decision's agreement with
each weighted posterior atom on a 49-state pair process. Each transition
averages over 21 possible writers and seven submission values, including
the same submitted value when both models receive a write. Agreement at
lengths 5, 7, 9 and 10 uses half-rounded-down defaults on mean readers.
All 8,064 selected reader objectives and corresponding weighted program
scores agree within relative or absolute tolerance 10⁻¹⁰. Both scales
fit every paid prefix, with no fallback or sign repair in these records.
This check accepts the posterior samples and nominated programs. It
does not certify the native optimizer's bound, search path or optimality.

## Deployments

The checker reconstructs program bytes with the supplied compiler, then
executes the typed graph independently. A separate simulator broadcasts
every explicit input to its selected destinations and compares every
displayed score. The reader checks immutable graph receipts, reversal
fit, first discrepancy under the commissioning sign, active cells,
correct update count, incidences and all final ratings. It also verifies
removal, sham and restoration using the [independent memory audit](memory_check.md).
Every edit uses its own sign refit. The [receipt](select_check.json) covers
5,760 locked choices, 8,640 ordinary grades, 2,160 interventions and
1,382,400 fresh ratings. The observed program maxima were 22 cells,
191 nodes, 10,157 bytes and static charge 3,717 before intervention.
Edited live programs used at most 184 nodes and charge 3,558.

| Information case | Live 16 | Large 16 | Live 32 | Large 32 |
|---|---:|---:|---:|---:|
| Last | 1,063 | 1,062 | 1,185 | 1,202 |
| Total | 965 | 979 | 1,065 | 1,142 |

Numbers are fresh hits out of 2,048 per case and method. Large uses
fourfold sampling scale. No refitted sign changed. For the early live
program on 96 structural paths, 14 had a discrepancy by 16 and 82
first disagreed at purchases 17–24. There were no first disagreements
in purchases 25–32. This panel therefore supplies no cases for an
analysis conditioned on first disagreement in the last eight.

Of 1,135 paid distinctions at 32, the rebuilt live program separated
1,130 and was correct on both members of 1,025. Removing all added
memory merged every pair. Relative to removal the 32-prefix live policy
rescued 1,260 and harmed 64 fresh ratings across all schedules. Those
totals include repeated and dependent forms. They do not establish the
effect of any single link. No historical timing, process isolation,
training trajectory or promotion criterion is certified here.
