# Tempered search for quantized heat transport

The search receives paid commands, meter readings, public sensitivities and
the instrument type. Subtracting the reset from every reading removes the
unknown constant. The simulator updates all eight destinations simultaneously
and handles nearest-even rounding with integer arithmetic. Every state stays
in [−6,6] from reset. At the positive extreme the transported contribution is
at most 36/8, which rounds to 4, and the command adds at most 2. The lower
bound follows by symmetry. The command contributes an even integer so it
can be added after rounding.

## Searching and scoring

There are 42 ordered legal parent pairs at each destination. One family uses
all current inputs, the other delays exactly three primary edges. The latter
has 56 possible delay masks. The old self-mixing graph is checked separately.
The solver keeps a separate archive of 32 graphs for each changed family.

Each restart uses twelve replicas per changed family. Their temperatures
form a geometric ladder of ratio 1.6, starting at the larger of 1.2 and
one tenth of the packed tape width (8, 16 or 32). A replica proposes
one source substitution, a new parent pair, an order reversal, a source
exchange or a delay transfer. Invalid exchanges become self proposals.
Every eight steps adjacent replicas attempt a state exchange with the usual
Metropolis temperature correction. The fixed-seed search alternates between
squared residual cost and that cost plus a penalty per impossible reading
(four for noisy data and one for clean). Soft costs allow exploration across
regions of zero likelihood. Exchange counts describe moves by an optimizer.
They give no guarantee of mixing or independent posterior draws.

The archive always prefers a positive exact likelihood. Clean readings must
match. Under noise a residual of magnitude 0, 1 or 2 contributes 6/16, 4/16
or 1/16 respectively. Larger residuals give zero likelihood, represented by
a null log likelihood. Equal prior mass on the two changed families and
uniform parent pairs imply a factor of 1/56 per delayed graph relative to an
immediate graph. This factor enters ranking across families. A compatible old
graph takes priority as a separate control convention. Remaining ties use
squared error and the packed graph index.

After each restart, all delay masks are tried on the best current-input
graph and all delays are removed from the best delayed graph. Each family
then starts the next restart afresh. After the restart loop, each family's
best graph is refined by enumerating all changes at one or two destinations,
including admissible transfers of delay. One sweep costs 47,396 immediate
graphs or 73,856 delayed graphs. For each family `local_optimum=1` means
its final best graph stayed best over an entire sweep. A maximum of three
sweeps is allowed. This gives a local check only.

## Interface and counters

`statistical.solve(rows,weights,noisy=True)` returns a graph and diagnostics.
`statistical.bank` returns the retained positive-likelihood graphs in order,
with aligned scores. If none were found, `fallback=1` returns representatives
of each family in squared-error order. Discovery is incomplete in every
case, including when the archive contains only one graph.

Each cycle attempts 8,192 moves per replica. Both families run at least 12
cycles, stopping thereafter on a positive likelihood from any family or at
the budget (48 cycles for up to 16 tapes and 32 cycles for longer inputs).
The optional final sweeps are included in the counters. `cycles_capped`
reports that the final allowed cycle was run. `profile_capped` reports an
unfinished local check. Each simulation consumes eight frames per paid tape.
Simulations count starts, proposals excluding self moves, transfer trials
and local sweeps. Repeated simulations count again. Swaps reuse a known
score. `support_visits` counts all compatible evaluations, `support_seen`
counts distinct compatible graphs up to 4,097 per family, and `support`
counts those still retained. `distinct_truncated` marks a saturated distinct
count and `archive_capped` marks lost compatible entries. The reported work
is in logical evaluations. Actual runtime depends on CPU and vector width.

NumPy and a Linux C++17 compiler with GCC vector extensions are required.
The Python wrapper builds the adjacent source in a temporary directory once
per process. No prebuilt binary is needed. Run from the source directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_statistical
python stat_fixtures.py | cmp - stat_fixtures.json
```

## Component checks

Separate deterministic fixture keys generate eight source pairs. Each
condition tests 128 fresh length-16 commands per source against its latent
aggregate. A separate scalar simulation checks every returned graph against
the observed readings, its support status and its log likelihood. The
changed-graph totals below omit the two control fits per condition. Both
controls returned the old graph in all four conditions.

| Meter | Paid tapes | Generating graph selected | No support found | Exact terminal | Exact trajectory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy | 8 | 13/16 | 3/16 | 1694/2048 | 1664/2048 |
| Noisy | 16 | 15/16 | 1/16 | 1928/2048 | 1920/2048 |
| Noisy | 32 | 16/16 | 0/16 | 2048/2048 | 2048/2048 |
| Clean | 16 | 16/16 | 0/16 | 2048/2048 | 2048/2048 |

All four failures exhausted the cycle budget without finding any compatible
graph. The generating graph was compatible by construction. These are search
failures. A missing compatible graph does not prove an information limit,
and a sole discovered solution does not establish uniqueness. These small
generated examples check the component and its accounting only.
