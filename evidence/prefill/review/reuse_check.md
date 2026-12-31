# Independent reader for transfer of pending writes

From the evidence root, with the `buy`, `select`, `reuse` and
`recipient` records and the final selective live checkpoint in the
data directory, run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest -v prefill.review.test_reuse_check
python -B -m prefill.review.reuse_check prefill/.cache
```

An optional second directory supplies `select-live/500.pt` if regenerated
separately using the [selective verification procedure](select_check.md).
The reader requires that file and checks its ordered tensor digest.

## Reconstruction

The review starts at the donor's locked 16-purchase choice. It regenerates
the graph with the supplied compiler and verifies the digest and paid
trace. It then reads the seven pending assignments from the D01 nodes.
The membership bits come from the allowed input tokens of the guarded
store. The update bit comes from whether the pending value goes through
a capped sum. A cell with no retained writer contributes zero. The
resulting 14 bytes agree with the masked model and transmitted hex.
The check rotates individual writer bits and verifies the exact inverse.

Separate arithmetic reproduces the two role permutations, recipient
completion or unrelated map, sign change, eight purchases, prefix
commitments and fresh words. The reader reconstructs the local choice
using only recipient evidence and the frozen network. It reruns all
seven local error comparisons on every arm, including declined changes
and empty messages. A separate per-reader simulation and D01 interpreter
check every score before fitting the reversal. Deleted and absent agree
exactly, as do intact and restored. The [receipt](reuse_check.json)
covers 480 paths, 2,400 choices, 16,800 comparisons and 307,200 fresh
answers. It checks all 30 recipient strata in the reported per-group
measurements, transfer totals and paired arithmetic.

Each path uses eight resets and replies, 39 packed tokens, 33 rating
settings, 25 key choices and six defaults. Across 480 paths a transmitted
arm uses 6,720 payload bytes. Fourteen writer indices and seven reader
indices are supplied separately per path. No correspondence learning
is tested. Donor discovery and training costs are separate.

## Results and limits

| Family | Absent | Rotated | Intact | Rescued vs absent | Harmed vs absent |
|---|---:|---:|---:|---:|---:|
| Shared | 24,015 | 23,939 | 24,177 | 180 | 18 |
| Misleading | 23,946 | 23,873 | 23,892 | 50 | 104 |

Each row includes 30,720 fresh answers, including controls and empty
payloads. Of 240 donor paths in each family, 89 had a nonzero payload.
The shared recipient accepted 180 nonempty cell proposals, with 172
actual changes. Misleading recipients accepted 151, all with changes.
Every acceptance tied the old paid error. Of the 199 added shared links,
184 were real. Of the 184 added misleading links, 48 were real.

A post hoc coverage check marks a reader as probed if one of the six
discretionary recipient questions ended at that reader. The shared arm
accepted 142 proposals to unprobed readers. There were 151 rescued
and 13 harmed answers there, a gain of 138. The remaining gain of 24
was on probed readers. Misleading recipients accepted 129 proposals
to unprobed readers, rescuing 39 and harming 90 answers there. Their
remaining three net losses were on probed readers. The paid comparison
can accept an unsupported change when both costs are zero.

Results are paired by group and depend on the same donor training and
known role layout. The review verifies recorded behavior and decisions.
It does not recreate training, certify timing or exclude other historical
channels of communication. Timing and independent confirmation are
outside the scope of this diagnostic.
