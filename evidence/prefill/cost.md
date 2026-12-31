# Ordinary sufficient statistics explain the service result

**RETENTION_UNSUPPORTED.** The live procedure reevaluates its
network from the accumulated observations. The only persistent
state across service requests consists of public statistics and
ordinary program and loss caching. Removing uniquely learned state
has no effect. The [registered comparison](service.md) tests
operational savings separately from the structural verdict.

Hits out of 2,560 on 80 Information histories at each deadline.
CPU seconds sum over the corresponding streams, with single
requests at 32 in a separate column. No deadline missed. All
outputs of recompute, cache and incremental versions agreed.

| Method | 4 | 8 | 16 | 32 | Repeated CPU s | Single CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Recompute live | 1,985 | 2,001 | 2,025 | 2,132 | 3.30 | 1.14 |
| Ordinary program cache | 1,985 | 2,001 | 2,025 | 2,132 | 3.42 | 1.26 |
| Incremental features | 1,985 | 2,001 | 2,025 | 2,132 | 3.00 | 1.06 |
| Forced links | 1,986 | 2,001 | 2,027 | 2,133 | 2.83 | 0.98 |
| Calibrated empty | 1,985 | 1,985 | 1,981 | 2,034 | 1.19 | 0.33 |
| Partial posterior | 1,986 | 2,001 | 2,027 | 2,149 | 21.64 | 4.97 |
| Partial posterior ×4 | 1,986 | 2,001 | 2,027 | 2,150 | 78.51 | 15.75 |

The incremental feature path used 9.16% less CPU than full
recomputation and 12.26% less than the program cache. Only six of
16 paired groups crossed 10% against each. Forced links took
less CPU and matched or improved every deadline. Maximum serialized
incremental state 57,146 bytes versus 7,754 for the ordinary cache.
Peak process 378,560 KiB. Shared setup 2.49 CPU seconds. The
[reader](review/service_check.md) reconstructed all 2,800 requests,
their commitments, predictions and charges. Timings come from one
observed run. No causal attribution of measurement fluctuations.

## Acquisition by number of purchases

A separate [descriptive curve](curve.json) uses the original 128
fresh goals per device. Reconstruct the original Information prefixes
with no purchases, the first reply, the two openings, then four,
eight, sixteen and a new fit at 32. At zero use the installed graph
and identity coding. At one fit just the reversal. The two openings
can diagnose a shift. Every method uses the same schedule. The
eight and earlier positions are a retrospective diagnostic. The
reader of the original screen verified the full budgets. No
independent confirmation is claimed for the added curve.

| Live case | 0 | 1 | 2 | 4 | 8 | 16 | New 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Invert | 0 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Route | 913 | 1,097 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Last | 370 | 957 | 957 | 973 | 990 | 1,063 | 1,185 |
| Total | 532 | 881 | 881 | 893 | 908 | 965 | 1,065 |

At an illustrative 80% target, all 32 structural cases were
censored above 16, capped cost 16. Keep first reached it at zero
and Invert at one. One Route reached it at one and 15 at two.
The file reports the same quantities at 0, 100, 1,000 and 10,000
investigations and for blind and forced controls. These are probe
budgets. Tokens, ratings and keys are counted separately. All
positions reuse stored purchases.

For the historical reader after [reconstruction](rebuild.md), use
the training directory with its rebuilt weights and the two
compiled CPU libraries. The original service timings are archived.

```sh
python -m prefill.service_data unpack "$d"
python -m prefill.service "$d" report | cmp - prefill/service.json
python -m prefill.review.service_check "$d" prefill/service.json | cmp - prefill/review/service_check.json
python -m prefill.curve "$d" | cmp - prefill/curve.json
```

Use a separate trained directory without service receipts for
new timings, with `python -m prefill.service DIR`.
