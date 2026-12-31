# Independent replay of saved rollup decisions

Run from the evidence directory with an empty destination for the archived records.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m rollup.archive unpack rollup/.cache/replay
python -B -m unittest rollup.review.test_rollup_check
python -B -m rollup.review.rollup_check rollup/.cache/replay | cmp - rollup/review/rollup_check.json
```

The optional path defaults to `rollup/.cache`. [Fixtures](test_rollup_check.py) challenge reset semantics, packed execution, invalid columns and nodes, signed profile duplicates, reported costs, post-choice reply changes, altered ranks, commitments and graph digests.

[Source arithmetic](rollup_math.py) reconstructs devices from preorder spans, uses first differences, cumulative differences and sliding extrema, and independently enumerates 2,340 short programs by tensor products in the declared tie order. [The reader](rollup_check.py) regenerates every purchase and prefix commitment, including 10,240 proposed active logs and their weighted forecasts. It checks survivor grammar, fitted signs, archive order and distinct signed outputs on the native profile inputs. It re-scores the pooled shortlists fresh-first. It uses the supplied compiler to reproduce serialized programs and a separate packed integer interpreter to compare their outputs with direct arithmetic. Scores include every tick, trajectory, final answer, absolute residual and fresh sign fit. The original 3,904 diagnostic resets are separate. The later group 13 challenge belongs to the [visibility check](../visibility_check.md).

The [receipt](rollup_check.json) covers 240 purchased paths, 240 union decisions and 32 scale-10 comparisons, including all 752 native banks and 12,032 exposed survivors. Per buyer there were 2,560 measured resets, 122,880 settings, 40,960 tokens and 20,480 replies. The four basic comparisons reuse the same purchases. All three one-column controls are pooled under control. Grade arrays follow the receipt's rows field. A fit miss is a nonzero minimum measured loss. The last two fields count cases with zero fitted loss and at least one failed terminal or failed trajectory respectively. They are inapplicable to the sentinel. Repeated executions of identical trees within one acquired case are cached.

| Structural group totals | Locked 16 | Same bytes at 32 | Fresh 32 | Union 32 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 3,926 | 3,926 | 4,047 | 4,070 |
| Paired | 3,621 | 3,621 | 3,994 | 3,997 |
| Active | 3,941 | 3,941 | 4,096 | 4,096 |

Each entry counts exact terminals out of 4,096. Frozen native signs never changed. The extended active search achieved 4,008 at 16, with one remaining fit miss. Six paired cases fit all 16 logs and still missed fresh terminals. Pooled selection recovered a perfect dense path lost on fresh refit. On paired branches it gained three terminal hits while losing eight tick hits and five whole trajectories. Exact behavior here permits different syntaxes. Active fresh and pooled results already exhausted the measured endpoint.

Native search is incomplete. The check uses the supplied lists, validates the exact small enumeration counts and accounting identities, and cannot establish which unreported proposals ran or guarantee a global optimum. Prefix hashes establish internal consistency. They give no independent timestamp. Timing entries are checked for inclusion, finite values and reuse of both source charges. CPU totals include each search once plus incremental union costs. These are recorded times, which exclude some work such as the separate bank verification in acquisition. The receipt includes timing hashes, so fresh runs have different timing evidence. Exact floating forecast checks can depend on the NumPy and math runtime. The pilot provides no proof of generalization to all logs, structural necessity or gate qualification.
