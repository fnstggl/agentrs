# Deployment replay for the Seek and Toggle transcripts

Internal development check. I contributed to the conventional inverse
and Toggle buyer. This review takes the purchased actions and selected
models as given. It checks what the locked programs actually do on the
recorded tapes and registered goals. It makes no independent finding
about search, buyer calculations, training efficacy or gate approval.

From the evidence root use the six directories
`{buy,16,32}/{seek,toggle}`, each with its source key and 80 raw cases.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_outcome_check
python -B -m receiver.review.outcome_check receiver/.cache | cmp - receiver/review/outcome_check.json
```

The reader checks the source hashes and common training tag. When the
live training ledger is present it checks the tag against the final
update. It does not load weights. It verifies canonical action encoding,
uniqueness, opening responses, purchase charges and the saved digest
from before each reply. Identical prehistories on the same buyer must
have identical decisions. Every signed reply must be possible under
the recorded vote. A consistent digest does not prove wall-clock order.

The [prefix reader](prefix_limit.py) independently generates the
policies, label streams and longer words. The [preflight reader](preflight_check.py)
reconstructs roles and words separately. The production D01 compiler
regenerates bytes for comparison to the locks. The [grade reader](grade_check.py)
and preflight code interpret the graph and compare all ten cells and
display values with receiver state after each delivery. They also
supply direct, fork and longer separation witnesses. The new reader
recomputes both reversal errors and chooses identity on ties, reuses
the same frozen graph at the later deadline, and compares complete
grade objects including all 256 answer bits, template and contrast
hits, short and full equivalence, code and reference identities.
Corruption tests change a commitment, charges, prefix, lock, fitted
sign and individual grade fields. The content digest covers all
ordered scientific records excluding separate profiling objects.

The [receipt](outcome_check.json) covers 160 tapes, 5,120 paid terminal
responses, 320 locks and 1,920 grades. All matched. The order is Keep,
Invert, Route, Latch, Recheck. A key such as `32/extended-16/hits`
means the 16 graph after recalibration at 32. Neither selected
structural fit scale changed sign at that recalibration.

| Buyer | Equal pairs at 16 | Forced misses for a 16 graph | Observed misses on a fresh 32 extended fit |
|---|---:|---:|---:|
| Seek | 4 | 34 | 24 |
| Toggle | 2 | 17 | 33 |

Counts combine the two structural laws over 8,192 answers. Both buyers
separated all pairs by 32. The [collision argument](prefix_limit.md)
requires a common frozen construction on identical signed prefixes and
shared randomness, with only a reversal refit. Under those assumptions
a Seek graph frozen at 16 cannot match both fresh 32 scores even with
perfect decisions on every separated pair. The Toggle floor alone
does not settle that comparison. These are statements about the
observed histories. They do not limit a buyer that obtains different
evidence.
