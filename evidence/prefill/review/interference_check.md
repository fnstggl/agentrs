# Independent check of interference after deployment

With both archives unpacked to the same data directory, run from the
evidence root

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest -v prefill.review.test_interference_check
OPENBLAS_NUM_THREADS=1 python -B -m prefill.review.interference_check "$records"
```

The reader uses the saved purchases, locks and grades. Checkpoint tensors
are unnecessary. It regenerates the structural sources and final queries,
checks the committed model bytes using the shared compiler, fits the sign
from each prefix and checks every final prediction used in the accounting.
All signs agreed with the source. Exposure means a writer appeared in a
paid question ending at this reader. The reader updates all affected
defaults on each submission and remembers whether any real write occurred,
even if its value was zero. It repeats this calculation on the intersection
of true and predicted links under both the selected and true rules.

All 768 method-prefix rows matched [the reported counters](../interference.json)
on 98,304 final predictions. Each row below combines three buyers and both
structural changes, for 12,288 predictions. A fresh choice is used at each
budget. The empty form got 5,514 correct. Shared retains only true predicted
links, keeping the selected rule. The final column uses those same links
and the true rule.

| Purchases | Method | Selected | Shared | Shared with true rule |
|---:|---|---:|---:|---:|
| 16 | Live | 4,486 | 6,811 | 6,918 |
| 16 | Local | 4,381 | 6,783 | 6,885 |
| 16 | Prior | 5,306 | 6,903 | 7,020 |
| 16 | Extended | 5,314 | 6,850 | 6,960 |
| 32 | Live | 5,925 | 8,048 | 8,088 |
| 32 | Local | 5,856 | 8,006 | 8,046 |
| 32 | Prior | 6,455 | 8,044 | 8,089 |
| 32 | Extended | 6,436 | 8,045 | 8,092 |

For example, removing false live links at 32 repaired 2,485 errors and
lost 362 previously correct answers. Of 3,653 false links, 35 were
exposed and 3,618 were unexposed. These counts alone do not identify
a way to reject false links on new evidence. The intersection can
violate the permitted capacities and uses privileged assignments.

The [receipt](interference_check.json) breaks out an interpretation detail.
An obscured value is nonzero after restricting to shared links. Floor
mean can still render this value indistinguishable from an empty field.
That happened 76 times across all rows, including five live cases at 32.
The additional overlap counts distinguish broken empty predictions with
a real zero submission result, floor aliases and lost accidental hits
with at least one missed active writer. The diagnostic covers only the
declared panel. It makes no claim of independent samples across buyers,
methods, deadlines or related laws.
