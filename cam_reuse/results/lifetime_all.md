features: all; objectives 0..end

| measure | lifetime_facts | frozen_first |
|---|---:|---:|
| objectives achieved (share) | 50 / 64 | 30 / 64 |
| discounted verified return (gamma .9) | 0.411 | 0.234 |
| chosen action makes progress (oracle) | 0.336 | 0.209 |
| decisions used | 13.516 | 17.141 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| lifetime_facts - frozen_first | objectives achieved (share) | +0.312 | [+0.094, +0.500] | 0.047 | 8 |
| lifetime_facts - frozen_first | discounted verified return (gamma .9) | +0.177 | [+0.112, +0.241] | 0.008 | 8 |
| lifetime_facts - frozen_first | chosen action makes progress (oracle) | +0.127 | [+0.076, +0.182] | 0.008 | 8 |
