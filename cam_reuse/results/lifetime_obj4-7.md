features: all; objectives 4..end

| measure | lifetime_facts | frozen_first |
|---|---:|---:|
| objectives achieved (share) | 27 / 32 | 15 / 32 |
| discounted verified return (gamma .9) | 0.447 | 0.241 |
| chosen action makes progress (oracle) | 0.361 | 0.204 |
| decisions used | 12.000 | 16.844 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| lifetime_facts - frozen_first | objectives achieved (share) | +0.375 | [+0.062, +0.625] | 0.078 | 8 |
| lifetime_facts - frozen_first | discounted verified return (gamma .9) | +0.206 | [+0.117, +0.298] | 0.008 | 8 |
| lifetime_facts - frozen_first | chosen action makes progress (oracle) | +0.156 | [+0.106, +0.210] | 0.008 | 8 |
