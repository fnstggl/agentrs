features: all; objectives 0..end

| measure | eval_th200k_learn | eval_th200k_frozenW | uniform |
|---|---:|---:|---:|
| objectives achieved (share) | 2 / 64 | 1 / 64 | 2 / 128 |
| discounted verified return (gamma .9) | 0.104 | 0.116 | 0.072 |
| chosen action makes progress (oracle) | 0.054 | 0.059 | 0.046 |
| decisions used | 19.688 | 19.766 | 19.992 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| eval_th200k_learn - uniform | objectives achieved (share) | +0.031 | [+0.000, +0.078] | 0.500 | 8 |
| eval_th200k_learn - uniform | discounted verified return (gamma .9) | +0.038 | [-0.021, +0.108] | 0.461 | 8 |
| eval_th200k_learn - uniform | chosen action makes progress (oracle) | +0.011 | [-0.010, +0.036] | 0.453 | 8 |
| eval_th200k_frozenW - uniform | objectives achieved (share) | +0.016 | [+0.000, +0.047] | 1.000 | 8 |
| eval_th200k_frozenW - uniform | discounted verified return (gamma .9) | +0.050 | [-0.005, +0.113] | 0.234 | 8 |
| eval_th200k_frozenW - uniform | chosen action makes progress (oracle) | +0.016 | [-0.002, +0.040] | 0.219 | 8 |
