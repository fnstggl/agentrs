features: all; objectives 0..end

| measure | eval_th150k_learn | eval_th150k_frozenW | uniform |
|---|---:|---:|---:|
| objectives achieved (share) | 2 / 64 | 4 / 64 | 2 / 128 |
| discounted verified return (gamma .9) | 0.120 | 0.101 | 0.072 |
| chosen action makes progress (oracle) | 0.060 | 0.065 | 0.046 |
| decisions used | 19.734 | 19.406 | 19.992 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| eval_th150k_learn - uniform | objectives achieved (share) | +0.031 | [+0.000, +0.078] | 0.500 | 8 |
| eval_th150k_learn - uniform | discounted verified return (gamma .9) | +0.054 | [-0.006, +0.114] | 0.156 | 8 |
| eval_th150k_learn - uniform | chosen action makes progress (oracle) | +0.018 | [+0.001, +0.036] | 0.109 | 8 |
| eval_th150k_frozenW - uniform | objectives achieved (share) | +0.062 | [+0.000, +0.125] | 0.250 | 8 |
| eval_th150k_frozenW - uniform | discounted verified return (gamma .9) | +0.035 | [-0.035, +0.124] | 0.578 | 8 |
| eval_th150k_frozenW - uniform | chosen action makes progress (oracle) | +0.023 | [+0.002, +0.048] | 0.109 | 8 |
