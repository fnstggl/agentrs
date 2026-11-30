features: all; objectives 0..end

| measure | eval_th50k_learn | eval_th50k_frozenW | uniform |
|---|---:|---:|---:|
| objectives achieved (share) | 2 / 64 | 0 / 64 | 2 / 128 |
| discounted verified return (gamma .9) | 0.094 | 0.067 | 0.072 |
| chosen action makes progress (oracle) | 0.054 | 0.048 | 0.046 |
| decisions used | 19.875 | 20.000 | 19.992 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| eval_th50k_learn - uniform | objectives achieved (share) | +0.031 | [+0.000, +0.078] | 0.500 | 8 |
| eval_th50k_learn - uniform | discounted verified return (gamma .9) | +0.028 | [-0.031, +0.089] | 0.438 | 8 |
| eval_th50k_learn - uniform | chosen action makes progress (oracle) | +0.012 | [-0.006, +0.031] | 0.266 | 8 |
| eval_th50k_frozenW - uniform | objectives achieved (share) | +0.000 | [+0.000, +0.000] | 1.000 | 8 |
| eval_th50k_frozenW - uniform | discounted verified return (gamma .9) | +0.001 | [-0.049, +0.057] | 0.977 | 8 |
| eval_th50k_frozenW - uniform | chosen action makes progress (oracle) | +0.005 | [-0.012, +0.024] | 0.641 | 8 |
