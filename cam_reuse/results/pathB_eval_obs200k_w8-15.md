features: all; objectives 0..end

| measure | eval_obs200k_w8-15_learn | eval_obs200k_w8-15_frozenW | uniform |
|---|---:|---:|---:|
| objectives achieved (share) | 1 / 64 | 3 / 64 | 2 / 128 |
| discounted verified return (gamma .9) | 0.086 | 0.090 | 0.072 |
| chosen action makes progress (oracle) | 0.047 | 0.051 | 0.046 |
| decisions used | 19.828 | 19.672 | 19.992 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| eval_obs200k_w8-15_learn - uniform | objectives achieved (share) | -0.016 | [-0.062, +0.031] | 1.000 | 8 |
| eval_obs200k_w8-15_learn - uniform | discounted verified return (gamma .9) | +0.009 | [-0.054, +0.069] | 0.812 | 8 |
| eval_obs200k_w8-15_learn - uniform | chosen action makes progress (oracle) | -0.002 | [-0.018, +0.013] | 0.828 | 8 |
| eval_obs200k_w8-15_frozenW - uniform | objectives achieved (share) | +0.016 | [-0.047, +0.078] | 1.000 | 8 |
| eval_obs200k_w8-15_frozenW - uniform | discounted verified return (gamma .9) | +0.012 | [-0.045, +0.071] | 0.711 | 8 |
| eval_obs200k_w8-15_frozenW - uniform | chosen action makes progress (oracle) | +0.002 | [-0.014, +0.018] | 0.852 | 8 |
