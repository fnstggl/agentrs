features: all; objectives 0..end

| measure | eval_obs50k_w8-15_learn | eval_obs50k_w8-15_frozenW | uniform |
|---|---:|---:|---:|
| objectives achieved (share) | 3 / 64 | 1 / 64 | 2 / 128 |
| discounted verified return (gamma .9) | 0.083 | 0.069 | 0.072 |
| chosen action makes progress (oracle) | 0.066 | 0.058 | 0.046 |
| decisions used | 19.812 | 19.906 | 19.992 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| eval_obs50k_w8-15_learn - uniform | objectives achieved (share) | +0.016 | [-0.047, +0.078] | 1.000 | 8 |
| eval_obs50k_w8-15_learn - uniform | discounted verified return (gamma .9) | +0.006 | [-0.044, +0.059] | 0.852 | 8 |
| eval_obs50k_w8-15_learn - uniform | chosen action makes progress (oracle) | +0.017 | [-0.003, +0.035] | 0.156 | 8 |
| eval_obs50k_w8-15_frozenW - uniform | objectives achieved (share) | -0.016 | [-0.047, +0.000] | 1.000 | 8 |
| eval_obs50k_w8-15_frozenW - uniform | discounted verified return (gamma .9) | -0.008 | [-0.046, +0.028] | 0.734 | 8 |
| eval_obs50k_w8-15_frozenW - uniform | chosen action makes progress (oracle) | +0.008 | [-0.010, +0.028] | 0.469 | 8 |
