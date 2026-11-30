features: train; objectives 0..end

| measure | revisit_final_adapters | frozen |
|---|---:|---:|
| objectives achieved (share) | 16 / 32 | 15 / 32 |
| discounted verified return (gamma .9) | 0.334 | 0.227 |
| chosen action makes progress (oracle) | 0.232 | 0.213 |
| decisions used | 15.906 | 17.438 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| revisit_final_adapters - frozen | objectives achieved (share) | +0.031 | [-0.062, +0.125] | 1.000 | 8 |
| revisit_final_adapters - frozen | discounted verified return (gamma .9) | +0.106 | [+0.021, +0.187] | 0.062 | 8 |
| revisit_final_adapters - frozen | chosen action makes progress (oracle) | +0.019 | [-0.038, +0.069] | 0.539 | 8 |
