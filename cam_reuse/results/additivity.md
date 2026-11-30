features: test; objectives 0..end

| measure | frozen | lora_plus_memory | memory_facts | lora_facts120 |
|---|---:|---:|---:|---:|
| objectives achieved (share) | 51 / 96 | 23 / 32 | 29 / 32 | 25 / 32 |
| discounted verified return (gamma .9) | 0.237 | 0.427 | 0.410 | 0.411 |
| chosen action makes progress (oracle) | 0.206 | 0.333 | 0.320 | 0.284 |
| decisions used | 17.031 | 13.312 | 13.781 | 14.500 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| lora_plus_memory - memory_facts | objectives achieved (share) | -0.188 | [-0.312, -0.094] | 0.062 | 8 |
| lora_plus_memory - memory_facts | discounted verified return (gamma .9) | +0.017 | [-0.048, +0.077] | 0.695 | 8 |
| lora_plus_memory - memory_facts | chosen action makes progress (oracle) | +0.013 | [-0.060, +0.073] | 0.695 | 8 |
| lora_plus_memory - lora_facts120 | objectives achieved (share) | -0.062 | [-0.250, +0.156] | 0.781 | 8 |
| lora_plus_memory - lora_facts120 | discounted verified return (gamma .9) | +0.016 | [-0.050, +0.087] | 0.719 | 8 |
| lora_plus_memory - lora_facts120 | chosen action makes progress (oracle) | +0.049 | [-0.018, +0.121] | 0.266 | 8 |
