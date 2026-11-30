features: test; objectives 0..end

| measure | frozen | lora_facts30 | lora_facts30_w4-7 | lora_facts120 | lora_facts120_w4-7 | memory_facts | lora_raw | lora_oel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| objectives achieved (share) | 51 / 96 | 23 / 32 | 10 / 16 | 25 / 32 | 14 / 16 | 29 / 32 | 18 / 32 | 10 / 32 |
| discounted verified return (gamma .9) | 0.237 | 0.402 | 0.357 | 0.411 | 0.453 | 0.410 | 0.268 | 0.194 |
| chosen action makes progress (oracle) | 0.206 | 0.281 | 0.267 | 0.284 | 0.331 | 0.320 | 0.201 | 0.169 |
| decisions used | 17.031 | 14.531 | 15.312 | 14.500 | 12.812 | 13.781 | 17.125 | 17.875 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| lora_facts30 - frozen | objectives achieved (share) | +0.188 | [+0.021, +0.365] | 0.109 | 8 |
| lora_facts30 - frozen | discounted verified return (gamma .9) | +0.166 | [+0.080, +0.242] | 0.016 | 8 |
| lora_facts30 - frozen | chosen action makes progress (oracle) | +0.075 | [+0.028, +0.123] | 0.039 | 8 |
| lora_facts30_w4-7 - frozen | objectives achieved (share) | +0.083 | [-0.125, +0.292] | 0.750 | 4 |
| lora_facts30_w4-7 - frozen | discounted verified return (gamma .9) | +0.120 | [-0.008, +0.229] | 0.250 | 4 |
| lora_facts30_w4-7 - frozen | chosen action makes progress (oracle) | +0.058 | [-0.020, +0.137] | 0.500 | 4 |
| lora_facts120 - frozen | objectives achieved (share) | +0.250 | [+0.115, +0.406] | 0.016 | 8 |
| lora_facts120 - frozen | discounted verified return (gamma .9) | +0.174 | [+0.110, +0.246] | 0.008 | 8 |
| lora_facts120 - frozen | chosen action makes progress (oracle) | +0.078 | [+0.031, +0.138] | 0.008 | 8 |
| lora_facts120_w4-7 - frozen | objectives achieved (share) | +0.333 | [+0.125, +0.542] | 0.125 | 4 |
| lora_facts120_w4-7 - frozen | discounted verified return (gamma .9) | +0.216 | [+0.156, +0.310] | 0.125 | 4 |
| lora_facts120_w4-7 - frozen | chosen action makes progress (oracle) | +0.123 | [+0.047, +0.204] | 0.125 | 4 |
| memory_facts - lora_facts30 | objectives achieved (share) | +0.188 | [+0.031, +0.375] | 0.250 | 8 |
| memory_facts - lora_facts30 | discounted verified return (gamma .9) | +0.008 | [-0.106, +0.120] | 0.914 | 8 |
| memory_facts - lora_facts30 | chosen action makes progress (oracle) | +0.039 | [-0.032, +0.126] | 0.469 | 8 |
| lora_facts30 - lora_oel | objectives achieved (share) | +0.406 | [+0.156, +0.656] | 0.039 | 8 |
| lora_facts30 - lora_oel | discounted verified return (gamma .9) | +0.208 | [+0.132, +0.297] | 0.008 | 8 |
| lora_facts30 - lora_oel | chosen action makes progress (oracle) | +0.112 | [+0.050, +0.177] | 0.023 | 8 |
