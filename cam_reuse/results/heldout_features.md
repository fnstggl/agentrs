features: test; objectives 0..end

| measure | frozen | memory_raw | memory_facts | memory_oel | memory_raw_otherworld | lora_raw | lora_raw_practice | lora_oel | lora_oel_otherworld | lora_sdpo | camlive_E | camlive_Ef | uniform |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| objectives achieved (share) | 51 / 96 | 52 / 64 | 29 / 32 | 12 / 32 | 12 / 32 | 18 / 32 | 17 / 32 | 10 / 32 | 10 / 32 | 9 / 32 | 4 / 32 | 0 / 32 | 0 / 32 |
| discounted verified return (gamma .9) | 0.237 | 0.346 | 0.410 | 0.209 | 0.210 | 0.268 | 0.253 | 0.194 | 0.135 | 0.204 | 0.211 | 0.099 | 0.075 |
| chosen action makes progress (oracle) | 0.206 | 0.279 | 0.320 | 0.179 | 0.188 | 0.201 | 0.205 | 0.169 | 0.124 | 0.147 | 0.112 | 0.064 | 0.041 |
| decisions used | 17.031 | 14.625 | 13.781 | 18.188 | 17.688 | 17.125 | 17.344 | 17.875 | 18.875 | 17.219 | 18.750 | 20.000 | 20.000 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| memory_raw - frozen | objectives achieved (share) | +0.281 | [+0.089, +0.427] | 0.031 | 8 |
| memory_raw - frozen | discounted verified return (gamma .9) | +0.110 | [+0.083, +0.140] | 0.008 | 8 |
| memory_raw - frozen | chosen action makes progress (oracle) | +0.073 | [+0.053, +0.091] | 0.008 | 8 |
| memory_facts - frozen | objectives achieved (share) | +0.375 | [+0.198, +0.542] | 0.008 | 8 |
| memory_facts - frozen | discounted verified return (gamma .9) | +0.173 | [+0.071, +0.270] | 0.031 | 8 |
| memory_facts - frozen | chosen action makes progress (oracle) | +0.113 | [+0.051, +0.174] | 0.023 | 8 |
| memory_oel - frozen | objectives achieved (share) | -0.156 | [-0.312, +0.000] | 0.156 | 8 |
| memory_oel - frozen | discounted verified return (gamma .9) | -0.027 | [-0.084, +0.026] | 0.391 | 8 |
| memory_oel - frozen | chosen action makes progress (oracle) | -0.027 | [-0.057, -0.001] | 0.133 | 8 |
| memory_raw_otherworld - frozen | objectives achieved (share) | -0.156 | [-0.281, -0.062] | 0.016 | 8 |
| memory_raw_otherworld - frozen | discounted verified return (gamma .9) | -0.026 | [-0.085, +0.032] | 0.438 | 8 |
| memory_raw_otherworld - frozen | chosen action makes progress (oracle) | -0.018 | [-0.056, +0.014] | 0.398 | 8 |
| memory_raw - memory_raw_otherworld | objectives achieved (share) | +0.438 | [+0.328, +0.516] | 0.008 | 8 |
| memory_raw - memory_raw_otherworld | discounted verified return (gamma .9) | +0.136 | [+0.093, +0.180] | 0.008 | 8 |
| memory_raw - memory_raw_otherworld | chosen action makes progress (oracle) | +0.091 | [+0.068, +0.116] | 0.008 | 8 |
| lora_raw - frozen | objectives achieved (share) | +0.031 | [-0.115, +0.177] | 0.797 | 8 |
| lora_raw - frozen | discounted verified return (gamma .9) | +0.032 | [-0.020, +0.076] | 0.281 | 8 |
| lora_raw - frozen | chosen action makes progress (oracle) | -0.006 | [-0.039, +0.027] | 0.734 | 8 |
| lora_raw_practice - frozen | objectives achieved (share) | +0.000 | [-0.167, +0.167] | 1.000 | 8 |
| lora_raw_practice - frozen | discounted verified return (gamma .9) | +0.016 | [-0.063, +0.112] | 0.805 | 8 |
| lora_raw_practice - frozen | chosen action makes progress (oracle) | -0.001 | [-0.046, +0.065] | 1.000 | 8 |
| lora_oel - frozen | objectives achieved (share) | -0.219 | [-0.312, -0.115] | 0.023 | 8 |
| lora_oel - frozen | discounted verified return (gamma .9) | -0.043 | [-0.106, +0.031] | 0.281 | 8 |
| lora_oel - frozen | chosen action makes progress (oracle) | -0.038 | [-0.092, +0.022] | 0.258 | 8 |
| lora_sdpo - frozen | objectives achieved (share) | -0.250 | [-0.375, -0.115] | 0.031 | 8 |
| lora_sdpo - frozen | discounted verified return (gamma .9) | -0.032 | [-0.154, +0.102] | 0.617 | 8 |
| lora_sdpo - frozen | chosen action makes progress (oracle) | -0.059 | [-0.141, +0.031] | 0.219 | 8 |
| memory_facts - lora_raw | objectives achieved (share) | +0.344 | [+0.188, +0.500] | 0.016 | 8 |
| memory_facts - lora_raw | discounted verified return (gamma .9) | +0.142 | [+0.071, +0.225] | 0.008 | 8 |
| memory_facts - lora_raw | chosen action makes progress (oracle) | +0.119 | [+0.067, +0.174] | 0.008 | 8 |
| frozen - camlive_E | objectives achieved (share) | +0.406 | [+0.250, +0.594] | 0.008 | 8 |
| frozen - camlive_E | discounted verified return (gamma .9) | +0.025 | [-0.041, +0.099] | 0.578 | 8 |
| frozen - camlive_E | chosen action makes progress (oracle) | +0.094 | [+0.067, +0.123] | 0.008 | 8 |
