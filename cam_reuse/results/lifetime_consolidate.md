features: all; objectives 2..end

| measure | weights_lifetime | memory_lifetime | frozen |
|---|---:|---:|---:|
| objectives achieved (share) | 33 / 48 | 39 / 48 | 21 / 48 |
| discounted verified return (gamma .9) | 0.380 | 0.433 | 0.218 |
| chosen action makes progress (oracle) | 0.291 | 0.358 | 0.201 |
| decisions used | 14.958 | 12.792 | 17.292 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| weights_lifetime - frozen | objectives achieved (share) | +0.250 | [+0.083, +0.417] | 0.062 | 8 |
| weights_lifetime - frozen | discounted verified return (gamma .9) | +0.162 | [+0.100, +0.222] | 0.008 | 8 |
| weights_lifetime - frozen | chosen action makes progress (oracle) | +0.089 | [+0.042, +0.139] | 0.008 | 8 |
| memory_lifetime - frozen | objectives achieved (share) | +0.375 | [+0.104, +0.604] | 0.047 | 8 |
| memory_lifetime - frozen | discounted verified return (gamma .9) | +0.216 | [+0.138, +0.295] | 0.008 | 8 |
| memory_lifetime - frozen | chosen action makes progress (oracle) | +0.157 | [+0.097, +0.221] | 0.008 | 8 |
| memory_lifetime - weights_lifetime | objectives achieved (share) | +0.125 | [-0.042, +0.292] | 0.312 | 8 |
| memory_lifetime - weights_lifetime | discounted verified return (gamma .9) | +0.054 | [-0.010, +0.120] | 0.188 | 8 |
| memory_lifetime - weights_lifetime | chosen action makes progress (oracle) | +0.068 | [-0.007, +0.153] | 0.164 | 8 |
