features: all; objectives 0..3

| measure | frozen | camlive_L | camlive_NL |
|---|---:|---:|---:|
| objectives achieved (share) | 15 / 32 | 1 / 32 | 0 / 32 |
| discounted verified return (gamma .9) | 0.227 | 0.070 | 0.053 |
| chosen action makes progress (oracle) | 0.213 | 0.059 | 0.042 |
| decisions used | 17.438 | 19.875 | 20.000 |

| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |
|---|---|---:|---|---:|---:|
| frozen - camlive_L | objectives achieved (share) | +0.438 | [+0.281, +0.562] | 0.016 | 8 |
| frozen - camlive_L | discounted verified return (gamma .9) | +0.158 | [+0.113, +0.214] | 0.008 | 8 |
| frozen - camlive_L | chosen action makes progress (oracle) | +0.154 | [+0.126, +0.183] | 0.008 | 8 |
