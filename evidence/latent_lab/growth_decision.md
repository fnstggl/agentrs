# Shared states repair a failure. Keep the rebuild.

Same six regression fixtures as growth.md. These are synthetic resettable
systems with six input letters and one binary output per action. A word
costs twelve labelled actions. The four columns that matter are live
with feedback, silent with other purchases, cold on the live purchases,
and cold after all later words. Count correct complete 24-action streams
out of 128 per case. A dash is an unavailable graph, always a failure.
Do not omit these cases when counting successful devices.

| Case | Live 16 and 32 | Silent 16 and 32 | Ordered or reverse cold 16, also refit at 32 | Rebuild 32 | Cut 16 / 32 |
|---|---:|---:|---:|---:|---:|
| Constructed 3 | 128 | 63 | 128 | 128 | 19 / 31 |
| Random 3 | 128 | 37 | 128 | 128 | 8 / 8 |
| Random 4 | 128 | 15 | 128 | 128 | 0 / 0 |
| Random 5 | 99 | 0 | 99 | 128 | 6 / 6 |
| Random 6 | – | – | – | 128 | – |
| Random 7 | – | – | – | – | – |

## What changed

Separate one-bit rules can look consistent while a much smaller common
control state explains more. compete.js brings in a shared machine when
local memory is needed, without waiting for an impossible cell. It uses
a hand-written description budget to compare consistent alternatives.
Reopen depleted search, retain survivors and rank whole experiments by
distinct expected replies, position splits and edge coverage. The compiler
encodes the inferred destinations with delayed binary writes. This is
programmed synthesis. The local proposal prior still comes from practice.
The comparison does not establish a learned investigator or transferable
invention. Silencing also changes the planner and tape. It is not the
trained blind control.

The first three devices match on every finite string at both refits,
verified by reachable product states using the actual D01 programs.
The same graphs re-emerge from the same data in a cold rebuild. The
fourth still fails on 0343. The last two lack a live export, with the
last beyond the state cap. The targeted cut forces the high memory bit
to zero. The test restores bytes and checks equality. No separate sham
or independently scored restoration arm here. There is no all-in compute
win. Across six active devices cumulative shared search steps alone cost
97,105,368 versus 11,756,952 for one ordered cold search on the same
sixteen words. This omits rejection overhead, the local solver, buyer,
compilation, verification and practice. Do not interpret as runtime.

## Reproduction

Run from evidence. Node 24.24.0 and Python 3.12.16.

```sh
node latent_lab/grow_test.js | cmp - <(cat latent_lab/grow_a*.jsonl)
node latent_lab/second.js | cmp - <(cat latent_lab/grow_b*.jsonl)
python3 -I latent_lab/second_check.py | cmp - latent_lab/second_check.jsonl
```

Use Bash with pipefail. The first attempt hit a D01 cap. See
interrupt.txt for original code, failure and hashes. The rerun prefix
was byte identical. Each B row includes the delivered words and answers,
forecast commitments, work, every available deployment and results.
Replay the entire search to reconstruct the committed alternatives.
The checker compares the interrupted prefix, regenerates the questions
and replies separately, and verifies all 93 available refits in isolated
Python processes. In second_check.jsonl the final field is the shortest
counterexample after fitting, null for exhaustive agreement.

Retire this test after the two rounds. This changes the implementation
decision only. Carry forward the ability to grow before inconsistency
and the active buyer as a diagnostic. Retain the reconstruction as the
scientific incumbent. Do not count a change of buyer as an advantage
of structure on identical data. No recipient or independent review
pass. Hold G2 and all downstream gates.
