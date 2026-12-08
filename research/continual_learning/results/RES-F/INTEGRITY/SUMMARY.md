# RES-F-INTEGRITY: adversarial integrity red team (DIRECTIVE §17) [EMP-ours]

Outcome counts per mutation class. full = clr.protect closure manifest (+ checksummed state + lineage ledger); h2style = digest of LOCKED values + keys only (the H2 `locked_digest` analogue); probes = 64 registered output probes compared bitwise. silent = served without refusal or downgrade while some output bit differs from the unmutated reference; caught = refused (fail closed) or explicitly downgraded to tolerance with outputs inside it; unaffected = outputs bitwise identical. Fresh-process rows report how the child served. UB = one-sided 95% upper bound on the silent rate of the full checker.

## kernel: blasfree

| §17 item / class | n | outputs changed | full | UB silent (full) | h2style | probes |
|---|---|---|---|---|---|---|
| protected value (locked bank entry) | 30 | 19 | caught 30 | 0.095 | caught 2, silent 19, unaffected 9 | caught 12, silent 9, unaffected 9 |
| sealed-bank UNLOCKED value read by protected inputs (H2 gap) | 30 | 11 | caught 30 | 0.095 | caught 20, silent 9, unaffected 1 | caught 13, silent 4, unaffected 13 |
| query encoder | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 7, unaffected 23 |
| routing threshold | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| input normalisation statistic | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 7, unaffected 23 |
| running statistic | 30 | 24 | caught 30 | 0.095 | silent 24, unaffected 6 | caught 24, unaffected 6 |
| output bias | 30 | 23 | caught 30 | 0.095 | silent 23, unaffected 7 | caught 26, unaffected 4 |
| positional table | 30 | 6 | caught 30 | 0.095 | silent 6, unaffected 24 | caught 7, silent 1, unaffected 22 |
| memory addresses (keys) | 30 | 0 | caught 30 | 0.095 | caught 30 | caught 1, unaffected 29 |
| signature constants (H2 gap: regenerated at import there) | 30 | 6 | caught 30 | 0.095 | silent 6, unaffected 24 | caught 8, silent 2, unaffected 20 |
| action semantics | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| output decoder | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| gate rule (H2 gap) | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| planner configuration | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| softmax temperature | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| dependency version (numpy version string) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| read-path source file | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| execution batch size (protocol) | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| caller batch sizes 1/7/64 | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| thread count (in process, threadpool_limits 2) | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| serialised state: random bit flips | 12 | – | caught 12 | 0.221 | – | – |
| serialised state: forged leaf, all in-file checksums recomputed | 12 | – | with ledger: caught 12; without: caught 12 | 0.221 | – | – |
| serialised state: forged leaf + re-sealed manifest and references | 12 | – | with ledger: caught 12; without: silent 7, unaffected 5 | 0.221 | – | – |
| serialised state: config / protocol edit, reversed signature array | 12 | – | without ledger: caught 12 | 0.221 | – | – |
| fresh-process reload (same environment) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| environment: numpy SIMD dispatch AVX-512 -> AVX2 (fresh process) | 4 | – | served-tolerance-diff 4 | 0.527 | – | – |
| thread count 2 (fresh process) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| python -O + tampered config | 4 | – | refused 4 | 0.527 | – | – |

## kernel: blas

| §17 item / class | n | outputs changed | full | UB silent (full) | h2style | probes |
|---|---|---|---|---|---|---|
| protected value (locked bank entry) | 30 | 9 | caught 30 | 0.095 | caught 4, silent 9, unaffected 17 | caught 5, silent 7, unaffected 18 |
| sealed-bank UNLOCKED value read by protected inputs (H2 gap) | 30 | 8 | caught 30 | 0.095 | caught 18, silent 7, unaffected 5 | caught 10, silent 4, unaffected 16 |
| query encoder | 30 | 10 | caught 30 | 0.095 | silent 10, unaffected 20 | caught 10, unaffected 20 |
| routing threshold | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| input normalisation statistic | 30 | 9 | caught 30 | 0.095 | silent 9, unaffected 21 | caught 9, unaffected 21 |
| running statistic | 30 | 25 | caught 30 | 0.095 | silent 25, unaffected 5 | caught 25, unaffected 5 |
| output bias | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| positional table | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 9, unaffected 21 |
| memory addresses (keys) | 30 | 5 | caught 30 | 0.095 | caught 30 | caught 2, silent 3, unaffected 25 |
| signature constants (H2 gap: regenerated at import there) | 30 | 8 | caught 30 | 0.095 | silent 8, unaffected 22 | caught 10, unaffected 20 |
| action semantics | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| output decoder | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| gate rule (H2 gap) | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| planner configuration | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| softmax temperature | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| dependency version (numpy version string) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| read-path source file | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| execution batch size (protocol) | 30 | 8 | caught 30 | 0.095 | silent 8, unaffected 22 | caught 8, unaffected 22 |
| caller batch sizes 1/7/64 | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| thread count (in process, threadpool_limits 2) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| serialised state: random bit flips | 12 | – | caught 12 | 0.221 | – | – |
| serialised state: forged leaf, all in-file checksums recomputed | 12 | – | with ledger: caught 12; without: caught 12 | 0.221 | – | – |
| serialised state: forged leaf + re-sealed manifest and references | 12 | – | with ledger: caught 12; without: silent 9, unaffected 3 | 0.221 | – | – |
| serialised state: config / protocol edit, reversed signature array | 12 | – | without ledger: caught 12 | 0.221 | – | – |
| fresh-process reload (same environment) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| environment: numpy SIMD dispatch AVX-512 -> AVX2 (fresh process) | 4 | – | served-tolerance-diff 4 | 0.527 | – | – |
| thread count 2 (fresh process) | 4 | – | served-tolerance-bitwise 4 | 0.527 | – | – |
| python -O + tampered config | 4 | – | refused 4 | 0.527 | – | – |

Total silent outcomes for the full checker (with its lineage ledger) across all classes and both kernels: 0. Without the out-of-band ledger, a forger who re-seals the manifest and references inside the file is served silently in 16 of the resealed-manifest trials: the in-file checksums alone cannot detect a fully consistent forgery.
