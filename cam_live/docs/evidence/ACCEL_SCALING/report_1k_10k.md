| operation | 1k reference | 1k switched | 10k reference | 10k switched |
|---|---|---|---|---|
| learner construction (segment split: every stored objective read) | 2.4 s | 2.44 s | 10.3 s | 11.7 s |
| refresh_eligibility.full(memo=True) | 1.19 s (2000 dec) | 0.963 s (2488 dec) | 13.3 s (20000 dec) | 11.8 s (24999 dec) |
| store.append(new decision) | 0.005 s | 0.00189 s **2.7x** | 0.0201 s | 0.00199 s **10.1x** |
| poll | 0.011 s (22 dec) | 0.00662 s (19 dec) **1.7x** | 0.0114 s (23 dec) | 0.00863 s (23 dec) |
| credit.assign(open: plan) | 0.24 s (428 dec) | 0.17 s (714 dec) | 3.62 s (464 dec) | 1.74 s (899 dec) **2.1x** |
| refresh_eligibility.incremental(open plan, memo=True) | 0.4 s (1020 dec) | 0.24 s (996 dec) **1.7x** | 7.49 s (10012 dec) | 3.49 s (6420 dec) **2.1x** |
| learn.frequent_update(1 step) | 3.13 s (2189 dec) | 2.05 s (1951 dec) **1.5x** | 14.3 s (20591 dec) | 7.66 s (7271 dec) **1.9x** |
| credit.assign(closed lifetime) | 0.491 s (1565 dec) | 0.512 s (1565 dec) | 7.44 s (15065 dec) | 7.63 s (15065 dec) |
| refresh_eligibility.incremental(closed lifetime, memo=True) | 0.251 s (750 dec) | 0.143 s (750 dec) **1.8x** | 3.37 s (7500 dec) | 4.02 s (7500 dec) |
| credit.assign(matured closed lifetime) | 10.9 s (1498 dec) | 7.95 s (1498 dec) | 485 s (15000 dec) | 435 s (15000 dec) |
| refresh_eligibility.incremental(matured closed lifetime) | 1.12 s (250 dec) | 0.402 s (250 dec) **2.8x** | 41.5 s (2500 dec) | 4.14 s (2500 dec) **10.0x** |
| learn.frequent_update(matured lifetime in replay) | 7.86 s (1789 dec) | 6.97 s (1667 dec) | 449 s (22547 dec) | 411 s (15203 dec) |
| poll(after closure: whole lifetime queued) | 0.172 s (567 dec) | 0.111 s (567 dec) **1.6x** | 3.07 s (5495 dec) | 2.85 s (5495 dec) |
| credit.assign(closure: open lifetime) | 1.49 s (3556 dec) | 1.07 s (3556 dec) | 80.7 s (35056 dec) | 20.4 s (35056 dec) **4.0x** |
| refresh_eligibility.incremental(closure) | 0.683 s (1524 dec) | 0.514 s (1524 dec) | 72 s (15024 dec) | 11.5 s (15024 dec) **6.3x** |
| store.trajectory(life-open) | 0.136 s (508 dec) | 0.083 s (508 dec) **1.6x** | 2.48 s (5008 dec) | 0.888 s (5008 dec) **2.8x** |
| store.trajectory(life-closed) | 0.082 s (250 dec) | 0.0424 s (250 dec) **1.9x** | 0.732 s (2500 dec) | 0.46 s (2500 dec) **1.6x** |
| store.trajectory(past-0000, 100 records) | 0.0317 s (100 dec) | 0.0155 s (100 dec) **2.0x** | 0.0286 s (100 dec) | 0.0168 s (100 dec) **1.7x** |
| store.iter_records(all) | 0.326 s (1008 dec) | 0.164 s (1008 dec) **2.0x** | 5.21 s (10008 dec) | 3.58 s (10008 dec) |
| store.get_many(100) | 0.0319 s (100 dec) | 0.0165 s (100 dec) **1.9x** | 0.029 s (100 dec) | 0.0189 s (100 dec) **1.5x** |
| store.get_many(1000) | 0.331 s (1000 dec) | 0.174 s (1000 dec) **1.9x** | 0.295 s (1000 dec) | 0.2 s (1000 dec) |
| store.get(1) | 0.000358 s (1 dec) | 0.000181 s (1 dec) **2.0x** | 0.000322 s (1 dec) | 0.000206 s (1 dec) **1.6x** |
| store.sample_ids(16, world) after a write | 0.00684 s | 0.00681 s | 0.0485 s | 0.0935 s |
| store.sample_ids(16, world) cached index | 0.000315 s | 0.000247 s | 0.00115 s | 0.000714 s **1.6x** |
| store.sample_ids(16, rudder) after a write | 0.00574 s | 0.00728 s | 0.0505 s | 0.084 s |
| store.sample_ids(16, rudder) cached index | 0.000269 s | 0.00023 s | 0.000662 s | 0.000457 s |
| learner._sample(12 providers, 16) after a write | 0.0837 s (23 dec) | 0.0267 s (23 dec) **3.1x** | 0.709 s (23 dec) | 0.514 s (23 dec) |
| store.count(loss=world) | 0.000517 s | 0.000459 s | 0.00629 s | 0.00505 s |
| store.mark_for_retraining(100) | 0.000556 s | 0.000555 s | 0.000602 s | 0.000571 s |
| store.retrain_queue() (100 queued) | 0.000205 s | 0.000178 s | 0.000198 s | 0.000183 s |
| store.pop_retrain(100) | 0.000483 s | 0.000484 s | 0.000512 s | 0.000474 s |
| store.mark_for_retraining(all) | 0.00295 s | 0.00834 s | 0.0296 s | 0.0257 s |
| store.retrain_queue() (all queued) | 0.00222 s | 0.00187 s | 0.0325 s | 0.028 s |
| store.pop_retrain(all) | 0.00233 s | 0.00245 s | 0.022 s | 0.0184 s |
| store.set_credits x20 | 0.108 s (20 dec) | 0.0381 s (20 dec) **2.8x** | 0.488 s (20 dec) | 0.0499 s (20 dec) **9.8x** |
| store.update(eligibility flag) x20 | 0.104 s | 0.0381 s **2.7x** | 0.447 s | 0.0452 s **9.9x** |
| store.position_in_objective x100 | 0.036 s (100 dec) | 0.0212 s (100 dec) **1.7x** | 0.0412 s (100 dec) | 0.0297 s (100 dec) |
| store.objective_ids() | 0.000112 s | 9.9e-05 s | 0.0008 s | 0.000806 s |
| store.pending(now) | 0.000234 s | 0.000377 s | 0.000289 s | 0.000277 s |
| linker.reconcile(1 outcome: add_outcome + link + queue 64 predecessors) | 0.00674 s (2 dec) | 0.0029 s (2 dec) **2.3x** | 0.029 s (2 dec) | 0.00324 s (2 dec) **8.9x** |
