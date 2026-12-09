# REHAB-VERIFY B5: fresh-process persistence; does the improvement live in parameters?

Claims checked (cam_rehab/B/RESULTS.md):
- RESULTS.md:80 "all predictions and the full state digest bitwise equal; one-ulp corruption refused;"
- RESULTS.md:81 "world-head held-out KL improvement over the initial parameters persists (+0.0326 [0.0040, 0.0612]
  when reverted); analytic head better than its prior in 3/3 seeds; CAM's fast layer worse than its prior in 1/3;"
- RESULTS.md:83-84 "continuing after the restart == never-restarted twin in all 333 learned-state entries; CAM
  checkpoint semantics change 209 entries".

## 1. Builder-code rerun, fresh seeds 3, 4, 5 [EMP-ours, builder code]

Command (CPU 96): `run_b.py out/B cam_rehab/B/scripts/exp_b5_fresh.py --seeds 3 4 5` (driver -> training process that
SIGKILLs itself (rc -9) -> fresh evaluation interpreter with different initial values and an empty experience store
-> continuation phases twin / restart / cam), then the builder's `analyze.py` on the fresh outputs.

| seed | src | all predictions bitwise | full digest equal | ulp refused | store records in eval process | world KL init -> restored | restart vs twin: differing entries | CAM semantics vs twin |
|---|---|---|---|---|---|---|---|---|
| 0 | builder | yes | yes | yes | 0 | 0.3001 -> 0.2664 | 1 (rng:torch) | 209 |
| 1 | builder | yes | yes | yes | 0 | 0.2707 -> 0.2502 | 1 (rng:torch) | 209 |
| 2 | builder | yes | yes | yes | 0 | 0.2981 -> 0.2546 | 1 (rng:torch) | 209 |
| 3 | **fresh** | yes | yes | yes | 0 | 0.2622 -> 0.2059 | 1 (rng:torch) | 210 |
| 4 | **fresh** | yes | yes | yes | 0 | 0.3098 -> 0.2689 | 1 (rng:torch) | 209 |
| 5 | **fresh** | yes | yes | yes | 0 | 0.3283 -> 0.2897 | 1 (rng:torch) | 209 |

The one differing entry after a governed restart is the process-global torch generator: the twin is a different
interpreter whose global generator starts from a random seed, and the copy never draws from it during learning
(REHAB-B PROGRESS.md:73-76, C-REHABB-19). "333 entries" = the 334 registry entries minus that one; the same on every
seed, builder and fresh. Analytic head better than its prior 3/3 fresh seeds (MSE 2.051 -> 1.661 mean); CAM's fast
layer better than its prior on 3/3 fresh seeds (2.051 -> 1.469; builder: worse on 1/3); CAM warm-start semantics (fast
state reset) lose +0.576 [0.411, 0.742] fast-layer MSE.

## 2. Independent fresh-process check [EMP-ours, own code `code/REHAB-VERIFY/indep_b5.py`, `summarize_b5.py`]

A separate interpreter that does NOT use REHAB-B's persistence or operator restore: reads `state.npz` with
`clr.verify.load_state` (RET-G's reader), builds a learner with different initial values (seed + 4242) and an empty
store, writes all saved parameters (107/107) and buffers (5/5, incl. non-persistent) by name with own code, loads CAM's
FastBeliefState via its own `load_state_dict`, recomputes the panel predictions with own forward code and compares
bytes with process 1's `pred_process1.npz`; world-head KL with an own formula.

| | builder seeds 0-2 | fresh seeds 3-5 | pooled n = 6 |
|---|---|---|---|
| predictions byte-equal to process 1 (world_p, value_q, policy_logits, fast_mean) | 3/3 | 3/3 | **6/6** |
| world KL gain of restored over initial parameters | +0.0326 [0.0040, 0.0612] (= builder's number) | **+0.0453 [0.0213, 0.0693]** | +0.0389 [0.0266, 0.0513] |
| KL lost when only the world head is reverted to its initial values | +0.0105 [-0.0016, 0.0226] | +0.0242 [0.0010, 0.0474] | +0.0174 [0.0068, 0.0279] |
| KL lost when only the experiential group is reverted | +0.0105 [0.0025, 0.0185] | +0.0149 [-0.0065, 0.0364] | +0.0127 (6/6 > 0) |
| one-ulp float32 flip, sidecar removed (per-array sha256 only) | detected 3/3 | detected 3/3 | 6/6 |

The builder's negative control copies the file-level `.sha256` sidecar after flipping one ulp, so the whole-file
digest alone would catch it; with the sidecar removed the per-array sha256 inside the file still refuses the load
(6/6).

## 3. Verdict

**Reproduced.** Bitwise fresh-process restoration (builder path 3/3 fresh seeds; independent loader 6/6 seeds incl.
builder ones), refusal of a one-ulp corruption (also without the sidecar), and a held-out improvement that is carried
by the restored parameters in a process with no experience store (fresh +0.045 [0.021, 0.069] nats; pooled +0.039
[0.027, 0.051]), split between the world head and the experiential group. Restart == never-restarted twin holds on all
learned-state entries except the process-global torch generator, as the builder states. [EMP-ours]
Scope: CPU-sized research copy (REHAB-B camsim), same binary / CPU / 1 thread; "improvement" = world-head KL on an
evaluator panel of the training families (not new families); n = 3 per source.

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-B | builder statement: "all predictions and the full state digest bitwise equal; one-ulp corruption refused; world-head held-out KL improvement over the initial parameters persists (+0.0326 [0.0040, 0.0612] when reverted)" (cam_rehab/B/RESULTS.md:80-81), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | reproduced on fresh seeds 3-5 (builder code) and with an independent loader on 6 seeds; restart == twin except the process-global torch RNG, as disclosed |
