# R000089 candidate repairs for a new development run

These are source patches, not changes to worker branches or permission to rerun a registered campaign. Apply each one only on its stated clean base with a new job name and output directory. Never combine old partial files with the new receipts.

* [GPU base](https://github.com/fnstggl/agentrs/blob/095dd79cefd31e2f09128ac76db382a1c5908aae/swm/experiments/swm3/v3/twins.py) · [GPU patch](gpu.patch). Live now builds its population at initialization and immediately after each purchase, before the next reseed. The terminal path previously skipped that call, then part reused stale halves and filled the cache, defeating the lazy refresh inside some. Require a current cache, forced full versus fixed graph and prediction equality, and own signal replay. The new arm records distinguish evidence used for graph selection, ranking, release and fitting. The planted arm retains the understated used mask.
* [CPU base](https://github.com/fnstggl/agentrs/blob/5062e1031be5af44fea2f0c8daa2f21976231a09/swm/experiments/swm3/v3cpu/deployment.py) · [CPU patch](cpu.patch). Reconstruct each twin's cost as eight plus the number of distinct row IDs in the four channel masks. Reject malformed receipts, missing masks, inconsistent summaries and any overrun. Remove rejected arms from scores, costs, OVER and SAME. This detects a disagreement across channels. It cannot authenticate jointly fabricated logs.

The [check](check.py) verifies both input hashes, applies the patches without fuzz in memory, compiles the complete files, and exercises the actual CPU seen and judge definitions with NumPy fixtures and a stub downstream scorer. It extracts the Live subclass with a cache test double. Original reports 24 after buying 32. Patched refresh occurs exactly once at each of 8, 16, 24, 32. Original accepts the understated release. Patched rejects an extra row independently in each channel, including on just the final twin. A valid overlapping set of eight counts once. No project imports or sealed packet needed.

```sh
python fixes89/check.py /path/to/original/twins.py /path/to/original/deployment.py
```

These tests establish control flow only. No CUDA run. F138 remains open pending actual deployment. The new equality checks must pass on public practice, including independent recipient RNG tests after neighbors stop. Work estimates need separate forecast and fit attribution. Compare true, stale, crossed-generation-only and restored on the same 24 checkpoint, with true ranking and refit. The evidence experiment on command streams answers a related question on different data. Do not transfer its effect size to NESTED2.
